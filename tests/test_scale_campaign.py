from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ingestion.adaptive_router import route
from ingestion.corpus_snapshot import NAMES, changes, publish, verify
from ingestion.evidence import build_evidence, work_id
from ingestion.external_source import external_rows, import_passages, validate_passage
from ingestion.parser_runner import read_json
from ingestion.parsers.base import ParseOptions
from ingestion.parsers.schema import fingerprint
from ingestion.scale_pipeline import build_cli, execute, resolve_selector
from ingestion.scheduler import Scheduler
from ingestion.task_queue import TaskQueue
from literature_fixtures import populate, record, write_input


def external(**kwargs):
    return {
        "provider":"openalex_tei","release_id":"fixture","upstream_id":"W0","title":"Synthetic fixture",
        "source_url":"https://example.org/open","license_url":"https://example.org/license",
        "source_license":"cc-by-4.0","dataset_license":"cc0-1.0","approval_reference":"fixture-only",
        "text":"Suppose x holds.","evidence_scope":"fulltext_passage","source_kind":"body_excerpt",
        "char_start":32,"char_end":48,"offset_coordinate_system":"tei_section_codepoints",**kwargs,
    }


def empty_bundle():
    return {"paper_manifest.jsonl":[],"documents.jsonl":[],"equation_candidates.jsonl":[],"equations.jsonl":[]}


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.now = 1
        self.queue = TaskQueue(self.root/"tasks.db",lambda:self.now)
        self.addCleanup(self.queue.db.close)

    def test_exact_claim_keeps_higher_priority_task_pending(self):
        first = self.queue.add("PARSE", "a", "b", priority=4)
        second = self.queue.add("PARSE", "b", "b", priority=1)
        self.assertEqual(self.queue.claim("worker", types=("PARSE",),task_id=second)["task_id"],second)
        self.assertEqual(self.queue.get(first)["status"],"PENDING")

    def test_identical_tasks_are_idempotent_and_dependencies_block(self):
        parent = self.queue.add("PDF","a","b")
        child = self.queue.add("PARSE","a","b",dependencies=[parent])
        self.assertEqual(self.queue.add("PARSE","a","b",dependencies=[parent]),child)
        self.assertIsNone(self.queue.claim("worker",task_id=child))
        self.queue.finish(self.queue.claim("worker",task_id=parent),"SUCCEEDED",
                          result={"verified_artifact":"recorded-checksum"})
        self.assertEqual(self.queue.claim("worker",task_id=child)["task_id"],child)

    def test_two_workers_cannot_claim_same_task(self):
        task = self.queue.add("PDF","a","b")
        self.queue.claim("worker-a",task_id=task)
        with TaskQueue(self.root/"tasks.db",lambda:self.now) as second:
            self.assertIsNone(second.claim("worker-b",task_id=task))

    def test_defer_frees_lease_with_new_fencing_token(self):
        task = self.queue.add("PDF","a","b")
        lease = self.queue.claim("worker",task_id=task)
        self.assertTrue(self.queue.defer(lease,"budget"))
        next_lease = self.queue.claim("worker",task_id=task)
        self.assertEqual(next_lease["attempts"],lease["attempts"])
        self.assertNotEqual(next_lease["worker_id"],lease["worker_id"])
        with self.assertRaisesRegex(RuntimeError,"lease"):
            self.queue.finish(lease,"NEEDS_REVIEW")

    def test_finished_artifact_can_be_reopened_and_reclaimed_once(self):
        task = self.queue.add("PARSE","a","b")
        self.queue.finish(self.queue.claim("worker",task_id=task),"SUCCEEDED",
                          result={"verified_artifact":"old"})
        previous = self.queue.get(task)
        self.assertTrue(self.queue.reopen(previous))
        self.assertFalse(self.queue.reopen(previous))
        self.assertEqual(self.queue.claim("worker",task_id=task)["attempts"],1)

    def test_process_exit_recovers_lease_and_tags_previous_worker(self):
        task = self.queue.add("PDF","a","b")
        code = ("import os, sys; from ingestion.task_queue import TaskQueue; "
                "queue=TaskQueue(sys.argv[1], lambda: 1); "
                "assert queue.claim('child', lease_seconds=2, task_id=sys.argv[2]); os._exit(23)")
        result = subprocess.run([sys.executable,"-c",code,str(self.root/"tasks.db"),task],
                                check=False,timeout=10)
        self.assertEqual(result.returncode,23)
        self.assertEqual(self.queue.get(task)["status"],"RUNNING")
        self.now = 4
        expired = self.queue.get(task)
        recovered = self.queue.claim("parent",task_id=task)
        self.assertEqual(recovered["attempts"],2)
        self.assertEqual(recovered["error_type"],"LeaseExpired")
        with self.assertRaises(RuntimeError):
            self.queue.finish(expired,"NEEDS_REVIEW")

    def test_verified_cache_reuse_precedes_zero_budget(self):
        repo, _ = populate(self.root)
        self.addCleanup(repo.db.close)
        version = "2410.12551v1"
        scheduler = Scheduler(self.root,repo,self.queue,None,ParseOptions(),{},
                              max_downloads=0,traffic=0,max_enhanced_pages=0,max_retries=1,offline=True,client=None)
        scheduler.queue_base([{"version_id":version}])
        fast_id = scheduler.fast_ids[version]
        pdf_id = scheduler.download_ids[version]
        for task in (pdf_id,fast_id):
            self.queue.finish(self.queue.claim("worker",task_id=task),"SUCCEEDED",
                              result={"verified_artifact":"fixture"})
        task = self.queue.add("PARSE_DOCLING","sha",scheduler.config_hash,paper_id="2410.12551",
                              version_id=version,page_range="1",dependencies=[fast_id])
        self.queue.finish(self.queue.claim("worker",task_id=task),"SUCCEEDED",
                          result={"verified_artifact":"cached"})
        with patch.object(scheduler,"cached_task",return_value=({"verified":True},{"pages":[1]})):
            result, status = scheduler.enhance("docling",version,1,"sha")
        self.assertEqual(status,"reused_task")
        self.assertEqual(result[1]["pages"],[1])
        self.assertEqual(self.queue.used("enhanced_pages"),0)


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_external_unknown_license_rejected(self):
        with self.assertRaisesRegex(ValueError,"license"):
            validate_passage(external(source_license="unknown"))

    def test_external_cannot_be_promoted_from_abstract(self):
        with self.assertRaisesRegex(ValueError,"origin"):
            validate_passage(external(source_kind="abstract"))

    def test_external_has_no_estimated_pdf_page_or_version(self):
        for changes in ({"page_number":2},{"bbox":[1,2,3,4]},{"version_id":"2410.12551v1"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_passage(external(**changes))

    def test_offsets_require_named_matched_coordinates(self):
        with self.assertRaisesRegex(ValueError,"character range"):
            validate_passage(external(offset_coordinate_system=None))

    def test_authorization_and_bounded_idempotent_external_import(self):
        repo, _ = populate(self.root)
        self.addCleanup(repo.db.close)
        f = write_input(self.root,[external()],"external.jsonl")
        with self.assertRaisesRegex(ValueError,"authorization"):
            import_passages(repo,f)
        self.assertEqual(import_passages(repo,f,authorized=True)["passages"],1)
        import_passages(repo,f,authorized=True)
        saved = external_rows(self.root/"literature.db")
        self.assertEqual(len(saved),1)
        self.assertEqual((saved[0]["char_start"],saved[0]["char_end"]),(32,48))
        replacement = write_input(self.root,[external(text=f"fixture {n}") for n in range(51)],"over.jsonl")
        with self.assertRaisesRegex(ValueError,"50-passage"):
            import_passages(repo,replacement,authorized=True)
        self.assertEqual(len(external_rows(self.root/"literature.db")),1)

    def test_limit_uses_cumulative_activity(self):
        repo, _ = populate(self.root)
        self.addCleanup(repo.db.close)
        f = write_input(self.root,[external(text=f"fixture {n}") for n in range(50)],"first.jsonl")
        import_passages(repo,f,authorized=True)
        f = write_input(self.root,[external(text="extra")],"extra.jsonl")
        with self.assertRaisesRegex(ValueError,"Campaign exceeds"):
            import_passages(repo,f,authorized=True)
        self.assertEqual(len(external_rows(self.root/"literature.db")),50)

    def test_same_work_multiple_versions_and_external_independent_evidence(self):
        repo,_ = populate(self.root,[record(doi="10.0000/example"),record("2410.12551v2",doi="10.0000/example")])
        self.addCleanup(repo.db.close)
        f = write_input(self.root,[external(doi="https://doi.org/10.0000/EXAMPLE")],"external.jsonl")
        import_passages(repo,f,authorized=True)
        result = build_evidence(repo.versions(False),empty_bundle(),external_rows(self.root/"literature.db"))
        self.assertEqual(len(result["works.jsonl"]),1)
        self.assertEqual(len(result["versions.jsonl"]),2)
        passage, = [r for r in result["evidence.jsonl"] if r["evidence_scope"]=="fulltext_passage"]
        self.assertIsNone(passage["page_number"])
        self.assertIsNone(passage["version_id"])
        self.assertEqual(passage["work_id"],work_id("arxiv","2410.12551"))
        self.assertEqual(passage["char_start"],32)

    def test_equation_stays_unverified_with_stale_review(self):
        bundle = empty_bundle()
        bundle["paper_manifest.jsonl"] = [{"version_id":"2410.12551v1","pdf_sha256":"f"*64,
                                           "source_url":"https://arxiv.org/abs/2410.12551v1"}]
        bundle["equation_candidates.jsonl"] = [{"version_id":"2410.12551v1","candidate_id":"eqc-a",
                                                "raw_latex":r"x^2","page_number":1,"bbox":[0,0,2,2],
                                                "source":{"parser_name":"pymupdf"}}]
        repo,_ = populate(self.root)
        self.addCleanup(repo.db.close)
        result = build_evidence(repo.versions(False),bundle,[])
        math = [row for row in result["evidence.jsonl"] if row["evidence_scope"]=="equation_candidate"]
        self.assertEqual(math[0]["allowed_usage"],["review_only"])
        self.assertEqual(result["equations.jsonl"],[])
        with self.assertRaisesRegex(ValueError,"approved equation"):
            build_evidence(repo.versions(False),bundle,[],condition_reviews=[
                {"reviewer":"fixture","decision":"approved","conditions_complete":True,
                 "equation_candidate_id":"eqc-absent"}])

    def test_verified_math_requires_same_version_and_current_condition_hash(self):
        version = "2410.12551v1"
        source = {"parser_name":"docling","parser_artifact_sha256":"parts"}
        bundle = empty_bundle()
        bundle["paper_manifest.jsonl"] = [{"version_id":version,"pdf_sha256":"f"*64,
                                           "source_url":"https://arxiv.org/abs/2410.12551v1"}]
        bundle["documents.jsonl"] = [{"version_id":version,"doc_id":"page1","text":"Assume x holds.",
                                       "source":source,"quality_status":"accepted","page_number":1,
                                       "blocks":[{"block_id":"condition","block_type":"theorem",
                                                  "bbox":[0,0,2,2],"text":"Assume x holds."}]}]
        formula = {"version_id":version,"candidate_id":"eqc-a","raw_latex":r"x^2","page_number":1,
                   "bbox":[0,0,2,2],"source":source}
        bundle["equation_candidates.jsonl"] = [formula]
        bundle["equations.jsonl"] = [{**formula,"latex":"x^{2}"}]
        repo,_ = populate(self.root)
        self.addCleanup(repo.db.close)
        cached = build_evidence(repo.versions(False),bundle,[])
        equation, = (r for r in cached["evidence.jsonl"] if r["evidence_scope"]=="equation_candidate")
        condition, = cached["theorem_conditions.jsonl"]
        review = {"reviewer":"fixture","decision":"approved","conditions_complete":True,
                  "equation_candidate_id":"eqc-a","condition_evidence_ids":[condition["evidence_id"]],
                  "binding_sha256":fingerprint([equation["evidence_id"],"x^{2}","parts",
                                               [condition["review_binding_sha256"]]])}
        result = build_evidence(repo.versions(False),bundle,[],condition_reviews=[review])
        self.assertEqual(len(result["claims.jsonl"]),1)
        self.assertEqual(result["equations.jsonl"][0]["raw_latex"],"x^{2}")
        bundle["documents.jsonl"][0]["blocks"][0]["text"]="Assume y holds."
        with self.assertRaisesRegex(ValueError,"Stale"):
            build_evidence(repo.versions(False),bundle,[],condition_reviews=[review])

    def test_named_snapshot_is_immutable_and_core_replays_identically(self):
        datasets = {name:[] for name in NAMES}
        datasets["evidence.jsonl"] = [{"evidence_id":"one","text":"x","parser_run_path":"temp-a"}]
        p, manifest = publish(self.root,"pilot",datasets,{},{"profile":"standard"})
        datasets["evidence.jsonl"][0]["parser_run_path"] = "temp-b"
        repeat, second = publish(self.root,"pilot",datasets,{},{"profile":"standard"})
        self.assertEqual((p,manifest),(repeat,second))
        datasets["evidence.jsonl"][0]["text"]="y"
        new, _ = publish(self.root,"pilot",datasets,{},{"profile":"standard"},previous=p)
        self.assertNotEqual(p,new)
        self.assertEqual(read_json(new/"change_manifest.json")["changed"],["one"])
        self.assertEqual(verify(p)["snapshot_id"],p.name)
        (p/"evidence.jsonl").write_text("corrupt",encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"checksum"):
            verify(p)

    def test_text_delta_tracks_additions_and_removals(self):
        self.assertEqual(changes([{"evidence_id":"old"}],[{"evidence_id":"new"}]),
                         {"added":["new"],"removed":["old"],"changed":[]})

    def test_plan_and_dry_run_do_not_initialize_campaign(self):
        target = self.root/"nested"/"campaign"
        cli = build_cli()
        for command in ("plan","run"):
            opts = cli.parse_args([command,"--root",str(target),"--dry-run"])
            self.assertEqual(execute(opts)["status"],"planned")
        self.assertFalse(target.exists())

    def test_selector_prefers_exact_version_and_handles_doi(self):
        latest = record("2410.12551v2",arxiv_id="2410.12551",doi="10.0000/example")
        older = record("2410.12551v1",arxiv_id="2410.12551")
        self.assertEqual(resolve_selector("2410.12551v1",[latest],[older]),older)
        self.assertEqual(resolve_selector("https://doi.org/10.0000/EXAMPLE",[latest],[]),latest)


class RoutingTests(unittest.TestCase):
    def test_formula_risk_has_docling_fallback_with_clear_explanation(self):
        limits = {"thresholds":{"high":.6}}
        assess = {"risk":{"text_risk":.3,"formula_risk":.8,"layout_risk":.2}}
        self.assertEqual(route(assess,limits),("C",["mineru","docling"],"mathematical_content_or_glyph_risk"))
        assess["risk"]["layout_risk"] = .95
        self.assertEqual(route(assess,limits)[:2],("D",["docling","mineru"]))
        assess["risk"] = {"text_risk":.1,"formula_risk":.2,"layout_risk":.2,"evidence_priority":1.0}
        self.assertEqual(route(assess,limits)[:2],("A",[]))
