from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from ingestion.corpus_builder import (
    DATA_FILES, benchmark_hints, build_records, categorize_formulas, formula_candidates, read_approvals,
    verify_bundle, write_bundle,
)
from ingestion.parser_runner import PAPERS, parse_paper, write_json
from ingestion.parsers.base import ParseOptions
from ingestion.parsers.registry import ParserRegistry
from ingestion.parsers.schema import fingerprint
from ingestion.repository import Artifact
from literature_fixtures import pdf_bytes, populate, record
from test_corpus_quality import candidate


def review(decision="approved"):
    return {"decision": decision, "reviewer": "fixture-reviewer", "reason": "fixture comparison",
            "verified_latex": r"x^{-1}"}


class CorpusTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.corpus_path = self.root / "input"
        self.corpus_path.mkdir()
        self.target = self.root / "exports" / "v2"

    def test_unapproved_formula_is_only_in_the_review_queue(self):
        formulas, queue, rejected, _ = categorize_formulas([candidate("a", "mineru")], {})
        self.assertFalse(formulas)
        self.assertFalse(rejected)
        self.assertEqual(queue[0]["quality_flags"], ["human_review_needed"])

    def test_confirmed_formula_uses_exact_human_expression(self):
        row = candidate("eqc-native", "docling", latex=r"x^{1}")
        formulas, queue, _, _ = categorize_formulas([row], {"eqc-native": review()})
        self.assertFalse(queue)
        self.assertEqual(formulas[0]["latex"], r"x^{-1}")
        self.assertEqual(formulas[0]["latex_source"], "human_checked_against_pdf")
        self.assertEqual(formulas[0]["equation_id"], "eq-native")
        self.assertEqual(formulas[0]["source"], row["source"])

    def test_approval_cannot_point_to_stale_evidence(self):
        with self.assertRaisesRegex(ValueError, "absent or superseded"):
            categorize_formulas([candidate("a", "mineru")], {"old": review()})

    def test_unlocated_candidate_cannot_be_approved(self):
        with self.assertRaisesRegex(ValueError, "verified page geometry"):
            categorize_formulas([candidate("a", "mineru", box=None, page=None)], {"a": review()})

    def test_paired_duplicate_approvals_fail_before_publishing(self):
        rows = [candidate("eqc-a", "mineru"), candidate("eqc-b", "docling")]
        with self.assertRaisesRegex(ValueError, "only one"):
            categorize_formulas(rows, {"eqc-a": review(), "eqc-b": review()})

    def test_explicit_rejection_is_retained(self):
        _, queue, rejected, _ = categorize_formulas([candidate("a", "mineru")], {"a": review("rejected")})
        self.assertFalse(queue)
        self.assertEqual(rejected[0]["quality_flags"], ["explicit_review_rejection"])

    def test_review_parser_reports_duplicate_line_and_missing_rationale(self):
        file = self.root / "in.jsonl"
        row = {"candidate_id": "a", **review()}
        file.write_text(json.dumps(row) + "\n" + json.dumps(row), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "line 2"):
            read_approvals(file)
        del row["reason"]
        file.write_text(json.dumps(row), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reason"):
            read_approvals(file)

    def test_candidate_binding_survives_path_moves_and_rejects_changed_artifact(self):
        paper = {"arxiv_id": "2410.12551", "version_id": PAPERS[0]}
        parsed = {"pages": [{"page_number": 1, "width_pt": 100, "height_pt": 100}],
                  "equations": [{"page_number": 1, "bbox": [1, 2, 3, 4], "block_id": "block",
                                 "latex": "x", "source_reference": {}, "latex_source": "recognized_from_pdf"}]}
        first, = formula_candidates(paper, parsed, {"parser_artifact_sha256": "a", "parser_run_path": "original"})
        second, = formula_candidates(paper, parsed, {"parser_artifact_sha256": "a", "parser_run_path": "moved"})
        third, = formula_candidates(paper, parsed, {"parser_artifact_sha256": "b", "parser_run_path": "moved"})
        self.assertEqual(first["candidate_id"], second["candidate_id"])
        self.assertNotEqual(second["candidate_id"], third["candidate_id"])

    def test_snapshot_is_deterministic_and_corruption_detected(self):
        meta = {"schema_version": "2.0"}
        data = ([{"doc_id": "page"}], [], [], [])
        one = write_bundle(self.target, data, meta)
        two = write_bundle(self.target, data, meta)
        self.assertEqual(one, two)
        self.assertEqual(one, verify_bundle(self.target))
        (self.target / "documents.jsonl").write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "documents.jsonl"):
            verify_bundle(self.target)

    def test_mutating_manifest_metadata_requires_a_new_snapshot_identity(self):
        body = write_bundle(self.target, ([], [], [], []), {"schema_version": "2.0", "profile": "standard"})
        body["profile"] = "changed"
        (self.target / "manifest.json").write_text(json.dumps(body), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest"):
            verify_bundle(self.target)

    def test_benchmark_hint_is_bound_to_source_and_unique_region(self):
        index = {"equations": [{
            "sample_id": "sample:1", "version_id": PAPERS[0], "pdf_sha256": "pdf",
            "page_number": 1, "bbox": [92, 25, 94, 35],
        }]}
        index["selection_sha256"] = fingerprint(index)
        path = self.root / "reports/parser_benchmark/frozen_samples.json"
        write_json(path, index)
        eq = {"page_number": 1, "bbox": [10, 20, 90, 40], "latex": "x", "block_id": "only"}
        document = {"pdf_sha256": "pdf", "equations": [eq], "parser_name": "mineru"}
        hints, _ = benchmark_hints(self.root, {("mineru", PAPERS[0]): document})
        self.assertEqual(hints[("mineru", PAPERS[0], "only")], {"sample:1"})
        document["equations"].append({**eq, "block_id": "another"})
        hints, _ = benchmark_hints(self.root, {("mineru", PAPERS[0]): document})
        self.assertFalse(hints)

    def test_corrupt_benchmark_index_is_rejected(self):
        write_json(self.root / "reports/parser_benchmark/frozen_samples.json",
                   {"equations": [], "selection_sha256": "wrong"})
        with self.assertRaisesRegex(ValueError, "index hash mismatch"):
            benchmark_hints(self.root, {})

    def test_offline_build_from_real_synthetic_pdf_and_legacy_cache(self):
        repo, run = populate(self.corpus_path, [record(PAPERS[0])])
        self.addCleanup(repo.db.close)
        source = pdf_bytes()
        (self.corpus_path / "sample.pdf").write_bytes(source)
        repo.save_artifact(Artifact(PAPERS[0], "pdf", "success", "sample.pdf",
                                    sha256(source).hexdigest(), len(source)), run)
        parser_root = self.root / "parser"
        parsed = parse_paper(ParserRegistry({}), self.corpus_path, parser_root,
                             "pymupdf", PAPERS[0], ParseOptions())
        self.assertEqual(parsed["processed_pages"], [1, 2, 3])
        data, manifest = build_records(self.corpus_path, parser_root, PAPERS[:2], "standard", {})
        self.assertEqual(manifest["counts"]["papers"], 1)
        self.assertEqual(manifest["missing_primary_versions"], [PAPERS[1]])
        self.assertEqual(manifest["counts"]["documents"], 2)
        self.assertEqual(manifest["counts"]["rejected_records"], 1)
        self.assertEqual(data[0][0]["doc_id"], "arxiv:2410.12551v1:p1")
        self.assertEqual(data[0][0]["source"]["pdf_sha256"], sha256(source).hexdigest())
        self.assertFalse(data[1])
        written = write_bundle(self.target, data, manifest)
        self.assertEqual(written, verify_bundle(self.target))
        self.assertEqual(set(written["files"]), set(DATA_FILES))
        self.assertFalse((self.corpus_path / "exports").exists())
