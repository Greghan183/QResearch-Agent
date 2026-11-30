from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ingestion.campaign_quality import assess_snapshot
from ingestion.corpus_snapshot import NAMES, publish
from ingestion.parser_runner import write_json
from ingestion.parsers.schema import fingerprint
from ingestion.task_queue import TaskQueue
from qa_generation.pipeline import export_dataset, verify_dataset
from qa_generation.quality import attach


class CorpusSnapshotTests(unittest.TestCase):
    def test_only_distinct_fully_locatable_works_count(self):
        papers = [("2410.12551v1", "one", "a"*64, 3),
                  ("2410.12551v2", "one", "b"*64, 3),
                  ("2410.12552v1", "two", "c"*64, 1)]
        bundle = {k:[] for k in NAMES}
        bundle["works.jsonl"] = [
            {"work_id":"one","title":"Title One"},{"work_id":"two","title":"Title Two"},
            {"work_id":"abstract-only","title":"Abstract Only"},
        ]
        for version, work, digest, count in papers:
            bundle["versions.jsonl"].append({"version_id":version,"work_id":work,"pdf_sha256":digest})
            bundle["paper_manifest.jsonl"].append({
                "version_id":version,"paper_id":version.split("v")[0],"pdf_sha256":digest,
                "pdf_pages":3,"processed_pages":[1,2,3],"admitted_pages":count,
                "primary_topic":"qsv","license":"unknown","source_url":"https://arxiv.org/abs/"+version})
            bundle["documents.jsonl"].extend({"version_id":version,"page_number":page,"quality_status":"accepted"}
                                            for page in range(1,count+1))
        bundle["evidence.jsonl"] = [{"evidence_id":"abstract-id","work_id":"abstract-only","evidence_scope":"abstract"}]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path, _ = publish(root,"scope",bundle,{"pdf_pages":9,"admitted_documents":7,"verified_equations":0},{})
            checksums = {p[0]:p[2] for p in papers}
            with patch("ingestion.campaign_quality.read_paper",
                       side_effect=lambda root, version: ({}, None, checksums[version])):
                result = assess_snapshot(path, root)
            self.assertEqual(result["admitted_works"], 1)
            self.assertEqual(result["works_in_metadata"], 3)
            flags = {row["version_id"]:row["flags"] for row in result["papers"]}
            self.assertEqual(flags["2410.12551v2"], ["duplicate_work"])
            self.assertEqual(flags["2410.12552v1"], ["insufficient_body"])


class QADatasetTests(unittest.TestCase):
    def test_offline_export_is_stable_and_pending_math_is_excluded(self):
        config = {"model_identity":{"model":"fixture","model_revision":"a"*64},
                  "snapshot_id":"pilot","settings":{"target_qa":2},"evidence_counts":{},
                  "split_manifest":{"work_splits":{"work-a":"generation","work-b":"generation"}}}
        refs = [{"topic":"qsv","version_id":"v1","work_id":"work-a","evidence_id":"ev-a","text":"quoted ordinary data","review_status":"unreviewed"},
                {"topic":"qec","version_id":"v2","work_id":"work-b","evidence_id":"ev-b","text":"quoted verified math","review_status":"verified"}]
        fixture = [
            {"question":"什么是量子编码？","answer":"量子编码可以保留某些信息。","question_type":"research_method"},
            {"question":"何时可以应用该定理？","answer":"在特定假设成立时可以应用。","question_type":"theorem_condition"},
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with TaskQueue(root/"tasks.db") as queue:
                for idx, (example, ref) in enumerate(zip(fixture, refs)):
                    raw = {**example,"answerable":True,"difficulty":"intermediate","mathematical_conditions":[],
                           "refusal_reason":"","key_claims":[{"claim":"claim","evidence_slot":1,"quote":ref["text"]}]}
                    item_id = queue.add("GENERATE_GROUNDED_QA",f"fixture{idx}","config",priority=-idx)
                    item = queue.claim("worker",task_id=item_id)
                    row = attach(raw,[ref],"pilot",config["model_identity"],"conf",idx)
                    queue.finish(item,"SUCCEEDED",result={"qa":row,"verified_artifact":fingerprint(row)})
            first = export_dataset(root,config,[[ref] for ref in refs])
            second = export_dataset(root,config,[[ref] for ref in refs])
            self.assertEqual(first,second)
            self.assertEqual(first["accepted_count"],1)
            self.assertEqual(first["quality_gate"]["status"],"pending")
            manifest_location = Path(first["path"])
            report = manifest_location/"qa_validation_report.json"
            write_json(report, {"modified":True})
            with self.assertRaisesRegex(ValueError,"artifact mismatch"):
                verify_dataset(manifest_location)
