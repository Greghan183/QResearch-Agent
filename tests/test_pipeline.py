import json
from pathlib import Path
import tempfile
import unittest

import httpx

from ingestion.downloader import DownloadConfig
from ingestion.pipeline import build_parser, run_pipeline
from literature_fixtures import pdf_bytes, record, write_input


class PipelineTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def args(self, *args):
        return build_parser().parse_args(["--data-dir", str(self.root), *args])

    def test_dry_run_leaves_no_database_and_never_requests(self):
        write_input(self.root, [record()])
        report, code = run_pipeline(self.args("run", "--dry-run"))
        self.assertTrue(report["dry_run"])
        self.assertEqual(code, 0)
        self.assertTrue(report["plan"]["input"].endswith("candidates(1).jsonl"))
        self.assertFalse((self.root / "literature.db").exists())

    def test_full_offline_integration_and_stable_export_ids(self):
        write_input(self.root, [record(), record("quant-ph/9711021v1")])
        body = pdf_bytes()
        calls = []
        def response(request):
            calls.append(str(request.url))
            return httpx.Response(200, content=body)
        with httpx.Client(transport=httpx.MockTransport(response)) as client:
            config = DownloadConfig(interval=0)
            report1, code = run_pipeline(self.args("run"), client=client, download_config=config)
            self.assertEqual(code, 0)
            export = self.root / "exports/documents.jsonl"
            first = export.read_bytes()
            report2, code = run_pipeline(self.args("run"), client=client, download_config=config)
            self.assertEqual(code, 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(report1["stage_counts"]["parse"]["success"], 2)
        self.assertEqual(report2["stage_counts"]["download"]["skipped"], 2)
        self.assertEqual(report2["stage_counts"]["parse"]["skipped"], 2)
        self.assertEqual(report2["stage_counts"]["ingest"]["new_versions"], 0)
        self.assertEqual(first, export.read_bytes())
        self.assertEqual(report2["table_counts"]["papers"], 2)
        self.assertNotEqual(report2["run_id"], report1["run_id"])
        rows = [json.loads(line) for line in first.splitlines()]
        self.assertEqual(len(rows), 6)
        self.assertEqual(len({row["doc_id"] for row in rows}), 6)
        self.assertIn("arxiv:quant-ph/9711021v1:p2", [row["doc_id"] for row in rows])
        self.assertEqual(report2["pages"]["flags"]["empty_text"], 2)
        self.assertTrue((self.root / "reports/quality_report.md").is_file())

    def test_cache_only_and_empty_export_are_offline(self):
        write_input(self.root, [record()])
        report, code = run_pipeline(self.args("run", "--cache-only"))
        self.assertEqual(code, 3)
        self.assertEqual(report["stage_counts"]["download"]["not_attempted"], 1)
        self.assertEqual(report["stage_counts"]["export"]["documents"], 0)
        self.assertEqual((self.root / "exports/documents.jsonl").read_bytes(), b"")

    def test_missing_input_records_a_failed_run(self):
        with self.assertRaises(FileNotFoundError):
            run_pipeline(self.args("ingest"))
        report = json.loads((self.root / "reports/quality_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["table_counts"]["ingestion_runs"], 1)
        failures = (self.root / "reports/failed_items.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(json.loads(failures[0])["outcome"], "fatal")
