from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

from ingestion.parser import QualityConfig, parse_papers, read_pages, reading_order
from ingestion.repository import Artifact
from literature_fixtures import pdf_bytes, populate


class ParserTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.repo, self.run_id = populate(self.root)
        self.addCleanup(self.repo.db.close)
        self.paper, = self.repo.versions()

    def save_pdf(self, body):
        path = self.root / "synthetic.pdf"
        path.write_bytes(body)
        self.repo.save_artifact(Artifact(
            self.paper["version_id"], "pdf", "success", path.name, sha256(body).hexdigest(), len(body),
        ), self.run_id)

    def parse(self, config=None):
        return parse_papers(self.repo, self.root, self.run_id, [self.paper], config or QualityConfig())

    def test_required_page_fields_and_bbox(self):
        self.save_pdf(pdf_bytes())
        self.assertEqual(self.parse()["success"], 1)
        pages = self.repo.get_artifact(self.paper["version_id"], "pages")
        rows = list(read_pages(self.root / pages.path))
        self.assertEqual([row["page_number"] for row in rows], [1, 2, 3])
        self.assertEqual(rows[0]["section_hint"], "Introduction")
        self.assertIn("test paragraph", rows[0]["raw_text"])
        self.assertIn("empty_text", rows[1]["quality_flags"])
        self.assertEqual(len(rows[0]["blocks"][0]["bbox"]), 4)
        self.assertEqual(rows[0]["blocks"][0]["source_index"], 0)
        self.assertIn("[1]", rows[2]["cleaned_text"])

    def test_invalid_pdf_records_failure(self):
        self.save_pdf(b"Not a PDF.")
        self.assertEqual(self.parse()["failed"], 1)
        pages = self.repo.get_artifact(self.paper["version_id"], "pages")
        self.assertEqual(pages.error_type, "InvalidPDF")
        self.assertIsNone(pages.path)

    def test_cache_checks_pdf_parser_flags_and_derived_bytes(self):
        self.save_pdf(pdf_bytes())
        self.assertEqual(self.parse()["success"], 1)
        self.assertEqual(self.parse()["skipped"], 1)
        self.assertEqual(self.parse(QualityConfig(sparse_chars=42))["success"], 1)
        artifact = self.repo.get_artifact(self.paper["version_id"], "pages")
        (self.root / artifact.path).write_bytes(b"corrupt")
        self.assertEqual(self.parse(QualityConfig(sparse_chars=42))["success"], 1)

    def test_two_column_reorders_without_changing_native_order(self):
        def block(index, bbox):
            return {"bbox": bbox, "text": "A sufficiently long sentence in the column", "source_index": index}
        native = [block(0, [10, 0, 590, 20]), block(1, [320, 35, 560, 110]),
                  block(2, [40, 40, 280, 90]), block(3, [45, 95, 270, 130])]
        ordered, layout, _ = reading_order(native, 600)
        self.assertEqual(layout, "two_column")
        self.assertEqual([b["source_index"] for b in ordered], [0, 2, 3, 1])
        self.assertEqual([b["source_index"] for b in native], [0, 1, 2, 3])
