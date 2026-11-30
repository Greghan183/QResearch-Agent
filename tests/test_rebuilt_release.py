"""Regression tests for interfaces recovered from the release bundles."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ingestion.arxiv_client import parse_feed
from ingestion.parser_runner import PAPERS, read_paper
from ingestion.parsers.specialized import docling_records, mineru_records
from ingestion.repository import Artifact
from ingestion.scale_pipeline import build_cli, execute
from ingestion.scheduler import initialize_campaign
from literature_fixtures import pdf_bytes, populate, record, write_input


class RebuiltReleaseTests(unittest.TestCase):
    def test_atom_retains_exact_arxiv_identity(self):
        feed = b'''<feed xmlns="http://www.w3.org/2005/Atom">
        <entry><id>http://arxiv.org/abs/quant-ph/9705052v2</id><title>Test fixture</title>
        <summary>Abstract</summary><author><name>Author</name></author>
        <category term="quant-ph"/></entry></feed>'''
        paper, = parse_feed(feed, "stabilizer")
        self.assertEqual(paper["version_id"], "quant-ph/9705052v2")
        self.assertEqual(paper["pdf_url"], "https://arxiv.org/pdf/quant-ph/9705052v2")
        with self.assertRaisesRegex(ValueError, "versioned"):
            parse_feed(feed.replace(b"9705052v2", b"9705052"), "stabilizer")

    def test_native_docling_uses_physical_page_and_coordinate_origin(self):
        ref = "#/texts/0"
        native = {"pages": {"1": {"size": {"width": 100, "height": 200}}},
                  "body": {"children": [{"$ref": ref}]},
                  "texts": [{"self_ref": ref, "label": "formula", "text": "a^2", "prov": [
                      {"page_no": 1, "bbox": {"l": 5, "t": 180, "r": 30, "b": 160,
                                              "coord_origin": "BOTTOMLEFT"}}]}]}
        blocks, formulas, covered = docling_records(native, [(100, 200, 0)]*3, [3], {"formula_enabled": True})
        self.assertEqual(covered, {3})
        self.assertEqual(blocks[3][0]["bbox"], [5, 20, 30, 40])
        self.assertEqual(formulas[0]["latex"], "a^2")
        _, disabled, _ = docling_records(native, [(100, 200, 0)]*3, [3], {"formula_enabled": False})
        self.assertIsNone(disabled[0]["latex"])

    def test_native_mineru_validates_coordinate_frame_and_preserves_missing_latex(self):
        native = [{"type": "equation", "page_idx": 0, "bbox": [100, 50, 300, 100]}]
        middle = {"pdf_info": [{"page_idx": 0, "page_size": [100, 200]}]}
        _, formula, covered = mineru_records(native, middle, [(100, 200, 0)], [1], {"formula_enabled": True})
        self.assertEqual(covered, {1})
        self.assertEqual(formula[0]["bbox"], [10, 10, 30, 20])
        self.assertIsNone(formula[0]["latex"])
        _, other, _ = mineru_records(native, middle, [(100, 200, 90)], [1], {"formula_enabled": True})
        self.assertIsNone(other[0]["bbox"])

    def test_bootstrap_preserves_pdf_paths_and_cache_recovery(self):
        with TemporaryDirectory() as temp:
            top = Path(temp)
            baseline, campaign = top/"baseline", top/"campaign"
            baseline.mkdir()
            repo, run = populate(baseline, [record(version) for version in PAPERS])
            source = pdf_bytes()
            checksum = sha256(source).hexdigest()
            (baseline/"old").mkdir()
            for index, version in enumerate(PAPERS):
                path = f"old/{index}.pdf"
                (baseline/path).write_bytes(source)
                repo.save_artifact(Artifact(version, "pdf", "success", path, checksum, len(source)), run)
            repo.db.close()

            self.assertTrue(initialize_campaign(campaign, baseline))
            self.assertEqual(read_paper(campaign, PAPERS[-1])[1].relative_to(campaign).as_posix(), "old/4.pdf")
            cli = build_cli()
            shared = ["--root", str(campaign), "--baseline", str(baseline), "--offline"]
            first = execute(cli.parse_args(["run", *shared]))
            self.assertEqual(first["operations"].get("parser_runs"), 5)
            name, = (campaign/"processed/parsers/pymupdf"/PAPERS[0]).glob("*")
            item, = name.glob("*/paper.json")
            item.write_text("corrupt", encoding="utf-8")
            second = execute(cli.parse_args(["resume", *shared]))
            self.assertEqual(second["operations"].get("parser_runs"), 1)
            self.assertEqual(second["operations"].get("parser_cache_hits"), 4)
            self.assertEqual(second["operations"].get("pdf_downloaded", 0), 0)
            self.assertEqual(second["snapshot_id"], first["snapshot_id"])
            self.assertEqual((baseline/"old/0.pdf").read_bytes(), source)

    def test_metadata_only_can_resume_and_rejects_online_budget(self):
        with TemporaryDirectory() as temp:
            top = Path(temp)
            inp = write_input(top, [record(PAPERS[0], arxiv_id=PAPERS[0].split("v")[0])])
            campaign = top/"campaign"
            args = ["--root", str(campaign)]
            cli = build_cli()
            setup = ["run", *args, "--input", str(inp), "--metadata-only"]
            with self.assertRaisesRegex(ValueError, "offline"):
                execute(cli.parse_args([*setup, "--online"]))
            self.assertFalse(campaign.exists())
            first = execute(cli.parse_args(setup))
            resumed = execute(cli.parse_args(["resume", *args]))
            self.assertEqual(first["quality"]["abstracts"], 1)
            self.assertEqual(first["quality"]["pdf_pages"], 0)
            self.assertEqual(first["snapshot_id"], resumed["snapshot_id"])
