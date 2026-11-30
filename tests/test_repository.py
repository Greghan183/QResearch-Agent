from pathlib import Path
import sqlite3
import tempfile
import unittest

from ingestion.models import PaperMetadata, file_id
from ingestion.repository import Artifact, Repository, corpus_lock
from literature_fixtures import record, write_input


class RepositoryTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.repo = Repository(self.root / "literature.db")
        self.addCleanup(self.repo.db.close)
        self.run = self.repo.start_run("ingest", {})

    def ingest(self, *rows):
        return self.repo.ingest(write_input(self.root, rows), self.run)

    def test_initialization_and_foreign_keys(self):
        self.assertEqual(self.repo.counts(), {
            "papers": 0, "paper_versions": 0, "artifacts": 0, "ingestion_runs": 1, "run_events": 0,
        })
        self.assertEqual(self.repo.db.execute("PRAGMA foreign_keys").fetchone()[0], 1)
        with self.assertRaises(sqlite3.IntegrityError):
            self.repo.save_artifact(Artifact("2410.12551v1", "pdf", "failed"), self.run)

    def test_import_and_missing_fields(self):
        self.assertEqual(self.ingest(record()), {"accepted": 1, "candidates": 1, "new_versions": 1, "rejected": 0})
        paper, = self.repo.versions()
        self.assertEqual(paper["document_id"], "arxiv:2410.12551v1")
        self.assertIsNone(paper["doi"])
        self.assertEqual(paper["license"], "unknown")
        self.assertEqual(paper["publication_status"], "unknown")

    def test_reimport_preserves_cached_state_and_first_seen(self):
        self.ingest(record())
        before, = self.repo.versions()
        artifact = Artifact(before["version_id"], "pdf", "success", path="sample.pdf", sha256="a", size=1)
        self.repo.save_artifact(artifact, self.run)
        pages = Artifact(before["version_id"], "pages", "success", path="sample.jsonl", sha256="b", size=2)
        self.repo.save_artifact(pages, self.run)
        self.assertEqual(self.ingest(record(topics=["QEC"]))["new_versions"], 0)
        after, = self.repo.versions()
        self.assertEqual(after["first_seen_at"], before["first_seen_at"])
        self.assertGreater(after["last_seen_at"], before["last_seen_at"])
        self.assertEqual(after["topics"], ["QEC", "QSV"])
        self.assertEqual(self.repo.get_artifact(before["version_id"], "pdf"), artifact)
        self.assertEqual(self.repo.get_artifact(before["version_id"], "pages"), pages)
        self.assertEqual(self.repo.counts()["paper_versions"], 1)
        self.assertEqual(self.repo.counts()["papers"], 1)

    def test_new_version_keeps_history(self):
        self.ingest(record())
        old = Artifact("2410.12551v1", "pdf", "success", path="raw/pdf/2410.12551v1.pdf")
        self.repo.save_artifact(old, self.run)
        self.ingest(record("2410.12551v10", title="Revised"))
        self.assertEqual(self.repo.counts()["papers"], 1)
        self.assertEqual(self.repo.counts()["paper_versions"], 2)
        self.assertEqual(next(self.repo.versions())["title"], "Revised")
        self.assertEqual(self.repo.get_artifact(old.version_id, "pdf"), old)

    def test_outdated_record_does_not_replace_latest(self):
        self.ingest(record("2410.12551v10", title="Revised"))
        self.ingest(record("2410.12551v9", title="Older"))
        self.assertEqual(next(self.repo.versions())["version_id"], "2410.12551v10")
        self.assertEqual([p["title"] for p in self.repo.versions(False)], ["Older", "Revised"])

    def test_legacy_ids_and_doi(self):
        self.ingest(record("quant-ph/9711021v1", doi=" HTTPS://doi.org/10.1103/EXAMPLE.A "))
        paper, = self.repo.versions()
        self.assertEqual(paper["arxiv_id"], "quant-ph/9711021")
        self.assertEqual(file_id(paper["version_id"]), "quant-ph__9711021v1")
        self.assertEqual(paper["doi"], "10.1103/example.a")
        self.assertEqual(paper["publication_status"], "unknown")
        with self.assertRaises(ValueError):
            PaperMetadata.from_record(record("../payloadv1"))

    def test_curated_license_and_publication_status_remain_explicit(self):
        self.ingest(record(license="CC BY 4.0", journal_ref="Journal citation"))
        paper, = self.repo.versions()
        self.assertEqual((paper["license"], paper["publication_status"]), ("unknown", "unknown"))
        self.ingest(record(
            license="CC BY 4.0", license_verified_source="https://arxiv.org/license",
            publication_status="peer_reviewed", publication_status_verified_source="https://example.org/evidence",
        ))
        self.ingest(record())
        paper, = self.repo.versions()
        self.assertEqual(paper["license"], "CC BY 4.0")
        self.assertEqual(paper["license_verified_source"], "https://arxiv.org/license")
        self.assertEqual(paper["publication_status"], "peer_reviewed")

    def test_bad_line_isolated(self):
        path = write_input(self.root, [record()])
        with path.open("ab") as stream:
            stream.write(b'{"bad":\n\xff\n[]\n')
            stream.write(b'{"version_id":"1804.04509v3","title":"A second title"}\n')
        counts = self.repo.ingest(path, self.run)
        self.assertEqual((counts["accepted"], counts["rejected"]), (2, 3))
        self.assertEqual([event["detail"]["line"] for event in self.repo.events(outcomes=("rejected",))], [2, 3, 4])

    def test_corpus_cli_writers_are_serialized(self):
        with corpus_lock(self.root), self.assertRaises(RuntimeError):
            with corpus_lock(self.root):
                self.fail("A second writer unexpectedly acquired the lock")
        with corpus_lock(self.root):
            pass
