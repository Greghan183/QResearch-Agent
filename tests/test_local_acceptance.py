"""Regression coverage for baseline recovery and parser-device isolation."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ingestion.parser_runner import PAPERS, identity, read_paper, write_json
from ingestion.parsers.base import BackendInfo, ParseOptions
from ingestion.parsers.worker import block_external_io
from ingestion.recover_baseline import recover
from ingestion.repository import Artifact
from ingestion.scheduler import Scheduler, initialize_campaign
from ingestion.task_queue import TaskQueue
from literature_fixtures import pdf_bytes, populate, record, write_input


class LocalAcceptanceTests(unittest.TestCase):
    def test_specialized_cache_depends_on_device_runtime_and_model(self):
        cpu = BackendInfo(True, "2.153.0", "weights")
        cuda = BackendInfo(True, "2.153.0", "weights", device="cuda", runtime={"torch": "2.11"})
        key = identity("sha", PAPERS[0], "docling", cpu, ParseOptions(), [1, 3])
        gpu = identity("sha", PAPERS[0], "docling", cuda, ParseOptions(device="cuda"), [1, 3])
        self.assertNotEqual(key, gpu)
        self.assertNotEqual(gpu, identity("sha", PAPERS[0], "docling", cuda, ParseOptions(device="auto"), [1, 3]))
        self.assertNotEqual(gpu, identity("sha", PAPERS[0], "docling",
            BackendInfo(True, "2.153.0", "different", device="cuda"), ParseOptions(device="cuda"), [1, 3]))
        self.assertEqual(identity("sha", PAPERS[0], "pymupdf", cpu, ParseOptions(), [1]),
                         identity("sha", PAPERS[0], "pymupdf", cpu, ParseOptions(device="cuda"), [1]))

    def test_offline_worker_rejects_network_and_process_creation(self):
        for event in ("socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system"):
            with self.subTest(event=event), self.assertRaises(PermissionError):
                block_external_io(event, ())
        block_external_io("open", ())

    def test_partial_recovery_reuses_local_pdf_and_parsed_output(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root/"source"
            source.mkdir()
            raw = pdf_bytes()
            checksum = sha256(raw).hexdigest()
            (source/"a differently named PDF.pdf").write_bytes(raw)
            history = root/"history.json"
            write_json(history, {"files": [
                {"path": f"old/{version}.pdf", "bytes": len(raw),
                 "sha256": checksum if version == PAPERS[0] else "0"*64}
                for version in PAPERS
            ]})
            metadata = write_input(root, [record(v) for v in PAPERS])
            baseline = root/"baseline"
            first = recover(baseline, metadata, history, (source,))
            self.assertEqual(first["status"], "pending_incomplete")
            self.assertTrue(first["versions"][PAPERS[0]]["historical_match"])
            self.assertEqual(first["p0"]["success"], 1)
            self.assertEqual(first["versions"][PAPERS[0]]["parser"]["processed_pages"], [1, 2, 3])
            repeat = recover(baseline, metadata, history)
            self.assertEqual(first["baseline_id"], repeat["baseline_id"])
            self.assertTrue(repeat["versions"][PAPERS[0]]["parser"]["cache_hit"])
            campaign = root/"campaign"
            with self.assertRaises(ValueError):
                initialize_campaign(campaign, baseline)
            self.assertTrue(initialize_campaign(campaign, baseline, allow_partial=True))
            self.assertEqual(read_paper(campaign, PAPERS[0])[2], checksum)

    def test_expired_pdf_lease_reconciles_verified_file_without_budget(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            version = PAPERS[0]
            repo, run = populate(root, [record(version)])
            clock = [100]
            with repo, TaskQueue(root/"tasks.db", lambda: clock[0]) as queue:
                scheduler = Scheduler(root,repo,queue,None,ParseOptions(),{},max_downloads=0,
                                      traffic=0,max_enhanced_pages=0,max_retries=1,offline=True,client=None)
                versions = scheduler.queue_base([{"version_id":version}])
                task = scheduler.download_ids[version]
                lease = queue.claim("worker",10,task_id=task)
                raw = pdf_bytes()
                (root/"valid.pdf").write_bytes(raw)
                repo.save_artifact(Artifact(version,"pdf","success","valid.pdf",
                                            sha256(raw).hexdigest(),len(raw)),run)
                self.assertFalse(queue.adopt_verified_download(lease,{"verified_artifact":"hash"}))
                clock[0] += 11
                scheduler.download(versions)
                self.assertEqual(queue.get(task)["status"],"SUCCEEDED")
                self.assertEqual(scheduler.stats["pdf_cache_lease_reconciled"],1)
                self.assertEqual(queue.used("new_pdf_attempts"),0)
