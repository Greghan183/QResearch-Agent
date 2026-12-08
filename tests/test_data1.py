"""Offline Data-1 tests. All request sends use an in-process fake."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

from ingestion.parser_runner import write_json
from ingestion.parsers.schema import fingerprint
from ingestion.task_queue import TaskQueue
from llm_client import ModelError
from qa_generation import data1, pipeline
from qa_generation.admission import POLICY
from qa_generation.data1_ledger import RequestLedger, STAGE_CAPS
from qa_generation.quality import INDEXED_DRAFT

SCHEMA = {"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}}
SETTINGS = {"context": 4096, "seed": 28, "max_calls": 50, "max_tokens": 233800}
MODEL = "qwen3.5:9b"


def response(data):
    return {"text": json.dumps(data, ensure_ascii=False), "done": True, "done_reason": "stop", "model": MODEL,
            "input_tokens": 7, "output_tokens": 3, "elapsed_seconds": 0.001}


class FakeClient:
    def __init__(self, function=None):
        self.function = function or (lambda *_: response({"ok": True}))
        self.calls = 0

    def structured(self, messages, schema, **_):
        self.calls += 1
        return self.function(messages, schema)


def failed(*_):
    raise ModelError("offline fake error")


class Interrupted(BaseException):
    pass


class LedgerTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.queue = TaskQueue(self.root / "tasks.db")
        self.addCleanup(self.queue.db.close)
        self.ledger = RequestLedger(self.root, self.queue)
        self.key = self.queue.add("TEST", "inputs", "config")
        self.item = self.queue.get(self.key)

    def authorize(self, total=2, **stages):
        return self.ledger.authorize(total, dict.fromkeys(STAGE_CAPS, 0) | stages, "test-only", "fake only")

    def request(self, client, name="draft", value="input", stage="generation", ledger=None):
        ledger = ledger or self.ledger
        return ledger.request(stage, data1.TASK_IDS[0], MODEL, "", self.root, ledger.queue, SETTINGS,
                              client, self.item, name, [{"role": "user", "content": value}], SCHEMA, 160)

    def test_unauthorized_never_invokes_client(self):
        client = FakeClient()
        with self.assertRaisesRegex(pipeline.BudgetExceeded, "NO_PRODUCTION_AUTHORIZATION"):
            self.request(client)
        self.assertEqual(client.calls, 0)
        self.assertEqual(self.ledger.budget_status()["attempted"], 0)

    def test_total_limit(self):
        self.authorize(1, generation=2)
        client = FakeClient()
        self.request(client)
        with self.assertRaisesRegex(pipeline.BudgetExceeded, "TOTAL_LIMIT"):
            self.request(client, "next")
        self.assertEqual(client.calls, 1)

    def test_stage_limit_and_successful_reservation(self):
        self.authorize(generation=1, verification=1)
        def check(*_):
            self.assertEqual(self.queue.used("qa_calls_reserved"), 1)
            self.assertEqual(self.ledger.budget_status()["request_states"], {"RESERVED": 1})
            return response({"ok": True})
        client = FakeClient(check)
        self.request(client)
        with self.assertRaisesRegex(pipeline.BudgetExceeded, "STAGE_LIMIT"):
            self.request(client, "next")
        self.assertEqual(self.ledger.budget_status()["reserved_tokens"], 4256)

    def test_failed_requests_are_charged_and_unchanged_failure_cannot_resend(self):
        self.authorize(generation=2)
        client = FakeClient(failed)
        with self.assertRaises(ModelError):
            self.request(client)
        with self.assertRaises(ModelError):
            self.request(client)
        self.assertEqual(client.calls, 1)
        self.assertEqual(self.ledger.budget_status()["request_states"], {"FAILED": 1})

    def test_matching_cache_is_free_and_mismatched_input_is_blocked(self):
        self.authorize(1, generation=1)
        client = FakeClient()
        saved = self.request(client)
        self.assertEqual(self.request(client), saved)
        with self.assertRaisesRegex(pipeline.BudgetExceeded, "UNBOUND_OR_CHANGED_CACHE"):
            self.request(client, value="different")
        self.assertEqual(client.calls, 1)
        self.assertEqual(self.ledger.budget_status()["cache_hits"], 1)

    def test_modified_delivered_receipt_blocks_before_retry(self):
        self.authorize(2, generation=2)
        client = FakeClient()
        self.request(client)
        path = next(self.root.glob("raw/*/draft.json"))
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved["response"] = response({"ok": False})
        saved["response_sha256"] = fingerprint(saved["response"])
        write_json(path, saved)
        with self.assertRaisesRegex(pipeline.BudgetExceeded, "CACHE_INTEGRITY_ERROR"):
            self.request(client)
        self.assertEqual(client.calls, 1)

    def test_pending_reservation_without_receipt_never_resends(self):
        self.authorize(generation=2)
        def crash(*_):
            raise Interrupted()
        client = FakeClient(crash)
        with self.assertRaises(Interrupted):
            self.request(client)
        unresolved, = self.ledger.inspect_interrupted()
        self.assertEqual(unresolved["state"], "UNCERTAIN_REQUEST")
        with self.assertRaisesRegex(pipeline.BudgetExceeded, "UNCERTAIN_REQUEST"):
            self.request(client)
        self.ledger.abandon(unresolved["request_id"], "offline operator resolution")
        with self.assertRaisesRegex(pipeline.BudgetExceeded, "ABANDONED"):
            self.request(client)
        self.assertEqual(self.ledger.budget_status()["attempted"], 1)

    def test_complete_receipt_recovers_without_resending(self):
        self.authorize(generation=1)
        def crash_after_write(*_):
            name = f"raw/{self.key[:24]}/draft.json"
            receipt = self.queue.db.execute("SELECT request_id FROM data1_requests").fetchone()[0]
            raw = response({"ok": True})
            write_json(self.root / name, {"request_sha256": receipt, "response_sha256": fingerprint(raw), "response": raw})
            raise Interrupted()
        client = FakeClient(crash_after_write)
        with self.assertRaises(Interrupted):
            self.request(client)
        self.assertEqual(self.ledger.inspect_interrupted(), [])
        self.request(client)
        self.assertEqual(client.calls, 1)
        self.assertEqual(self.ledger.budget_status()["request_states"], {"DELIVERED": 1})

    def test_concurrent_duplicate_and_total_cannot_send_twice(self):
        self.authorize(1, generation=2)
        entered, release = Event(), Event()
        def block(*_):
            entered.set()
            if not release.wait(5):
                raise AssertionError("Fake concurrency test timed out")
            return response({"ok": True})
        client = FakeClient(block)
        def send(which):
            with TaskQueue(self.root / "tasks.db") as queue:
                return self.request(client, name=which, ledger=RequestLedger(self.root, queue))
        with ThreadPoolExecutor(2) as pool:
            first = pool.submit(send, "draft")
            try:
                self.assertTrue(entered.wait(5))
                for name in ("draft", "second"):
                    with self.assertRaises(pipeline.BudgetExceeded):
                        pool.submit(send, name).result(timeout=8)
            finally:
                release.set()
            first.result(timeout=8)
        self.assertEqual(client.calls, 1)
        self.assertEqual(self.ledger.budget_status()["attempted"], 1)

    def test_atomic_rollback_includes_stage_row(self):
        self.authorize(1, generation=1)
        client = FakeClient()
        with self.assertRaisesRegex(pipeline.BudgetExceeded, "qa_token_ceiling_reserved"):
            self.ledger.request("generation", data1.TASK_IDS[0], MODEL, "", self.root, self.queue,
                                {**SETTINGS, "max_tokens": 1}, client, self.item, "draft", [], SCHEMA, 160)
        self.assertEqual(self.ledger.budget_status()["attempted"], 0)
        self.assertEqual(client.calls, 0)

    def test_two_consecutive_model_failures_pause_sends(self):
        self.authorize(3, generation=3)
        client = FakeClient(failed)
        for name in ("first", "second"):
            with self.assertRaises(ModelError):
                self.request(client, name)
        with self.assertRaisesRegex(pipeline.BudgetExceeded, "CONSECUTIVE_FAILURE_PAUSE"):
            self.request(client, "third")
        self.assertEqual(client.calls, 2)


class ActualPlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiled = data1.compile_plan()
        cls.index = cls.compiled[4]
        cls.plan = data1.read_json(data1.PLAN)

    def test_original_plan_maps_and_pilots_are_mixed(self):
        _, specs, tasks, audit, _, _, _, manifest = self.compiled
        self.assertEqual(len(specs), 20)
        self.assertTrue(all(row["status"] == "PASS" for row in audit))
        batches = manifest["pilot_batches"]
        self.assertEqual([len(group) for group in batches.values()], [5, 5, 10])
        self.assertEqual(len(set(sum(batches.values(), []))), 20)
        by_id = {t["task_id"]: t for t in tasks}
        for key in ("Pilot-A", "Pilot-B"):
            self.assertEqual({by_id[tid]["family"] for tid in batches[key]}, {"QEC", "QSV"})

    def test_bad_pdf_or_evidence_sha_is_quarantined(self):
        for field in ("artifact_sha256", "content_hash"):
            with self.subTest(field=field):
                bad = deepcopy(self.plan)
                bad["tasks"][0]["evidence_refs"][0][field] = "0" * 64
                specs, audit = data1.map_tasks(bad, self.index)
                self.assertEqual(len(specs), 19)
                self.assertEqual(audit[0]["status"], "QUARANTINED")

    def test_wrong_snapshot_and_duplicate_id_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Wrong Data-1"):
            data1.map_tasks({**self.plan, "source_snapshot": "0" * 64}, self.index)
        plan = deepcopy(self.plan)
        plan["tasks"][0]["task_id"] = plan["tasks"][1]["task_id"]
        with self.assertRaisesRegex(ValueError, "unique"):
            data1.map_tasks(plan, self.index)

    def test_modified_disk_mapping_fails_frozen_load(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "isolated"
            data1.prepare(root, self.compiled)
            path = root / "task_mapping.json"
            mapping = json.loads(path.read_text(encoding="utf-8"))
            mapping[0]["physical_page"] += 1
            write_json(path, mapping)
            with self.assertRaisesRegex(ValueError, "manifest or evidence audit"):
                data1.load_run(root, self.compiled)

    def test_revision_strictly_reverifies_and_needs_a_fresh_human_review(self):
        config, specs, tasks, _, index, protected, history, _ = self.compiled
        with TemporaryDirectory() as temp:
            root = Path(temp) / "isolated"
            data1.prepare(root, self.compiled)
            data1.load_run(root, self.compiled)
            with TaskQueue(root / "tasks.db") as queue:
                l = RequestLedger(root, queue)
                l.authorize(4, dict.fromkeys(STAGE_CAPS, 1), "test-only", "fake only")
                idx = 6
                item = queue.get(pipeline.queue_tasks(queue, config, specs)[idx])
                task = tasks[idx]
                tid = task["task_id"]
                answers = iter(("泄漏错误会使量子系统离开计算子空间。", "量子系统发生泄漏时会逸出计算子空间。"))
                def replies(_messages, schema):
                    if schema == INDEXED_DRAFT:
                        answer = next(answers)
                        return response({"question": "在硅表面码架构中，泄漏错误会使量子系统离开哪个子空间？",
                                         "answer": answer, "question_type": "concept_definition", "difficulty": "intermediate",
                                         "answerable": True, "refusal_reason": "", "mathematical_conditions": [],
                                         "key_claims": [{"claim": answer, "evidence_slot": 1, "quote_slot": 1}]})
                    return response({"claims": [{"unit": 1, "slots": [1], "support": "s", "reason_code": "DIRECT"}],
                                     "conditions": "complete"})
                client = FakeClient(replies)
                def run(stage):
                    return data1.execute_stage(l, config, task, item, specs[idx], index, protected, stage, client)
                self.assertEqual(run("generation"), "generated")
                self.assertEqual(run("verification"), "auto_passed")
                self.assertEqual(data1.overview(l, history)["formal_qualified_count"], 0)
                original = data1.candidate_rows(l)[tid]["candidate_hash"]
                data1.save_review(l, {"task_id": tid, "candidate_sha256": original, "reviewer": "offline fixture",
                                      "decision": "revise", "notes": "请澄清措辞。"})
                self.assertEqual(run("revision"), "generated")
                amended = data1.candidate_rows(l)[tid]
                self.assertNotEqual(amended["candidate_hash"], original)
                self.assertIsNone(amended["review"])
                self.assertIsNone(amended["gate"])
                review = {"task_id": tid, "candidate_sha256": amended["candidate_hash"], "reviewer": "offline fixture",
                          "decision": "accept", "criteria": dict.fromkeys(data1.REVIEW_FIELDS, True)}
                with self.assertRaises(ValueError):
                    data1.save_review(l, review)
                self.assertEqual(run("revision-verification"), "auto_passed")
                data1.save_review(l, review)
                self.assertEqual(data1.overview(l, history)["formal_qualified_count"], 0)
                self.assertEqual(client.calls, 4)

    def test_only_current_review_with_criteria_license_and_reviewer_can_count(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            history = root / "history.jsonl"
            history.write_text("", encoding="utf-8")
            with TaskQueue(root / "queue.db") as queue:
                l = RequestLedger(root, queue)
                tid = data1.TASK_IDS[0]
                qa = {"qa_id": "qa-fixture", "question": "独有问题", "answer": "样例解释",
                      "key_claims": [{"claim": "样例解释"}], "evidence_ids": ["fixture-only"]}
                binding = fingerprint(qa)
                l.db.execute("INSERT INTO data1_candidates VALUES (?,?,?,?,?,NULL)",
                             (tid, 0, json.dumps(qa), binding, json.dumps({"status": "admitted", "policy": POLICY})))
                base = {"task_id": tid, "candidate_sha256": binding, "decision": "accept"}
                self.assertEqual(data1.overview(l, history)["formal_qualified_count"], 0)
                with self.assertRaises(ValueError):
                    data1.save_review(l, base)
                data1.save_review(l, {**base, "reviewer": "fixture only", "criteria": dict.fromkeys(data1.REVIEW_FIELDS, True),
                                      "license": {"decision": "allowed", "purpose": "data1_qa", "reference": "fixture-license"}})
                self.assertEqual(data1.overview(l, history)["formal_qualified_count"], 1)
