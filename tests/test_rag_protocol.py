"""Offline tests of RAG candidate routing and independently anchored conditions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from ingestion.storage import write_jsonl
from llm_client import OllamaClient
from qa_generation.review_feedback import read_jsonl
from scientific_rag.answer import answer, candidate_schema
from scientific_rag.diagnostic_suite import REPORT_FILE, REVIEW_FILE, refresh_report, refresh_review
from scientific_rag.protocol_check import (
    D02_RETEST, DIAGNOSIS, LIVE, check_protected_inputs, live_plan, retest_d02_oracle,
)
from test_scientific_rag import FixtureCounter, MockModel
import test_scientific_rag as fixtures


def receipt(*, state="not_applicable", text="", excerpt="", scope=(), coverage="complete",
            support="s", reason="DIRECT", quote="Repeated syndrome measurements"):
    return {"coverage": coverage, "claims": [{
        "unit": 1, "slots": [1], "support": support, "reason_code": reason, "quote": quote,
        "condition": {"state": state, "text": text, "answer_excerpt": excerpt, "slots": list(scope)},
    }]}


class RagProtocolTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.ScientificRAGTests("test_answer_with_bound_citations_or_fail_closed")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.index, self.hits = fixture.index, fixture.hits
        self.count = FixtureCounter()
        self.draft = {"status": "refused", "answer": "重复测量可识别故障"}

    def evaluate(self, replies, *, draft=None, question="如何识别故障？"):
        return answer(self.index, question, self.hits, self.count, MockModel(replies),
                      draft=self.draft if draft is None else draft)

    def test_refused_but_substantive_candidate_still_needs_independent_verification(self):
        result = self.evaluate([receipt()])
        self.assertEqual([c["role"] for c in result["calls"]], ["verify"])
        self.assertEqual(result["status"], "answer", result)
        self.assertEqual({c["page_number"] for c in result["citations"]}, {1, 2})
        self.assertNotIn("candidate", result)

    def test_insufficient_or_empty_body_does_not_start_verifier(self):
        drafts = [
            {"status": "refused", "answer": "无法根据现有证据回答。提供的资料未包含所问数据。"},
            {"answer": "", "evidence_signal": "insufficient", "limitations": [], "evidence_slots": []},
        ]
        for draft in drafts:
            with self.subTest(draft=draft):
                result = self.evaluate([], draft=draft)
                self.assertEqual((result["status"], result["calls"], result["citations"]), ("refused", [], []))

    def test_a_refusal_leadin_does_not_hide_supported_content(self):
        draft = {"status": "refused", "answer": "无法回答全部，但重复测量可识别故障。"}

        class CapturingModel(MockModel):
            def structured(self, messages, schema, **kwargs):
                payload = json.loads(messages[1]["content"])
                assert "重复测量可识别故障" in payload["answer"]
                return super().structured(messages, schema, **kwargs)

        result = answer(self.index, "如何识别故障？", self.hits, self.count,
                        CapturingModel([receipt()]), draft=draft)
        self.assertEqual([c["role"] for c in result["calls"]], ["verify"])

    def test_candidate_wire_has_evidence_hints_and_no_publication_state(self):
        self.assertNotIn("status", candidate_schema(1)["properties"])
        draft = {"answer": "重复测量可识别故障", "evidence_signal": "content",
                 "limitations": ["只讨论测量"], "evidence_slots": [1]}

        class RecordingModel(MockModel):
            def structured(self, messages, schema, **kwargs):
                if "coverage" in schema["properties"]:
                    payload = json.loads(messages[1]["content"])
                    assert payload["candidate_limitations"] == ["只讨论测量"]
                return super().structured(messages, schema, **kwargs)

        result = answer(self.index, "如何识别故障？", self.hits, self.count,
                        RecordingModel([draft, receipt(coverage="partial")]))
        self.assertEqual(result["status"], "partial")
        self.assertTrue(result["citations"])

    def test_complete_condition_requires_bound_original_and_retained_phrase(self):
        claim = {"status": "answer", "answer": "只在读出模型保持固定时，重复测量才能识别故障"}
        good = receipt(state="complete", text="provided that the readout model stays fixed",
                       excerpt="读出模型保持固定", scope=[1])
        accepted = self.evaluate([good], draft=claim, question="这种识别的适用条件是什么？")
        self.assertEqual(accepted["status"], "answer", accepted)
        self.assertTrue(accepted["verification"]["condition_checks"][0]["ok"])
        invented = receipt(state="complete", text="provided the device is at 59 kelvin",
                           excerpt="读出模型保持固定", scope=[1])
        for wire, problem in (
            (invented, "CONDITION_NOT_ANCHORED_IN_EVIDENCE"),
            (receipt(state="complete", text="provided that the readout model stays fixed",
                     excerpt="读出模型允许任意变化", scope=[1]), "CONDITION_NOT_PRESERVED_IN_ANSWER"),
        ):
            with self.subTest(problem=problem):
                result = self.evaluate([wire], draft=claim)
                self.assertEqual(result["status"], "refused")
                self.assertEqual(result["verification"]["condition_checks"][0]["problem"], problem)

    def test_condition_excerpt_can_include_its_original_sentence_end(self):
        body = "只在读出模型保持固定时，重复测量才能识别故障。"
        wire = receipt(state="complete", text="provided that the readout model stays fixed",
                       excerpt=body, scope=[1])
        result = self.evaluate([wire], draft={"answer": body, "status": "answer"})
        self.assertEqual(result["status"], "answer")
        self.assertEqual(result["verification"]["condition_checks"][0]["answer_units"], [1])

        for excerpt in (body.removesuffix("。") + "？", "别故障。"):
            with self.subTest(excerpt=excerpt):
                wire["claims"][0]["condition"]["answer_excerpt"] = excerpt
                result = self.evaluate([wire], draft={"answer": body, "status": "answer"})
                self.assertEqual(result["status"], "refused")
                self.assertEqual(result["verification"]["condition_checks"][0]["problem"],
                                 "CONDITION_NOT_PRESERVED_IN_ANSWER")

    def test_condition_anchor_truncated_midword_still_refuses(self):
        body = "只在读出模型保持固定时，重复测量才能识别故障。"
        draft = {"answer": body, "status": "answer"}
        for text in ("provided that the readout model stays fix", "adout model stays fixed"):
            with self.subTest(text=text):
                wire = receipt(state="complete", text=text, excerpt=body, scope=[1])
                result = self.evaluate([wire], draft=draft)
                check = result["verification"]["condition_checks"][0]
                self.assertEqual((result["status"], result["citations"]), ("refused", []))
                self.assertEqual(check["answer_units"], [1])
                self.assertEqual(check["problem"], "CONDITION_TRUNCATED_IN_EVIDENCE")

    def test_invalid_quote_and_wrong_language_condition_are_both_diagnosed(self):
        draft = {"status": "answer", "answer": "在读出模型保持固定时，重复测量可识别故障"}
        wire = receipt(state="complete", text=draft["answer"], excerpt="读出模型保持固定",
                       scope=[1], quote="Repeated syndrome measurement mistakes")
        result = self.evaluate([wire], draft=draft)
        self.assertEqual((result["status"], result["reason"], result["citations"]),
                         ("error", "citation_verification_failed", []))
        self.assertEqual(result["error"]["unit"], 1)
        self.assertEqual(result["error"]["evidence_issues"], [
            {"field": "quote", "code": "VERIFIER_QUOTE_NOT_ANCHORED", "slots": [1]},
            {"field": "condition", "code": "CONDITION_NOT_ANCHORED_IN_EVIDENCE", "slots": [1]},
        ])

    def test_missing_and_uncertain_conditions_are_localized_and_refused(self):
        for state in ("missing", "uncertain"):
            result = self.evaluate([receipt(state=state, text="固定读出模型是否适用", scope=[1])])
            entry = result["verification"]["condition_checks"][0]
            self.assertEqual((entry["unit"], entry["state"], entry["slots"]), (1, state, [1]))
            self.assertIn("CONDITIONS_UNCONFIRMED", result["verification"]["reasons"])
            self.assertEqual((result["status"], result["citations"]), ("refused", []))

    def test_condition_question_cannot_use_not_applicable(self):
        result = self.evaluate([receipt()], question="识别方法的适用条件是什么？")
        self.assertEqual(result["status"], "refused")
        self.assertEqual(result["verification"]["condition_checks"][0]["problem"],
                         "CONDITION_NOT_APPLICABLE_REJECTED")

    def test_unsupported_wrong_actor_and_unanswered_question_do_not_publish(self):
        draft = {"status": "answer", "answer": "验证者控制制备设备"}
        conflict = self.evaluate([receipt(support="n", reason="CONFLICT", quote="")], draft=draft)
        self.assertEqual(conflict["status"], "refused")
        self.assertIn("CLAIM_UNSUPPORTED", conflict["verification"]["reasons"])
        unrelated = self.evaluate([receipt(coverage="none")])
        self.assertEqual((unrelated["reason"], unrelated["citations"]), ("insufficient_answer_coverage", []))

    def test_unbound_quote_invalid_slot_and_numeric_mismatch_still_fail_closed(self):
        fake = self.evaluate([receipt(quote="A nonexistent primary source says the claim is true.")])
        self.assertEqual(fake["citations"], [])
        self.assertEqual(fake["status"], "error")
        wrong_slot = receipt()
        wrong_slot["claims"][0]["slots"] = [999]
        invalid = self.evaluate([wrong_slot])
        self.assertEqual(invalid["reason"], "structured_output_error")
        quant = {"status": "answer", "answer": "重复测量49轮可识别故障"}
        numeric = self.evaluate([receipt()], draft=quant)
        self.assertIn("NUMERIC_EVIDENCE_MISMATCH", numeric["verification"]["reasons"])
        self.assertEqual(numeric["status"], "refused")


    def test_d02_retest_is_verify_only_single_use_and_charges_shared_budget(self):
        posted = []

        def local_reply(request):
            self.assertEqual((request.method, request.url.path), ("POST", "/api/chat"))
            body = json.loads(request.content)
            self.assertIn("coverage", body["format"]["properties"])
            payload = json.loads(body["messages"][1]["content"])
            self.assertEqual(payload["answer"], self.draft["answer"])
            posted.append(payload)
            return httpx.Response(200, json={
                "model": "qwen3.5:9b", "message": {"content": json.dumps(receipt())},
                "done": True, "done_reason": "stop", "prompt_eval_count": 42, "eval_count": 20,
            })

        key = ("D02", "oracle")
        question = "如何识别故障？"
        history = [
            {"kind": "request", "case_id": key[0], "route": key[1], "role": "verify",
             "delivery": "delivered", "status": "completed"},
            {"kind": "result", "case_id": key[0], "route": key[1],
             "reused_candidate": self.draft, "retained_inputs": [hit["chunk_id"] for hit in self.hits],
             "prediction": {"status": "error", "reason": "citation_verification_failed", "citations": []}},
        ]
        module = "scientific_rag.protocol_check"
        with TemporaryDirectory() as folder:
            ledger = Path(folder) / LIVE
            write_jsonl(ledger, history)
            original = ledger.read_bytes()
            args = ({"D02": {"question": question}}, {key: {"candidate": self.draft}},
                    self.index, {}, self.count, ledger, False)
            with (patch(f"{module}.protocol_cap", return_value=1),
                  patch(f"{module}.OllamaClient") as constructor):
                with self.assertRaisesRegex(ValueError, "request budget exhausted"):
                    retest_d02_oracle(*args)
                constructor.assert_not_called()
            self.assertFalse(ledger.with_name(D02_RETEST).exists())
            with (patch(f"{module}.protocol_cap", return_value=5),
                  patch(f"{module}.input_hits", return_value=self.hits),
                  patch(f"{module}.OllamaClient",
                        side_effect=lambda **kw: OllamaClient(transport=httpx.MockTransport(local_reply), **kw))):
                result = retest_d02_oracle(*args)
                repeated = retest_d02_oracle(*args)
                batch = live_plan(*args)
            self.assertEqual(len(posted), 1)
            self.assertEqual((result["attempted"], result["delivered"], result["remaining"]), (1, 1, 3))
            self.assertEqual(result["status"], "answer")
            self.assertTrue(repeated["already_recorded"])
            self.assertEqual((batch["attempted"], batch["delivered"], batch["remaining"]), (2, 2, 3))
            self.assertEqual(batch["pending"], [["D03", "dense"], ["D01", "oracle"]])
            self.assertEqual(ledger.read_bytes(), original)
            event = read_jsonl(ledger.with_name(D02_RETEST))[-1]
            self.assertEqual(event["independent_human_review"], "pending")

    def test_d02_retest_rejects_candidate_drift_before_calling_ollama(self):
        key = ("D02", "oracle")
        module = "scientific_rag.protocol_check"
        with TemporaryDirectory() as folder:
            ledger = Path(folder) / LIVE
            write_jsonl(ledger, [{
                "kind": "result", "case_id": key[0], "route": key[1],
                "reused_candidate": self.draft, "retained_inputs": [hit["chunk_id"] for hit in self.hits],
                "prediction": {"status": "error", "reason": "citation_verification_failed", "citations": []},
            }])
            records = {key: {"candidate": {**self.draft, "answer": "changed"}}}
            with (patch(f"{module}.protocol_cap", return_value=5),
                  patch(f"{module}.input_hits", return_value=self.hits),
                  patch(f"{module}.OllamaClient") as constructor):
                with self.assertRaisesRegex(ValueError, "differs from the archived request"):
                    retest_d02_oracle({"D02": {}}, records, self.index, {}, self.count, ledger, False)
                constructor.assert_not_called()
            self.assertFalse(ledger.with_name(D02_RETEST).exists())


class ProtocolResumeTests(unittest.TestCase):
    def test_only_review_artifacts_can_change_without_invalidating_resume(self):
        report = str(DIAGNOSIS / REPORT_FILE)
        review = str(DIAGNOSIS / REVIEW_FILE)
        receipt = str(DIAGNOSIS / "rag_diagnostic_results.jsonl")
        budget = str(DIAGNOSIS / "request_budget.json")
        before = {report: ["report", 2], review: ["review", 3],
                  receipt: ["receipt", 4], budget: ["budget", 5]}
        current = {**before, report: ["refreshed", 8]}
        del current[review]
        self.assertEqual(check_protected_inputs(before, current), {REPORT_FILE, REVIEW_FILE})
        with self.assertRaisesRegex(ValueError, "rag_diagnostic_results.jsonl"):
            check_protected_inputs(before, {**current, receipt: ["changed", 4]})
        with self.assertRaisesRegex(ValueError, "request_budget.json"):
            check_protected_inputs(before, {**current, budget: ["changed", 5]})

    def test_regenerating_report_preserves_appended_source_analysis(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            ledger = SimpleNamespace(remaining=5, events=[])
            path = root / REPORT_FILE
            refresh_report(root, [], ledger)
            original = path.read_text(encoding="utf-8")
            path.write_text(original + "\n## Manual source review\nKeep these notes.\n", encoding="utf-8")
            ledger.remaining = 4
            refresh_report(root, [], ledger)
            updated = path.read_text(encoding="utf-8")
            self.assertIn("4", updated)
            self.assertTrue(updated.endswith("\n## Manual source review\nKeep these notes.\n"))

    def test_refresh_preserves_source_review_and_independent_review(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / REVIEW_FILE
            review = {"scientific_correctness": None, "notes": "reviewer's note"}
            source = {"diagnosis": "source-observed", "independent_human_review": "pending"}
            write_jsonl(path, [{"case_id": "test", "route": "oracle", "review": review,
                                "source_review": source}])
            case = {"question": "question", "reference_answer": "reference", "necessary_conditions": [],
                    "gold_evidence": []}
            refresh_review(root, [{"case_id": "test", "route": "oracle", "final_status": "refused"}],
                           {"test": case})
            row = read_jsonl(path)[0]
            self.assertEqual(row["final_status"], "refused")
            self.assertEqual(row["review"], review)
            self.assertEqual(row["source_review"], source)
