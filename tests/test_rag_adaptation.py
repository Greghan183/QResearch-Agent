"""Regression tests for the RAG adaptation without live model calls."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from qa_generation.admission import quote_support_risks, reference_reasons, span_ref
from qa_generation.evidence_context import EvidenceIndex
from scientific_rag.adaptation import RequestBudget
from scientific_rag.answer import answer
from scientific_rag.claims import claim_units, normalize_markdown
from scientific_rag.evidence_repair import repair_span
from scientific_rag.verification import bindings_for, quote_checks, scientific_numbers
import test_scientific_rag as fixtures
from test_scientific_rag import FixtureCounter, MockModel, VERSION, snapshot


def vote(unit, slots=(1,), support="s"):
    return {"unit": unit, "slots": list(slots), "support": support,
            "reason_code": "DIRECT" if support == "s" else "MISSING"}


class DocumentRepairTests(unittest.TestCase):
    def index(self, texts, title):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return EvidenceIndex(snapshot(Path(temp.name), texts, title))

    def truncated(self, index):
        old = index.pages[VERSION][1]
        return span_ref(index.make_ref(old, 0, old["text"].index("-") + 1))

    def test_same_page_original_offsets_and_dehyphenation(self):
        index = self.index(
            ["We run repeated rounds of error cor-\n\nrection to assess the syndrome.\n",
             "The correction is repeated on the next experiment."],
            "An error correction study",
        )
        old = self.truncated(index)
        restored = repair_span(index, old)
        self.assertEqual(restored["kind"], "layout_hyphenation")
        self.assertIn("error correction", restored["display"])
        self.assertEqual(len(restored["refs"]), 1)
        self.assertEqual(len(restored["components"]), 2)
        self.assertEqual(len(restored["origins"]), len(restored["display"]))
        self.assertEqual(restored["refs"][0]["char_start"], old["char_start"])
        self.assertFalse(reference_reasons(index, restored["refs"][0]))
        unit = {"answer_span": "进行重复纠错轮次"}
        self.assertIn("TRUNCATED_QUOTE", quote_support_risks(unit, [old]))
        self.assertNotIn("TRUNCATED_QUOTE", quote_checks(
            unit, {"slots": [1], "quotes": restored["refs"]}, [restored["refs"]], {1: restored}
        ))

    def test_cross_page_and_literal_hyphen_preserve_component_origins(self):
        index = self.index(
            ["The procedure measures a noise-\n", "biased state using repeated rounds."],
            "A noise-biased state study",
        )
        restored = repair_span(index, self.truncated(index))
        self.assertEqual(restored["kind"], "cross_page_continuation")
        self.assertIn("noise-biased", restored["display"])
        self.assertEqual([r["page_number"] for r in restored["refs"]], [1, 2])
        self.assertEqual({span for span, _ in restored["origins"]},
                         {r["evidence_id"] for r in restored["components"]})

    def test_ambiguous_next_page_is_not_repaired(self):
        index = self.index(
            ["We run repeated rounds of error cor-\n", "New paragraph with no exact continuation."],
            "An error correction study",
        )
        old = self.truncated(index)
        self.assertIsNone(repair_span(index, old))
        self.assertIn("TRUNCATED_QUOTE", quote_support_risks({"answer_span": "重复纠错"}, [old]))


class RagAdaptationTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.ScientificRAGTests("test_answer_with_bound_citations_or_fail_closed")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.index, self.hits = fixture.index, fixture.hits

    def test_markdown_removes_layout_and_preserves_scientific_numbers_and_offsets(self):
        raw = (
            "# 适用条件\n"
            "根据提供的检索证据，只有误差率小于 **0.1%** 时才测量。\n"
            "1. **测量机制**：码距7的电路用49个量子比特测量5轮。\n"
            "- 系数 2×10−3 是适用范围。\n"
            "> **实验条件**：温度为 10 mK。\n"
            "> 5% 或 - 2 是科学表达式。\n"
        )
        norm = normalize_markdown(raw)
        units = claim_units(raw, norm)
        self.assertEqual(len(units), 5)
        self.assertNotIn("1.", norm.text)
        self.assertIn("> 5%", norm.text)
        self.assertEqual(scientific_numbers(units[1]["answer_span"]), ["49", "5", "7"])
        self.assertIn("0.1", scientific_numbers(units[0]["answer_span"]))
        self.assertIn("2×10−3", norm.text)
        self.assertTrue(all(norm.text[n] == raw[offset] for n, offset in enumerate(norm.offsets)))
        self.assertIn("NUMERIC_EVIDENCE_MISMATCH", quote_checks(
            units[1], {"quotes": [{"text": "A code of distance 7 uses 48 qubits over 5 cycles."}]}, [], {}
        ))

    def test_supplement_only_requests_missing_original_unit(self):
        archive = {"status": "answer", "answer": "重复测量可识别故障。多轮测量用来定位错误。"}
        replies = [{"claims": [vote(1)], "conditions": "complete"},
                   {"claims": [vote(2, support="n")], "conditions": "complete"}]
        wire = []

        class RecordingModel(MockModel):
            def structured(self, prompt, schema, **kwargs):
                wire.append((json.loads(prompt[1]["content"]), schema))
                return super().structured(prompt, schema, **kwargs)

        outcome = answer(self.index, "如何识别故障？", self.hits, FixtureCounter(),
                         RecordingModel(replies), draft=archive)
        self.assertEqual([c["role"] for c in outcome["calls"]], ["verify", "verify_supplement"])
        self.assertEqual(outcome["verification"]["missing_before_supplement"], [2])
        self.assertFalse(outcome["verification"]["missing_after_supplement"])
        self.assertEqual(list(wire[1][0]["answer_units"]), ["2"])
        self.assertIn("重复测量可识别故障", wire[1][0]["answer"])
        self.assertEqual(wire[1][1]["properties"]["claims"]["items"]["properties"]["unit"]["enum"], [2])
        self.assertEqual(outcome["status"], "refused")

    def test_missing_after_one_supplement_cannot_publish(self):
        draft = {"status": "answer", "answer": "重复测量可识别故障。多轮测量用于定位错误。结果需要校准。"}
        model = MockModel([{"claims": [vote(1)], "conditions": "complete"},
                           {"claims": [vote(2)], "conditions": "complete"}])
        outcome = answer(self.index, "如何识别故障？", self.hits, FixtureCounter(), model, draft=draft)
        self.assertEqual(len(outcome["calls"]), 2)
        self.assertEqual(outcome["verification"]["missing_after_supplement"], [3])
        self.assertEqual(outcome["status"], "refused")
        self.assertEqual(outcome["citations"], [])

    def test_live_request_budget_hard_limit(self):
        calls = []
        client = SimpleNamespace(model_name="qwen3.5:9b", http=None, structured=lambda *a: calls.append(a))
        budget = RequestBudget(client)
        for _ in range(5):
            budget.structured("probe")
        with self.assertRaisesRegex(ValueError, "no model requests remaining"):
            budget.structured("probe")
        self.assertEqual(len(calls), 5)

    def test_duplicate_out_of_range_and_wrong_slot_fail(self):
        units = [{"unit": 2}]
        slots = [[{"text": "verified"}]]
        batches = [
            ([vote(2), vote(2)], "Duplicate answer unit"),
            ([vote(1)], "outside verifier input"),
            ([vote(2, [2])], "Evidence slot outside verifier input"),
        ]
        for claims, message in batches:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                bindings_for({"claims": claims}, units, slots)

    def test_partial_answer_rechecks_coverage_and_conditions(self):
        def run(second, required):
            draft = {"status": "answer", "answer": "重复测量可识别故障。" + second}
            result = {"claims": [vote(1), vote(2, support="n")], "conditions": "complete",
                      "partial_plan": {"units": [1], "required_conditions": required,
                                       "addresses_question": True}}
            return answer(self.index, "如何识别故障？", self.hits, FixtureCounter(), MockModel([result]), draft=draft)

        partial = run("另外可以远程监控。", [])
        self.assertEqual(partial["status"], "partial", partial)
        self.assertEqual(partial["verification"]["partial_recheck"], "admitted")
        self.assertNotIn("远程监控", partial["answer"])
        self.assertEqual({c["page_number"] for c in partial["citations"]}, {1, 2})
        self.assertEqual(run("仅在测量模型固定时有效。", [])["status"], "refused")
        self.assertEqual(run("可用某种额外准备。", [2])["status"], "refused")
