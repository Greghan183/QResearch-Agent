"""Synthetic offline checks for the opt-in QA protocol."""

import json
import unittest
from unittest.mock import patch

import pytest

from scientific_rag.partial_release import complete_partial_release, prepare_partial_release
from scientific_rag.research_agent import empty_contract_result, invoke
from test_partial_release import vote, mock_receipt
from test_research_agent import A, B, literature

from scientific_rag.answer import ResponseError
from scientific_rag.evidence_first import candidate_claims, generation_schema, run_evidence_first
from scientific_rag.question_contract import active_contract, build_contract, claim_issues, coverage_issue, refusal_explanation
from test_scientific_rag import FixtureCounter, MockModel
import test_scientific_rag as fixtures


class QuestionContractTests(unittest.TestCase):
    def test_opt_in_and_literal_conditions(self):
        question = "假设采样独立同分布，比较两个协议的接受规则。"
        with patch.dict("os.environ", {"QRESEARCH_VERIFICATION_PROTOCOL": "legacy"}):
            self.assertIsNone(active_contract(question))
        with patch.dict("os.environ", {"QRESEARCH_VERIFICATION_PROTOCOL": "question_contract_v1"}):
            contract = active_contract(question, "2410.12551v1")
        self.assertEqual(contract.original_question, question)
        self.assertEqual(contract.task_type, "paper_qa")
        self.assertIn("独立同分布", contract.explicit_conditions)
        self.assertIn("比较", contract.requested_relations)
        self.assertNotIn("target_entities", build_contract("它是怎样表示的？").prompt_fields())

    def test_entity_replacement_and_correct_answer_with_logical_context(self):
        contract = build_contract("物理 Pauli Y 与 X 的对易关系是什么？")
        self.assertEqual("QUESTION_ENTITY_SUBSTITUTION",
                         coverage_issue(contract, [{"text": "逻辑算符 YL 与 XL 反对易。"}], "complete"))
        self.assertIsNone(coverage_issue(contract, [{"text": "物理泡利 Y 和 X 反对易，逻辑算符另行讨论。"}], "complete"))
        self.assertIsNone(coverage_issue(build_contract("比较物理 Pauli Y 与逻辑算符 YL。"),
                                        [{"text": "逻辑算符 YL 作用于编码信息。"}], "partial"))

    def test_comparison_remains_semantic_when_objects_have_no_known_aliases(self):
        contract = build_contract("比较最大似然与置信传播译码的停止条件。")
        self.assertEqual("QUESTION_COMPARISON_MISMATCH",
                         coverage_issue(contract, [{"text": "匹配译码与张量网络译码有所不同。"}],
                                        "comparison_mismatch"))
        self.assertIsNone(coverage_issue(contract, [{"text": "置信传播可在校验满足时终止。"}], "partial"))

    def test_math_and_scope_warnings_with_positive_controls(self):
        tests = [
            ("矩阵的谱有什么条件？", "该矩阵必须正定。", "该矩阵半正定。",
             "The matrix is positive semidefinite.", "MATH_POSITIVITY_STRENGTHENED"),
            ("距离 h 保证纠正多少错误？", "码距 h 保证可纠正 (h-1)/2 个错误。",
             "码距 h 保证可纠正 ⌊(h-1)/2⌋ 个错误。", "The distance is 2t+1.", "MATH_INTEGER_ROUNDING_UNCONFIRMED"),
            ("这里的参数范围是什么？", "参数满足 t < 1。", "参数满足 t ≤ 1。",
             "The parameter satisfies t ≤ 1.", "MATH_STRICT_INEQUALITY_UNCONFIRMED"),
            ("失败率有何限制？", "失败率满足 p = 0.2。", "失败率满足 p ≤ 0.2。",
             "The bound is p ≤ 0.2.", "MATH_BOUND_ASSERTED_AS_EQUALITY"),
            ("误差算子的矩阵元是什么？", "关系为 ⟨m|K|m⟩ = c δ_mn。",
             "关系为 ⟨m|K|n⟩ = c δ_mn。", "⟨m|K|n⟩ = c δ_mn.", "MATH_MATRIX_ELEMENT_FREE_INDEX"),
            ("怎样用投影算符表达态完全支持于子空间？", "使用算符空间的超算符投影。",
             "使用希尔伯特空间上对应子空间的投影。", "Projected onto the target Hilbert subspace.",
             "MATH_OPERATOR_SPACE_MISMATCH"),
            ("样本假设是什么？", "要求并假设样本独立同分布。",
             "协议不要求独立同分布。", "The protocol allows non-i.i.d. samples.",
             "SCIENTIFIC_IID_ASSUMPTION_CONFLICT"),
            ("作者何时需要通信？", "整个测量过程无须通信。",
             "测量前不需要通信。", "There is no communication before performing the measurements.",
             "SCIENTIFIC_TEMPORAL_SCOPE_EXPANSION"),
        ]
        for question, wrong, correct, source, code in tests:
            with self.subTest(code=code):
                contract = build_contract(question)
                self.assertIn(code, claim_issues(contract, {"text": wrong}, source))
                self.assertEqual([], claim_issues(contract, {"text": correct}, source))
        self.assertEqual([], claim_issues(build_contract("距离 h 是奇数时能纠正多少错误？"),
                                          {"text": "码距 h 保证可纠正 (h-1)/2 个错误。"}, "h is odd."))

    def test_parameter_definition_requires_the_bound_source(self):
        contract = build_contract("这个码的参数分别代表什么？")
        claim = {"text": "参数 r 表示逻辑量子比特的数量。"}
        self.assertIn("PARAMETER_DEFINITION_NOT_IN_BOUND_EVIDENCE",
                      claim_issues(contract, claim, "H is a matrix of size r by n."))
        self.assertEqual([], claim_issues(contract, claim, "The matrix uses r, the number of logical qubits."))

    def test_refusal_describes_specific_missing_inputs_and_technical_errors(self):
        for query, information in [
            ("只知道码距能计算逻辑错误率吗？", "解码器"),
            ("未给出标题的最新论文用了多少次采样？", "arXiv"),
            ("仅据测量次数能推出置信度吗？", "接受判据"),
            ("不知道噪声时两方案哪个更好？", "评价指标"),
        ]:
            with self.subTest(query=query):
                contract = build_contract(query)
                self.assertIn(information, refusal_explanation(contract, {"reason": "no_admissible_evidence"}))
                self.assertIn("技术异常", refusal_explanation(contract, {"error": {"category": "timeout"}}))
                self.assertIn("上下文预算", refusal_explanation(contract, {"reason": "context_budget_error"}))
                self.assertIn("请求额度", refusal_explanation(contract, {"reason": "request_budget_exhausted"}))
        self.assertIn("正文证据", refusal_explanation(build_contract("何为验证？"), {"reason": "no_admissible_evidence"}))

    def test_derivation_has_a_typed_protocol_and_remains_pending(self):
        contract = build_contract("在给出的前提下推导故障判据。")
        registry = [{"citation_id": "E01"}]
        schema = generation_schema(registry, contract=contract)
        self.assertIn("derivation", schema["properties"]["claims"]["items"]["properties"])
        row = {"claim_type": "derivation", "evidence": ["E01"], "text": "重复测量可识别故障。"}
        with self.assertRaises(ResponseError):
            candidate_claims({"claims": [row]}, registry, contract=contract)
        row["derivation"] = {"premises": ["重复测量"], "steps": ["对照测量结果"], "conclusion": row["text"]}
        claim, = candidate_claims({"claims": [row]}, registry, contract=contract)
        self.assertEqual(["DERIVATION_REVIEW_REQUIRED"], claim_issues(contract, claim, "Repeated measurements detect faults."))


class ContractPipelineTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.ScientificRAGTests("test_answer_with_bound_citations_or_fail_closed")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.index, self.hits = fixture.index, fixture.hits
        self.question = "如何识别故障？"

    def run_mock(self, coverage="complete", support="direct"):
        test = self

        class Inspector(MockModel):
            def structured(self, prompt, schema, **kwargs):
                body = json.loads(prompt[1]["content"])
                test.assertEqual(test.question, body["question"])
                test.assertIn("question_contract", body)
                test.assertEqual(kwargs["context"], 4096)
                return super().structured(prompt, schema, **kwargs)

        receipt = {"coverage": "complete", "question_coverage": coverage, "claims": [
            {"unit": 1, "relation": "entailed", "support": support, "condition": "not_applicable"},
        ]}
        generation = {"claims": [{"text": "重复测量可识别故障。", "evidence": ["E01"]}]}
        return run_evidence_first(self.index, self.question, self.hits, FixtureCounter(),
                                  Inspector([generation, receipt]), layer="C", contract=build_contract(self.question))

    def test_complete_and_partial_keep_original_evidence_checks(self):
        for coverage, expected in [("complete", "answer"), ("partial", "partial")]:
            with self.subTest(coverage=coverage):
                raw = self.run_mock(coverage)
                self.assertEqual((expected, "model_verified", 2),
                                 (raw["status"], raw["verification_status"], len(raw["calls"])))
                self.assertTrue(raw["citations"][0]["sources"][0]["pdf_sha256"])
                self.assertEqual(3, raw["verification"]["protocol_version"])
        raw = self.run_mock(support="missing")
        self.assertEqual(("refused", []), (raw["status"], raw["citations"]))

    def test_coverage_rejects_grounded_background_without_publishing_candidate(self):
        raw = self.run_mock("background_only")
        self.assertEqual(("refused", [], "question_contract_review_required"),
                         (raw["status"], raw["citations"], raw["reason"]))
        self.assertIn("QUESTION_BACKGROUND_ONLY", raw["verification"]["reasons"])
        self.assertEqual("重复测量可识别故障。", raw["candidate"]["claims"][0]["text"])
        self.assertIn("未回答原题", raw["refusal_explanation"])


@pytest.mark.parametrize(("coverage", "expected"), [("complete", "partial"), ("background_only", "refused")])
def test_opt_in_subset_uses_same_question_protocol(literature, monkeypatch, coverage, expected):
    monkeypatch.setenv("QRESEARCH_VERIFICATION_PROTOCOL", "question_contract_v1")
    tools, _ = literature
    question = "如何识别表面码中的故障？"
    assembled = tools.retrieve_evidence(question)
    candidate = {"claims": [
        {"text": "解码器用重复综合征测量识别故障。", "evidence": ["E01"]},
        {"text": "该方法在任意噪声下均最优。", "evidence": ["E01", "E02"]},
        {"text": "该研究的解码对象是表面码。", "evidence": ["E01"]},
    ]}
    verifier = {"coverage": "complete", "question_coverage": "complete", "claims": [vote(1), vote(2), vote(3)]}
    result = invoke(assembled, tools, MockModel([candidate, verifier]), [A, B], require_all_papers=False)
    stripped = {key: value for key, value in assembled.items() if key != "verification_protocol"}
    untrusted = prepare_partial_release(stripped, result, [A, B], snapshot=tools.index.snapshot,
                                        run_id="contract-fixture")
    assert "subset_recheck" not in untrusted
    plan = prepare_partial_release(assembled, result, [A, B], snapshot=tools.index.snapshot, run_id="contract-fixture")
    request = plan["subset_recheck"]["request"]
    assert "question_coverage" in request["schema"]["required"]
    receipt = mock_receipt(request, [vote(1), vote(3)])
    invalid = complete_partial_release(assembled, tools, result, [A, B], receipt, run_id="contract-fixture",
                                       require_all_papers=False)
    assert invalid["published"]["reason"] == "subset_response_invalid"
    receipt["response"]["text"] = json.dumps({
        **json.loads(receipt["response"]["text"]), "question_coverage": coverage,
    })
    final = complete_partial_release(assembled, tools, result, [A, B], receipt, run_id="contract-fixture",
                                     require_all_papers=False)
    assert final["published"]["status"] == expected
    assert [entry["citation_id"] for entry in final["published"]["citations"]] == (["E01"] if expected == "partial" else [])


def test_no_registry_has_explanatory_refusal_without_a_model():
    assembled = {"question": "仅据测量次数能确定置信度吗？", "status": "no_admissible_evidence",
                 "registry": [], "registry_skipped": {}}
    assert empty_contract_result(assembled) is None
    assembled.update(verification_protocol="question_contract_v1", question_contract_task="research_qa")
    result = empty_contract_result(assembled)
    assert "接受判据" in result["published"]["refusal_explanation"]
    assert result["raw_gate"]["calls"] == result["published"]["citations"] == []
