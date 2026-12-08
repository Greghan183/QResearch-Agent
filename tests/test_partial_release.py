from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from scientific_rag.evidence_first import run_evidence_first
from scientific_rag.partial_release import complete_partial_release, prepare_partial_release
from scientific_rag.research_agent import release_result
from test_research_agent import A, B, literature
from test_scientific_rag import MockModel


def vote(unit, *, support="direct", relation="entailed", condition="complete"):
    return {"unit": unit, "relation": relation, "support": support, "condition": condition}


@pytest.fixture
def blocked_answer(literature):
    tools, _ = literature
    tools = SimpleNamespace(index=tools.index, count=tools.count, dense=tools.dense)
    question = "如何识别表面码中的故障？"
    hits = tools.dense.retrieve(question, filters=None)
    candidate = {"claims": [
        {"text": "解码器用重复综合征测量识别故障。", "evidence": ["E01"]},
        {"text": "该方法在任意噪声下均最优。", "evidence": ["E01", "E02"]},
        {"text": "该研究的解码对象是表面码。", "evidence": ["E01"]},
    ]}
    verifier = {"coverage": "complete", "claims": [vote(1), vote(2), vote(3)]}
    raw = run_evidence_first(tools.index, question, hits, tools.count, MockModel([candidate, verifier]), layer="C")
    assert raw["status"] == "answer"
    assembled = {"question": question, "packed_hits": hits, "registry": raw["evidence_registry"]}
    research = {"raw_gate": raw, "published": release_result(raw, [A, B], require_all_papers=False),
                "independent_scientific_review": "pending"}
    return assembled, tools, research


def prepare(assembled, tools, research):
    return prepare_partial_release(assembled, research, [A, B], snapshot=tools.index.snapshot, run_id="ask-fixture")


def mock_receipt(request, claims, coverage="complete"):
    return {"request_id": request["id"], "response": {"done": True, "done_reason": "stop", "input_tokens": 512,
                                                       "output_tokens": 40, "text": json.dumps({
                                                           "coverage": coverage, "claims": claims})}}


def test_prepare_keeps_raw_receipt_and_never_reuses_its_votes(blocked_answer):
    assembled, tools, research = blocked_answer
    original = deepcopy(research)
    prepared = prepare(assembled, tools, research)
    assert prepared["published"]["status"] == "pending_subset_verification"
    assert prepared["published"]["answer"] == "" and prepared["published"]["citations"] == []
    assert prepared["published"]["claim_issues"] == [
        {"unit": 2, "reason": "MIXED_OR_WRONG_PAPER_SCOPE", "evidence": ["E01", "E02"]}]
    plan = prepared["subset_recheck"]
    assert plan["units"] == [1, 3] and plan["excluded_units"] == [2] and plan["required_model_requests"] == 1
    body = json.loads(plan["request"]["messages"][1]["content"])
    assert [claim["unit"] for claim in body["claims"]] == [1, 3]
    assert set(body["evidence"]) == {"E01"}
    assert prepared["raw_gate"] == original["raw_gate"] and research == original
    assert research["published"]["status"] == "needs_review"


def test_mock_subset_approval_releases_only_bound_claims_and_citations(blocked_answer):
    assembled, tools, research = blocked_answer
    plan = prepare(assembled, tools, research)["subset_recheck"]
    receipt = mock_receipt(plan["request"], [vote(1), vote(3)])
    final = complete_partial_release(assembled, tools, research, [A, B], receipt, run_id="ask-fixture",
                                     require_all_papers=False)
    answer = final["published"]
    assert (answer["status"], answer["verification_status"]) == ("partial", "model_verified")
    assert final["subset_recheck"]["status"] == "passed"
    assert [claim["unit"] for claim in final["subset_recheck"]["verification"]["claims"]] == [1, 3]
    assert [entry["citation_id"] for entry in answer["citations"]] == ["E01"]
    assert "[E02]" not in answer["answer"] and "任意噪声" not in answer["answer"]
    assert final["raw_gate"] == research["raw_gate"]


@pytest.mark.parametrize("votes, coverage, reason, issue", [
    ([vote(1), vote(3, relation="missing")], "complete", "citation_verification_failed", "RELATION_MISSING"),
    ([vote(1), vote(3, condition="missing")], "complete", "citation_verification_failed", "CONDITIONS_UNCONFIRMED"),
    ([vote(1), vote(3)], "none", "insufficient_answer_coverage", None),
    ([vote(1), vote(2), vote(3)], "complete", "subset_response_invalid", None),
    ([vote(1), vote(1)], "complete", "subset_response_invalid", None),
])
def test_mock_subset_rejection_fails_closed(blocked_answer, votes, coverage, reason, issue):
    assembled, tools, research = blocked_answer
    plan = prepare(assembled, tools, research)["subset_recheck"]
    receipt = mock_receipt(plan["request"], votes, coverage)
    final = complete_partial_release(assembled, tools, research, [A, B], receipt, run_id="ask-fixture",
                                     require_all_papers=False)
    answer = final["published"]
    assert (answer["status"], answer["reason"], answer["citations"], answer["answer"]) == ("refused", reason, [], "")
    assert final["subset_recheck"]["status"] == "failed"
    if issue:
        assert {"unit": 3, "reason": issue, "evidence": ["E01"]} in answer["claim_issues"]


def test_subset_receipt_is_bound_to_the_original_evidence(blocked_answer):
    assembled, tools, research = blocked_answer
    plan = prepare(assembled, tools, research)["subset_recheck"]
    receipt = mock_receipt(plan["request"], [vote(1), vote(3)])
    for altered, given, run_id, reason in (
            (assembled, {**receipt, "request_id": "original-full-answer"}, "ask-fixture", "subset_receipt_mismatch"),
            (assembled, receipt, "different-run", "subset_receipt_mismatch"),
            ({**assembled, "packed_hits": assembled["packed_hits"][:1]}, receipt, "ask-fixture", "subset_evidence_changed")):
        final = complete_partial_release(altered, tools, research, [A, B], given, run_id=run_id,
                                         require_all_papers=False)
        assert final["published"]["reason"] == reason and final["published"]["citations"] == []


def test_removing_a_condition_does_not_prepare_a_subset(blocked_answer):
    assembled, tools, research = deepcopy(blocked_answer)
    research["raw_gate"]["candidate"]["claims"][1]["text"] = "只有在固定噪声条件下，这个结论才成立。"
    assert "subset_recheck" not in prepare(assembled, tools, research)
