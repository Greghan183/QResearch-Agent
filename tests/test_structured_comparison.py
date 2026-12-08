"""Offline fixtures only. Every model reply in this module is simulated."""

import json

import pytest

from scientific_rag.partial_release import complete_partial_release, prepare_partial_release
from scientific_rag.research_agent import invoke
from test_research_agent import A, B, literature
from test_scientific_rag import MockModel


@pytest.fixture
def comparison_case(literature):
    tools, _ = literature
    assembled = tools.compare_papers("这两篇论文的方法有什么差异？", [A, B], ["method", "limitations"])
    return assembled, tools


def claim(paper, text, evidence, *, dimension="method", condition=""):
    return {"paper": paper, "text": text, "evidence": [evidence], "dimension": dimension, "condition": condition}


def vote(unit):
    return {"unit": unit, "relation": "entailed", "support": "direct", "condition": "complete"}


def link_vote(*, supported=True):
    return {"id": 1, "supported": supported,
            "basis": {"noise_model": "unknown", "setup": "unknown", "metric": "unknown"}}


def replies(*, wrong_evidence=False):
    left = claim("A", "重复综合征测量可识别故障。", "E02" if wrong_evidence else "E01")
    right = claim("B", "局部结构规则时，译码方法使用平移等变性。", "E02", condition="局部结构规则时")
    return ({"claims": [left, right], "links": [{"a": 1, "b": 2, "kind": "difference"}]},
            {"coverage": "complete", "claims": [vote(1), vote(2)], "links": [link_vote()]})


def test_simulated_comparison_preserves_both_sides_and_explicit_conditions(comparison_case):
    assembled, tools = comparison_case
    result = invoke(assembled, tools, MockModel(replies()), [A, B], structured_compare=True)
    published = result["published"]
    assert published["status"] == "answer"
    papers = published["comparison"]["papers"]
    assert [paper["version_id"] for paper in papers] == [A, B]
    assert [paper["insufficient_dimensions"] for paper in papers] == [["limitations"], ["limitations"]]
    link, = published["comparison"]["links"]
    assert link["a"]["evidence"] == ["E01"] and link["a"]["paper_version"] == A
    assert link["b"]["evidence"] == ["E02"] and link["b"]["paper_version"] == B
    assert link["b"]["condition"] == "局部结构规则时"
    assert published["comparison"]["comparability"]["status"] == "not_established"
    assert [call["role"] for call in result["raw_gate"]["calls"]] == ["generate", "verify"]


def test_simulated_wrong_paper_requires_fresh_subset_verification(comparison_case):
    assembled, tools = comparison_case
    run_id = "simulated-comparison"
    result = invoke(assembled, tools, MockModel(replies(wrong_evidence=True)), [A, B], structured_compare=True)
    assert result["published"]["status"] == "needs_review"
    assert result["published"]["guard_flags"] == [{"unit": 1, "reason": "DECLARED_PAPER_CITATION_CONFLICT"}]
    assert "comparison" not in result["published"]
    pending = prepare_partial_release(assembled, result, [A, B], snapshot=tools.index.snapshot, run_id=run_id)
    assert pending["published"]["status"] == "pending_subset_verification"
    assert pending["published"]["citations"] == [] and pending["subset_recheck"]["units"] == [2]
    request_id = pending["subset_recheck"]["request"]["id"]
    receipt = {"simulated": True, "request_id": request_id,
               "response": {"text": json.dumps({"coverage": "partial", "claims": [vote(2)]}),
                            "done": True, "done_reason": "stop", "input_tokens": 500, "output_tokens": 50}}
    released = complete_partial_release(assembled, tools, result, [A, B], receipt, run_id=run_id)["published"]
    assert released["status"] == "partial" and released["reason"] == "subset_reverified"
    assert released["comparison"]["links"] == []  # A follow-up claim vote cannot approve the old synthesis.
    assert released["comparison"]["papers"][0]["claims"] == []
    assert [row["citation_id"] for row in released["citations"]] == ["E02"]


@pytest.mark.parametrize("coverage, status", [("complete", "refused"), ("partial", "partial")])
def test_simulated_unverified_synthesis_never_appears(comparison_case, coverage, status):
    assembled, tools = comparison_case
    generation, verification = replies()
    verification.update(coverage=coverage, links=[link_vote(supported=False)])
    published = invoke(assembled, tools, MockModel([generation, verification]), [A, B], structured_compare=True)["published"]
    assert published["status"] == status
    assert published.get("comparison", {}).get("links", []) == []


@pytest.mark.parametrize("problem", ["wrong_dimension", "condition_outside_claim"])
def test_simulated_invalid_comparison_cannot_reach_verification(comparison_case, problem):
    assembled, tools = comparison_case
    generation, _ = replies()
    if problem == "wrong_dimension":
        generation["claims"][1]["dimension"] = "limitations"
    else:
        generation["claims"][1]["condition"] = "仅限低噪声"
    result = invoke(assembled, tools, MockModel([generation]), [A, B], structured_compare=True)
    assert result["published"]["status"] == "error"
    assert [call["role"] for call in result["raw_gate"]["calls"]] == ["generate"]


def test_simulated_comparability_needs_all_three_criteria(comparison_case):
    assembled, tools = comparison_case
    assembled = {**assembled, "dimensions": ["results"]}
    generation, verification = replies()
    for row in generation["claims"]:
        row["dimension"] = "results"
    basis = {"noise_model": "matched", "setup": "matched", "metric": "matched"}
    for metric, expected in (("unknown", "not_established"), ("different", "different_basis"), ("matched", "matched_pairs")):
        verification["links"][0]["basis"] = {**basis, "metric": metric}
        result = invoke(assembled, tools, MockModel([generation, verification]), [A, B], structured_compare=True)
        assert result["published"]["comparison"]["comparability"]["status"] == expected
