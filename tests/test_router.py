from types import SimpleNamespace
import json

import pytest
from pydantic import ValidationError

from scientific_rag import router


A = "2604.27824v1"
B = "1903.07404v2"
C = "2411.08177v2"


@pytest.fixture
def index():
    return SimpleNamespace(versions={A: {"work_id": "a"}, B: {"work_id": "b"}, C: {"work_id": "c"}},
                           papers={A: {"pdf_pages": 10}, B: {"pdf_pages": 20}})


def intent(task, papers=(), query="", page=None):
    return router.TaskIntent(task_type=task, paper_ids=list(papers), search_query=query, page=page)


@pytest.mark.parametrize("change", [{"task_type": "download"}, {"page": "4"}, {"paper_ids": [A, B, C]}, {"live": True}])
def test_route_schema_disallows_unknown_tools_coercion_and_extra_fields(change):
    with pytest.raises(ValidationError):
        router.TaskIntent.model_validate({"task_type": "find", "paper_ids": [], "search_query": "Pauli", "page": None, **change})


@pytest.mark.parametrize("ask, typed, missing, error", [
    ("比较" + A + "和另一篇", intent("compare", [A]), "paper_ids", ""),
    ("找" + A + "原文", intent("inspect_source", [A], page=4), "page", ""),
    ("找" + A + "PDF 第 4 页", intent("inspect_source", [A], page=5), "", "页码不一致"),
    ("找" + A + "PDF 第 40 页", intent("inspect_source", [A], page=40), "", "页范围"),
    ("分析这篇论文", intent("analyze", [A]), "paper_ids", "未明确提供"),
    ("分析 2000.00000v1", intent("analyze", ["2000.00000v1"]), "", "不存在"),
    ("分析 " + C, intent("analyze", [C]), "", "全文尚未入库"),
    ("提问 " + A, intent("ask_corpus"), "", "指定了论文"),
    ("比较 " + A + " 和 " + B + " 也可参考 " + C, intent("compare", [A, B]), "", "有 3 个"),
])
def test_parameters_must_be_explicit_admitted_and_in_range(index, ask, typed, missing, error):
    plan = router.validate_plan(ask, typed, index)
    assert not plan.ready
    if missing:
        assert missing in plan.missing_parameters
    if error:
        assert error in " ".join(plan.errors)


@pytest.mark.parametrize("task, text, proposed, dispatched, tool", [
    ("find", "找 Diversity Methods", intent("find", query="Diversity Methods"), "search-papers", "search_papers"),
    ("ask_corpus", "全库问 GHZ 方法", intent("ask_corpus"), "retrieve-evidence", "retrieve_evidence"),
    ("ask_paper", "问 " + A, intent("ask_paper", [A]), "ask", "retrieve_evidence"),
    ("analyze", "分析 " + A, intent("analyze", [A]), "analyze", "dimension_evidence"),
    ("compare", "比较 " + A + " 和 " + B, intent("compare", [B, A]), "compare", "compare_papers"),
    ("inspect_source", "查看 https://arxiv.org/pdf/" + A + "#page=4", intent("inspect_source", [A], page=4),
     "inspect-source", "inspect_source"),
    ("search_qa", "查 Gold QA Pauli", intent("search_qa", query="Pauli"), "search-qa", "search_qa"),
])
def test_confirmed_routes_map_to_registered_deterministic_tool(index, monkeypatch, task, text, proposed, dispatched, tool):
    calls = []

    def execute(args, tools):
        calls.append(args)
        return {"ok": True}, []

    monkeypatch.setattr(router, "execute", execute)
    workspace = SimpleNamespace(index=index)
    plan = router.validate_plan(text, proposed, index)
    assert plan.ready and plan.task_type == task and plan.tool == tool
    with pytest.raises(ValueError, match="先确认"):
        router.execute_route(text, proposed, workspace)
    assert not calls
    assert router.execute_route(text, proposed, workspace, confirmed=True)[0]["ok"]
    assert calls[0].task == dispatched
    if task == "compare":
        assert calls[0].paper == [A, B]
    if task == "inspect_source":
        assert calls[0].page == 4


def test_natural_page_and_literal_version_are_safely_recovered(index):
    plan = router.validate_plan("请查看" + A + "的原文第四页。", intent("inspect_source"), index)
    assert plan.ready and plan.page == 4 and plan.paper_ids == [A]
    prefixed = router.validate_plan(f"分析 arXiv:{A}", intent("analyze", [f"arXiv:{A}"]), index)
    assert prefixed.ready and prefixed.paper_ids == [A]


def test_invalid_response_falls_back_without_second_request_or_tool(index, monkeypatch):
    calls = []

    def structured(prompt, schema, **options):
        calls.append(json.loads(prompt[1]["content"]))
        return {"text": '{"task_type":"download"}', "done": True, "done_reason": "stop",
                "input_tokens": 100, "output_tokens": 11}

    monkeypatch.setattr(router, "execute", lambda *_args: pytest.fail("identification must not execute tools"))
    result = router.recognize_route("查文献", index, len, SimpleNamespace(structured=structured))
    assert calls == [{"request": "查文献"}]
    assert result["status"] == "manual_required" and result["model_requests"] == 1 and "plan" not in result
