from types import SimpleNamespace
import json

import pytest

from scientific_rag.answer import CONTEXT, INPUT, tokens
from scientific_rag.evidence_first import generation_prompt, generation_schema
from scientific_rag.router import TaskIntent, routing_request, validate_plan
from scientific_rag.session import ResearchSession
from test_research_agent import A, B, C, literature
from web_demo.backend import QueryError, ResearchWorkspace


def intent(task, papers=()):
    return TaskIntent(task_type=task, paper_ids=list(papers), search_query="", page=None)


def result(*, paper=None, pair=(), status="answer", number=1, body="Verified result"):
    return {"task": "compare" if pair else "ask", "tool": "compare_papers" if pair else "retrieve_evidence",
            "inputs": {"paper": paper, "papers": list(pair)}, "artifact": f"run-{number}/tool_call.json",
            "tool_output": {"registry": [{"sources": [{"evidence_id": f"ev-{number}"}]}]},
            "answer": {"status": status, "answer": body, "citations": [] if status == "needs_review" else [{"citation_id": "E01"}]}}


def test_single_reference_and_explicit_switch_use_distinct_receipts(literature):
    tools, calls = literature
    state = ResearchSession()
    sent = []
    workspace = SimpleNamespace(ask=lambda q, p, **kw: sent.append((q, p, kw["paper_source"])) or result(paper=p, number=len(sent)))
    for question in (f"{A} 的实验用什么设备？", "这篇论文用了什么方法？", f"改看 {B}，它的方法是什么？"):
        out = ResearchWorkspace.ask_dialogue(workspace, question, state)
        state.record(question, out)
    assert [row[1:] for row in sent] == [(A, "explicit"), (A, "session"), (B, "explicit")]
    assert state.paper == B and state.comparison_papers == ()
    assert state.topic == sent[-1][0]
    assert [turn.evidence_ids for turn in state.turns] == [("ev-1",), ("ev-2",), ("ev-3",)]
    assert len({turn.receipt for turn in state.turns}) == 3


def test_pair_followup_routes_to_actual_scoped_comparison(literature):
    tools, calls = literature
    state = ResearchSession()
    state.record("比较两篇", result(pair=(A, B)))
    plan = validate_plan("这两种方法的区别是什么？", intent("ask_corpus"), tools.index, session=state)
    assert plan.ready and plan.task_type == "compare" and plan.paper_ids == [A, B] and plan.paper_source == "session"
    workspace = SimpleNamespace(compare=lambda q, p, **kw: tools.compare_papers(q, p))
    assembled = ResearchWorkspace.ask_dialogue(workspace, "这两种方法的区别是什么？", state)
    assert {item["version_id"] for item in assembled["per_paper"]} == {A, B}
    assert len(calls) == 2
    ordinary = validate_plan("稳定子子空间验证一般有哪两种方法？", intent("ask_corpus"), tools.index, session=state)
    assert ordinary.ready and ordinary.task_type == "ask_corpus" and not ordinary.paper_ids


@pytest.mark.parametrize("question", ["这篇论文的方法是什么？", "上述实验如何执行？", "它的方法是什么？"])
def test_pair_scope_does_not_guess_single_paper(question, literature):
    tools, _ = literature
    state = ResearchSession()
    state.record("比较两篇", result(pair=(A, B)))
    plan = validate_plan(question, intent("ask_paper"), tools.index, session=state)
    assert not plan.ready and "不明确" in plan.errors[0]


def test_clear_and_independent_sessions_never_share_scope(literature):
    tools, _ = literature
    first, fresh = ResearchSession(), ResearchSession()
    first.record("首轮", result(paper=A))
    assert first.token != fresh.token and not fresh.turns
    plan = validate_plan("它的方法是什么？", intent("ask_paper"), tools.index, session=fresh)
    assert not plan.ready and not plan.paper_ids
    with pytest.raises(QueryError, match="不明确"):
        ResearchWorkspace.ask_dialogue(SimpleNamespace(), "这篇论文的结果是什么？", fresh)


def test_router_preview_never_changes_confirmed_scope_and_no_partial_pair_fill(literature):
    tools, _ = literature
    state = ResearchSession()
    state.record("已完成的论文", result(paper=A))
    token = state.token
    switch = validate_plan(f"分析 {B}", intent("analyze", [B]), tools.index, session=state)
    assert switch.ready and switch.paper_ids == [B] and state.token == token and state.paper == A
    missing = validate_plan(f"比较 {B} 和另一篇", intent("compare", [B]), tools.index, session=state)
    assert not missing.ready and missing.paper_ids == [B]


def test_inherited_scope_still_requires_current_index_and_explicit_new_unknown_never_falls_back(literature):
    tools, _ = literature
    state = ResearchSession(paper=C)
    denied = validate_plan("它的方法是什么？", intent("ask_paper"), tools.index, session=state)
    assert not denied.ready and denied.paper_source == "session"
    state.paper = A
    denied = validate_plan("请分析该论文 arXiv:2030.12345v1", intent("analyze"), tools.index, session=state)
    assert not denied.ready and denied.paper_ids == ["2030.12345v1"] and denied.paper_source == "explicit"
    assert not validate_plan("请分析该论文 arXiv:2030.12345", intent("analyze"), tools.index, session=state).ready


def test_only_three_turns_and_no_history_in_new_requests(literature):
    tools, _ = literature
    state = ResearchSession()
    for n in range(4):
        state.record(f"prior topic {n}", result(paper=A, number=n, status="needs_review", body="PRIVATE_UNPUBLISHED"))
    assert [turn.evidence_ids[0] for turn in state.turns] == ["ev-1", "ev-2", "ev-3"]
    question = "上述实验采用什么方法？"
    assembled = tools.retrieve_evidence(question, A)
    prompt = generation_prompt(assembled["question"], assembled["registry"])
    assert "PRIVATE_UNPUBLISHED" not in json.dumps(prompt) and "prior topic" not in json.dumps(prompt)
    assert json.loads(routing_request(question)["messages"][1]["content"]) == {"request": question}
    assert tokens(tools.count, prompt) <= INPUT - 768
    assert assembled["input_tokens"] + tools.count(json.dumps(generation_schema(assembled["registry"]))) <= CONTEXT
