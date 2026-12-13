from types import SimpleNamespace

import pytest

from scientific_rag.router import TaskIntent, TaskType, validate_plan
from scientific_rag.session import ResearchSession


@pytest.fixture
def index():
    works = {"2409.19699v2": {"work_id": "a"}, "2410.12551v1": {"work_id": "b"}}
    return SimpleNamespace(versions=works, papers=works)


@pytest.mark.parametrize("question, proposal, expected, versions", [
    ("稳定子码的子空间验证有哪些策略？", "find", "ask_corpus", []),
    ("量子态验证和量子子空间验证有什么区别？", "compare", "ask_corpus", []),
    ("量子子空间验证中的谱隙为什么重要？", "general_knowledge", "ask_corpus", []),
    ("推荐几篇量子子空间验证领域的论文。", "find", "find", []),
    ("详细解释 arXiv:2410.12551 这篇论文。", "analyze", "analyze", ["2410.12551v1"]),
    ("比较 arXiv:2409.19699 和 arXiv:2410.12551 的验证方法。", "compare", "compare",
     ["2409.19699v2", "2410.12551v1"]),
    ("帮我在文献库找标题包含 Diversity Methods 的论文。", "find", "find", []),
    ("找相关论文并总结稳定子测量方法。", "find", "ask_corpus", []),
    ("查一下这个验证策略为什么有效。", "find", "ask_corpus", []),
    ("哪些论文研究了局域量子子空间验证？", "find", "find", []),
    ("探索量子子空间验证还有哪些开放问题。", "explore", "explore", []),
])
def test_delivery_type_and_exact_scope(index, question, proposal, expected, versions):
    intent = TaskIntent(task_type=proposal, paper_ids=[], search_query="quantum subspace verification", page=None)
    plan = validate_plan(question, intent, index, session=ResearchSession())
    assert plan.ready and plan.task_type == expected and plan.paper_ids == versions
    if expected in {TaskType.ASK_CORPUS, TaskType.EXPLORE}:
        assert plan.tool == "retrieve_evidence" and plan.search_query == ""


def test_versionless_scope_never_guesses_between_admitted_versions(index):
    index.papers["2410.12551v2"] = {"work_id": "b"}
    intent = TaskIntent(task_type="analyze", paper_ids=[], search_query="", page=None)
    plan = validate_plan("详细解释 arXiv:2410.12551 这篇论文。", intent, index, session=ResearchSession())
    assert not plan.ready and "2410.12551v1、2410.12551v2" in " ".join(plan.errors)


def test_versionless_scope_does_not_inherit_unrelated_paper(index):
    intent = TaskIntent(task_type="find", paper_ids=[], search_query="", page=None)
    plan = validate_plan("arXiv:2999.12345 这篇论文有何结论？", intent, index,
                         session=ResearchSession(paper="2410.12551v1"))
    assert not plan.ready and not plan.paper_ids


def test_chat_shows_only_published_references_and_preserves_math():
    from streamlit.testing.v1 import AppTest

    result = {"task": "ask", "inputs": {"live": True, "paper": None}, "elapsed_seconds": 0, "model_requests": 2,
              "artifact": "run/tool_call.json", "answer": {"status": "answer", "answer": r"谱隙 $\nu = 1-\beta$。",
              "citations": [{"citation_id": "E01", "sources": [{"version_id": "2410.12551v1", "page_number": 4,
              "title": "Test title", "url": "https://arxiv.org/pdf/2410.12551v1#page=4"}]}]}}
    page = AppTest.from_string("from web_demo.app import render_result\n" + f"render_result({result!r}, chat=True)").run()
    assert not page.exception
    assert [item.value for item in page.markdown] == [r"谱隙 $\nu = 1-\beta$。", "**参考文献**"]
    assert any("https://arxiv.org/pdf/2410.12551v1#page=4" in item.proto.body for item in page.get("html"))
