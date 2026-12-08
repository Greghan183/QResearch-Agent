from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ingestion.parser_runner import read_json
from llm_client import ModelError
from scientific_rag import router
from scientific_rag.general_knowledge import OUTPUT, answer_general
from scientific_rag.research_agent import RecordedModel
from scientific_rag.session import ResearchSession
from test_web_demo import workspace  # Shared Web fixture with an admitted source and tracked Dense calls.
from web_demo import backend


VERSION = "2604.27824v1"


def intent(task=router.TaskType.GENERAL_KNOWLEDGE):
    return router.TaskIntent(task_type=task, paper_ids=[], search_query="", page=None)


def structured(data):
    return {"text": json.dumps(data, ensure_ascii=False), "done": True, "done_reason": "stop",
            "input_tokens": 340, "output_tokens": 47}


def route_model(task=router.TaskType.GENERAL_KNOWLEDGE):
    return SimpleNamespace(structured=lambda *_args, **_kwargs: structured(intent(task).model_dump(mode="json")))


@pytest.mark.parametrize("question", [f"{VERSION} 用的硬件是什么？", "它的方法是什么？", "为什么是99%？"])
def test_paper_followups_cannot_be_downgraded_to_general(workspace, monkeypatch, question):
    demo, captured = workspace
    session = ResearchSession(paper=VERSION, last_task="ask_paper")
    plan = router.validate_plan(question, intent(), demo.tools.index, session=session)
    assert plan.task_type == router.TaskType.ASK_PAPER and plan.ready and plan.paper_ids == [VERSION]
    assert plan.paper_source == ("explicit" if VERSION in question else "session")
    monkeypatch.setattr(demo, "identify_route", lambda *_args, **_kwargs: pytest.fail("explicit general requested routing"))
    with pytest.raises(backend.QueryError, match="文献研究"):
        demo.answer_dialogue(question, session, mode=router.AnswerMode.GENERAL)
    assert not captured


@pytest.mark.parametrize("question", ["这篇论文使用了什么设备？", "论文 2604.27824 使用了什么设备？",
                                       "请用最新研究的数据解释这一结果", "比较两篇论文的结果",
                                       "这两种方法有什么区别？", "What did the study report?"])
def test_source_requests_without_validated_scope_never_get_general_plan(workspace, question):
    demo, _ = workspace
    plan = router.validate_plan(question, intent(), demo.tools.index, session=ResearchSession())
    assert plan.task_type != router.TaskType.GENERAL_KNOWLEDGE


def test_basic_output_never_enters_paper_generation_and_preserves_paper_scope(workspace, monkeypatch):
    demo, captured = workspace
    demo.tools.count = len
    prompts = []
    route_prompts = []

    def identify(question, *, session):
        def recognize(messages, schema, **options):
            route_prompts.append(json.loads(messages[1]["content"]))
            return route_model().structured(messages, schema, **options)

        return {**router.recognize_route(question, demo.tools.index, len, SimpleNamespace(structured=recognize), session=session),
                "artifact": "route-test/routing_result.json"}

    def response(messages, schema, **options):
        prompts.append(json.loads(messages[1]["content"]))
        return structured({"scope": "general", "text": "定义取决于使用的算符。"})

    @contextmanager
    def model(work, task):
        ledger = {"requests": [], "maximum": 1}
        yield ledger, RecordedModel(SimpleNamespace(model_name="mock", http=None, structured=response), task, ledger, work / "ledger.json")

    monkeypatch.setattr(demo, "identify_route", identify)
    monkeypatch.setattr(backend, "recorded_model", model)
    session = ResearchSession(paper=VERSION, last_task="ask_paper")
    session.record("旧论文的问题", {"task": "ask_paper", "tool": "retrieve_evidence",
                              "answer": {"status": "refused", "answer": "PRIVATE_LITERATURE_CANDIDATE"}})
    first = demo.answer_dialogue("如何定义一个算符？", session)
    session.record("如何定义一个算符？", first)
    followup = demo.answer_dialogue("它的定义有什么条件？", session, mode=router.AnswerMode.GENERAL)
    session.record("它的定义有什么条件？", followup)
    assert first["knowledge"]["status"] == followup["knowledge"]["status"] == "answered"
    assert first["model_requests"] == followup["model_requests"] == 1
    assert first["routing_model_requests"] == followup["routing_model_requests"] == 1
    assert not any(key in first for key in ("answer", "tool_output", "research_result", "citations"))
    assert prompts[0]["prior_general_turns"] == []
    assert prompts[1]["prior_general_turns"] == [{"question": "如何定义一个算符？", "answer": "定义取决于使用的算符。"}]
    assert route_prompts[1]["recent_general_questions"] == ["如何定义一个算符？"]
    assert "PRIVATE_LITERATURE_CANDIDATE" not in json.dumps([prompts, route_prompts])
    assert read_json(Path(first["artifact"]))["task"] == "general_knowledge"
    assert session.paper == VERSION and not session.turns[-1].evidence_ids
    paper = demo.answer_dialogue("这篇论文使用了什么硬件？", session, mode=router.AnswerMode.LITERATURE, live=False)
    assert captured == [("这篇论文使用了什么硬件？", VERSION)]
    assert paper["inputs"]["paper_source"] == "session" and paper["model_requests"] == 0


def test_general_scope_and_model_citations_are_withheld_without_fallback():
    for data in (dict(scope="literature", text="具体论文结论"), dict(scope="general", text="已证实 [E02]。"),
                 dict(scope="general", text="可参考 arXiv:2604.27824v1")):
        model = SimpleNamespace(structured=lambda *_args, **_kwargs: structured(data))
        result = answer_general("一个概念", [], len, model)
        assert result == {"status": "scope_required", "history_turns": 0}
    model = SimpleNamespace(structured=lambda *_args, **_kwargs: structured(dict(scope="general", text="列表 arr = [1, 2]")))
    assert answer_general("如何声明列表？", [], len, model)["status"] == "answered"


def test_model_and_history_are_budgeted_and_no_automatic_retry(tmp_path):
    requests = []

    def model(messages, schema, **options):
        requests.append(json.loads(messages[1]["content"]))
        assert options == {"seed": 30, "context": 4096, "output_tokens": OUTPUT}
        raise ModelError("mock transport failure")

    ledger = {"maximum": 1, "requests": []}
    recorded = RecordedModel(SimpleNamespace(model_name="mock", http=None, structured=model),
                             "general_knowledge", ledger, tmp_path / "ledger.json")
    result = answer_general("如何解释？", [{"question": "早前的问题", "answer": "X" * 5000},
                                           {"question": "上一轮", "answer": "一般结论"}], len, recorded)
    assert result["status"] == "error"
    assert len(requests) == len(ledger["requests"]) == result["history_turns"] == 1
    assert requests[0]["prior_general_turns"][0]["question"] == "上一轮"
    with pytest.raises(ModelError, match="budget"):
        recorded.structured([], {})


def test_auto_literature_refusal_never_retries_as_general(workspace, monkeypatch):
    demo, captured = workspace
    question = f"{VERSION} 的实验结果是多少？"
    demo.tools.count = len
    monkeypatch.setattr(demo, "identify_route", lambda q, *, session: {
        **router.recognize_route(q, demo.tools.index, len, route_model(), session=session), "artifact": "route-test/result.json"})

    @contextmanager
    def ledger(work, task):
        assert task == "ask"
        yield {"requests": []}, object()

    monkeypatch.setattr(backend, "recorded_model", ledger)
    monkeypatch.setattr(backend, "invoke", lambda _assembled, _tools, _model, versions, **_kw: {
        "published": {"status": "refused", "citations": [], "reason": "insufficient_evidence_candidate"},
        "raw_gate": {}})
    result = demo.answer_dialogue(question, ResearchSession())
    assert result["answer"]["status"] == "refused" and "knowledge" not in result
    assert captured == [(question, VERSION)]


def test_web_basic_label_rendered_without_literature_badge():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    source = "from web_demo.app import render_routed_output\n"
    result = {"task": "general_knowledge", "knowledge": {"status": "answered", "text": "一般原理。"},
              "model_requests": 1, "artifact": "knowledge-test/tool_call.json"}
    app = AppTest.from_string(source + f"render_routed_output({result!r})").run()
    assert not app.exception and any(node.value == "一般原理。" for node in app.markdown)
    html = " ".join(node.proto.body for node in app.get("html"))
    assert "模型基础知识回答，未经文献核验。" in html
    assert "已通过自动核验" not in html and "最终回答引用" not in html
