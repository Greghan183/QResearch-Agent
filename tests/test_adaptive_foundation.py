"""V0.5.1 delivery and existing routing regressions without inference."""

from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from ingestion.parser_runner import read_json, write_json
from scientific_rag import router
from scientific_rag.answer import BASELINE_SOURCE_LIMIT, REFUSAL
from scientific_rag.chunks import TokenCounter
from scientific_rag.evidence_first import run_evidence_first
from scientific_rag.research_agent import DEFAULT_TOKENIZER, ROOT, RecordedModel, release_result
from test_scientific_rag import FixtureCounter, MockModel
import test_scientific_rag as fixtures


class ArchivedClient:
    model_name = "qwen3.5:9b"
    http = None

    def __init__(self, request, response):
        self.request, self.response = request, response

    def structured(self, messages, schema, **options):
        assert {"messages":messages,"schema":schema,"options":options,"stage":"generation"} == self.request
        return self.response


def test_frozen_fq05_delivers_scientific_explanation_in_cli_and_web(tmp_path, monkeypatch):
    archive = ROOT/"local-runs/v04-final-live"
    historical = read_json(archive/"cells/FQ05-F0.json")
    request = read_json(archive/"18-FQ05-F0-generation.request.json")
    response = read_json(archive/"18-FQ05-F0-generation.response.json")
    ledger = {"maximum":1,"requests":[]}
    replay = RecordedModel(ArchivedClient(request,response),"FQ05-F0",ledger,tmp_path/"ledger.json")
    result = run_evidence_first(None,historical["question"],[],TokenCounter(DEFAULT_TOKENIZER),replay,layer="A")
    original = json.loads(response["text"])["answer"]
    assert historical["published"]["answer"] == REFUSAL
    assert result["status"] == "refused" and result["reason"] == "model_refused"
    assert result["refusal_kind"] == "insufficient_information_explained"
    assert result["refusal_explanation"] == BASELINE_SOURCE_LIMIT + "\n" + original
    assert "样本数量确定" in original and "估计值数据对" in original
    assert result["review_status"] == "unreviewed" and result["verification_status"] == "unverified"
    assert result["citations"] == [] and [s["stage"] for s in ledger["requests"]] == ["generation"]
    cli = json.loads(json.dumps(release_result(result,[]),ensure_ascii=False))
    assert cli["refusal_explanation"] == result["refusal_explanation"]
    notes = []
    def no_cache(**_):
        return lambda function:function

    fake_streamlit = SimpleNamespace(expander=lambda *_:nullcontext(),html=notes.append,
                                      cache_resource=no_cache,cache_data=no_cache)
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules,"streamlit",fake_streamlit)
        spec = spec_from_file_location("v051_web_replay",ROOT/"web_demo/app.py")
        app = module_from_spec(spec)
        spec.loader.exec_module(app)
        app.render_result({"answer":cli,"inputs":{"question":historical["question"],"live":True},
                           "task":"ask","elapsed_seconds":0,"model_requests":0,"artifact":"replay/tool_call.json"},chat=True)
    assert any(app.markup(cli["refusal_explanation"]) in note for note in notes)
    assert not any("已通过自动核验" in note for note in notes)
    report = os.environ.get("QRESEARCH_V051_REPLAY_ARTIFACT")
    if report:
        write_json(Path(report),{"source_question":historical["question"],"original":historical["published"],
                   "frozen_parsed_draft":json.loads(response["text"]), "replay_result":result,
                   "cli_payload":cli,"web_render_notes":notes,"local_recorded_stages":["generation"],
                   "actual_llm_requests":0,"replayed_calls":1,"transport":"in-memory archived client"})


@pytest.mark.parametrize(("question","body","kind"),[
    ("现有计数能确定比例吗？","无法确定比例。还需要总体数量。","insufficient_information_explained"),
    ("条件足够吗？","","no_effective_answer"),
    ("条件足够吗？","无法给出回答。","no_effective_answer"),
    ("解释该结果。","无法确定，因为缺少原始记录。可以明确断言提升了三倍。","no_effective_answer"),
    ("解释数据。","无法确定。还需要配对数据。[E01]","unbound_reference"),
    ("解释数据。","无法确定。还需要配对数据。[1, 2]","unbound_reference"),
    ("解释数据。","无法确定。还需要配对数据。https://example.invalid","unbound_reference"),
    ("原因是什么？","无法给出精确值。论文指出需要 100 轮。","literature_evidence_required"),
    ("原因是什么？","无法给出精确值，因为该实验测得提升了 30%。","literature_evidence_required"),
    ("arXiv:2501.19228v2 的设置如何？","无法确定。需要提供更多设置。","literature_evidence_required"),
])
def test_refused_draft_preflight(question,body,kind):
    data = run_evidence_first(None,question,[],FixtureCounter(),
                              MockModel([{"status":"refused","answer":body}]),layer="A")
    has_explanation = kind == "insufficient_information_explained"
    assert data["status"] == "refused" and data["reason"] == "model_refused"
    assert data["refusal_kind"] == kind
    assert ("refusal_explanation" in data) is has_explanation
    assert data["answer"] == REFUSAL and data["citations"] == []
    assert data["verification_status"] == "unverified"


@pytest.mark.parametrize(("message","done_reason"),[
    ('{"status":"refused","answer":','stop'),
    ('{"status":"unknown","answer":"无法确定。还需要真实数据。"}','stop'),
    ('{"status":"refused","answer":"无法确定。还需要真实数据。"}','length'),
])
def test_technical_response_never_becomes_explanation(message,done_reason):
    client = SimpleNamespace(structured=lambda *_args,**_kwargs:{"text":message,"done":True,"done_reason":done_reason,
                                                                   "input_tokens":100,"output_tokens":50})
    result = run_evidence_first(None,"能得出结论吗？",[],FixtureCounter(),client,layer="A")
    assert result["status"] == "error" and "refusal_explanation" not in result


def test_citation_failure_never_uses_baseline_explanation():
    fixture = fixtures.ScientificRAGTests("test_answer_with_bound_citations_or_fail_closed")
    fixture.setUp()
    try:
        claim="该论文证明此硬件会出现 49 次故障。"
        generation={"claims":[{"text":claim,"evidence":["E01"]}]}
        verification={"coverage":"complete","claims":[{"unit":1,"support":"missing","relation":"missing","condition":"missing"}]}
        result=run_evidence_first(fixture.index,"本论文支持这个数值吗？",fixture.hits,FixtureCounter(),
                                  MockModel([generation,verification]),layer="C")
        assert result["status"] == "refused" and result["reason"] == "citation_verification_failed"
        assert result["candidate"]["claims"][0]["text"] == claim
        assert claim not in result["answer"] and "refusal_explanation" not in result and result["citations"] == []
    finally:
        fixture.doCleanups()


VERSION="2609.21579"
OTHER="2501.19228v2"


@pytest.mark.parametrize(("question","task","wanted","failure"),[
    (f"分析 arXiv:{VERSION}v1","ask_paper",[VERSION+"v1"],None),
    (f"比较 arXiv:{VERSION}v1 和 {OTHER}","compare",[VERSION+"v1",OTHER],None),
    ("分析 arXiv:0000.00000v1","ask_paper",[],"不存在"),
    (f"分析 arXiv:{VERSION}v7","ask_paper",[],"不存在"),
    (f"分析 arXiv:{VERSION}","ask_paper",[],"精确 arXiv 版本"),
    ("什么是有限测量预算？","ask_corpus",[],None),
])
def test_existing_paper_scope_validation_and_dispatch(question,task,wanted,failure):
    versions={VERSION+"v1":{"work_id":"a"},VERSION+"v2":{"work_id":"a"},OTHER:{"work_id":"b"}}
    index=SimpleNamespace(versions=versions,papers=versions)
    typed=router.TaskIntent(task_type=task,paper_ids=wanted,search_query="",page=None)
    plan=router.validate_plan(question,typed,index)
    if failure:
        assert not plan.ready and failure in " ".join(plan.errors)
        return
    assert plan.ready and plan.paper_ids==wanted
    calls=[]
    tools=SimpleNamespace(index=index,
                          retrieve_evidence=lambda q,v,**kw:calls.append((q,v,kw)) or {},
                          compare_papers=lambda q,v,_dims,**kw:calls.append((q,v,kw)) or {})
    _, forwarded=router.execute_route(question,typed,tools,confirmed=True)
    expected=wanted if task=="compare" else wanted[0] if wanted else None
    assert forwarded==wanted and calls==[(question,expected,{"top_k":5})]
