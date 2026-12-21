import json

import pytest

from qa_generation.evidence_context import EvidenceIndex
from scientific_rag.answer_generator_v060 import PromptBudget
from scientific_rag.answer_repair import execute
from scientific_rag.chunks import export_chunks, load_chunks
from scientific_rag.comparison_planner import retrieve
from scientific_rag.evidence_extractor import pack
from scientific_rag.question_planner import OUTPUT_TOKENS, plan_question
from test_scientific_rag import FixtureCounter, VERSION, snapshot


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setenv("QRESEARCH_V510", "protocol")
    monkeypatch.setenv("QRESEARCH_VERIFICATION_PROTOCOL", "legacy")
    index = EvidenceIndex(snapshot(tmp_path / "frozen", [
        "Acknowledgments",
        "The decoder accepts repeated parity measurements. The decoder assumes independent readout noise.",
    ]))
    count = FixtureCounter()
    path = tmp_path / "chunks"
    export_chunks(index, path, count, target=40, overlap=4, maximum=100)
    _, rows = load_chunks(path, index)
    return index, count, [dict(row, rank=i) for i, row in enumerate(rows.values(), 1)]


class Client:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def structured(self, messages, schema, **options):
        self.calls.append((messages, schema, options))
        payload = next(self.responses)
        if callable(payload):
            payload = payload(messages)
        return {"text": json.dumps(payload, ensure_ascii=False), "done": True,
                "done_reason": "length" if payload == "truncated" else "stop",
                "input_tokens": 100, "output_tokens": 20}


def candidate():
    return {"claims": [{"text": "译码器接受重复奇偶测量。", "evidence_ids": ["E01"]}], "limitations": []}


def verdict(_messages):
    return {"claims": [{"unit": 1, "support": "direct", "relation": "entailed", "condition": "complete"}],
            "coverage": "complete"}


def test_types_and_scope():
    inputs = [("何谓表面码？", ()), ("论文报告了什么？", (VERSION,)), ("算法怎样工作？", ()),
              ("证明需要什么前提？", ()), ("两篇方法有什么区别？", (VERSION, "2408.13687v1"))]
    assert [plan_question(q, versions=s).output_tokens for q, s in inputs] == list(OUTPUT_TOKENS.values())
    with pytest.raises(ValueError):
        plan_question(f"arXiv:{VERSION} 使用了什么算法？", versions=("2408.13687v1",))


def test_per_paper_filters_and_mismatch():
    plan = plan_question("比较两篇的噪声模型", versions=(VERSION, "2408.13687v1"))
    calls = []

    def lookup(query, version):
        calls.append(version)
        return [{"version_id": version}]

    assert len(retrieve(lookup, plan)) == 2
    assert calls == list(plan.versions)
    with pytest.raises(ValueError):
        retrieve(lambda *args: [{"version_id": VERSION}], plan)


@pytest.mark.parametrize("mode", ["p0", "extracted"])
def test_source_and_prompt_budget(corpus, mode):
    index, count, hits = corpus
    plan = plan_question("译码器依赖什么条件？", versions=(VERSION,))
    budget = PromptBudget(plan, 8192, "v060")
    entries, extracted, _ = pack(index, plan, [hits], count, budget, mode=mode)
    assert budget.check(plan.question, entries, count)[2]
    assert entries and all(fact["source_version"] == VERSION for fact in extracted)
    for fact in extracted:
        for quote, span in zip(fact["original_quote"], fact["source_span"], strict=True):
            assert any(quote in row["text"] for row in hits)
            assert span["char_end"] > span["char_start"]


def test_truncation_triggers_only_one_retry_and_v0(corpus):
    index, count, hits = corpus
    plan = plan_question("论文的译码器接受什么？", versions=(VERSION,))
    first, second = Client("truncated"), Client(candidate(), verdict)
    result = execute(index, plan, [hits], count, first, enable_repair=True, second_client=second)
    assert result["first"]["raw"]["calls"][0]["truncated"]
    assert len(first.calls) == 1 and len(second.calls) == 2
    assert result["second"]["raw"]["verification"]["status"] == "admitted", result["second"]["raw"]
    assert result["final"]["status"] == "answer"
    assert result["repair"]["supplemental_searches"] == 0


def test_missing_side_stops_after_one_supplement(corpus):
    index, count, hits = corpus
    plan = plan_question("比较噪声模型", versions=(VERSION, "2408.13687v1"))
    searches = []
    result = execute(index, plan, [hits, []], count, Client(), enable_repair=True, second_client=Client(),
                     supplemental_lookup=lambda query, version: searches.append(version) or [])
    assert searches == ["2408.13687v1"]
    assert result["final"]["reason"] == "missing_paper_coverage"
    assert result["final"]["evidence_gaps"]["missing_papers"] == ["2408.13687v1"]
