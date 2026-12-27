from copy import deepcopy
import json

import pytest

from qa_generation.admission import span_ref
from qa_generation.evidence_context import EvidenceIndex
from scientific_rag import p_raw
from scientific_rag.answer import citation
from scientific_rag.question_planner import plan_question
from test_scientific_rag import FixtureCounter, VERSION, snapshot


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setenv("QRESEARCH_V510", "protocol")
    sentences = ("The decoder measures repeated parity checks.", "An unrelated section describes scheduling.")
    text = " ".join(sentences)
    index = EvidenceIndex(snapshot(tmp_path, ["Acknowledgments", text]))
    page = index.pages[VERSION][2]
    refs = [span_ref(index.make_ref(page, text.index(sentence), text.index(sentence) + len(sentence)))
            for sentence in sentences]
    registry = [{"citation_id": "E01", "text": text, "refs": refs, "repair": None,
                 "sources": [citation(index, ref) for ref in refs], "math_status": "ordinary_text"}]
    return index, registry, FixtureCounter(), sentences


class FakeClient:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.requests = []

    def structured(self, messages, schema, **options):
        self.requests.append(json.loads(messages[1]["content"]))
        return {"text": json.dumps(next(self.responses), ensure_ascii=False), "done": True, "done_reason": "stop",
                "input_tokens": 120, "output_tokens": 20}


def test_generation_chunk_and_verifier_bound_sentence(corpus):
    index, registry, count, sentences = corpus
    plan = plan_question("译码器测量什么？", versions=(VERSION,))
    # An explicit, matching trailing label is redundant metadata.
    client = FakeClient({"claims": [{"text": "译码器测量重复奇偶校验，证据来自 E101。", "evidence": ["E101"]}]},
                        {"coverage": "complete", "claims": [
                            {"unit": 1, "relation": "entailed", "support": "direct", "condition": "complete"}]})
    raw, published = p_raw.run(index, plan, registry, count, client)
    assert all(sentence in client.requests[0]["evidence"]["E01"]["text"] for sentence in sentences)
    assert client.requests[1]["evidence"]["E101"]["text"] == sentences[0]
    assert len(client.requests[1]["evidence"]) == 1
    assert published["status"] == "answer", raw
    assert published["answer"] == "译码器测量重复奇偶校验。 [E101]"
    assert published["citations"][0]["sources"] == registry[0]["sources"][:1]


def test_rejects_changed_source_before_model_call(corpus):
    index, registry, count, _ = corpus
    altered = deepcopy(registry)
    altered[0]["refs"][0]["text"] = "Changed text."
    plan = plan_question("译码器测量什么？", versions=(VERSION,))
    client = FakeClient()
    _, published = p_raw.run(index, plan, altered, count, client)
    assert published["reason"] == "invalid_source_sentence"
    assert client.requests == []


def test_checks_comparison_paper_coverage_before_generation(corpus):
    index, registry, count, _ = corpus
    other = "2408.13687v1"
    plan = plan_question("比较两篇论文的译码方法。", versions=(VERSION, other))
    client = FakeClient()
    _, published = p_raw.run(index, plan, registry, count, client)
    assert published["reason"] == "comparison_evidence_incomplete"
    assert published["missing_evidence_papers"] == [other]
    assert client.requests == []


def test_does_not_remove_mismatched_inline_citation(corpus, monkeypatch):
    monkeypatch.delenv("QRESEARCH_V510")
    index, registry, count, _ = corpus
    plan = plan_question("译码器测量什么？", versions=(VERSION,))
    client = FakeClient({"claims": [{"text": "译码器测量重复奇偶校验，证据来自 E102。", "evidence": ["E101"]}]})
    _, published = p_raw.run(index, plan, registry, count, client)
    assert published["reason"] == "invalid_candidate_claim"
    assert len(client.requests) == 1


@pytest.mark.parametrize(("question", "expected"), [
    ("分别说明两篇论文的实验设置。", True),
    ("请逐篇介绍两篇论文的方法，不需要横向比较。", True),
    ("Describe the two methods separately, without comparing performance.", True),
    ("分别说明两篇论文的方法，再比较噪声假设。不要比较性能。", False),
    ("分别说明两种方法的噪声假设，并说明二者是否一致。", False),
    ("分别说明两种方法，哪一种更可靠？", False),
    ("比较两篇论文分别如何构造带噪模拟数据。", False),
    ("Describe each method separately, then contrast their assumptions.", False),
    ("两篇论文研究了什么？", False),
])
def test_separate_explanation_requires_explicit_intent_without_comparison(question, expected):
    assert p_raw.asks_for_separate_explanations(question) is expected
