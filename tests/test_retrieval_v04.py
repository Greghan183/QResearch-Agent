from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_client import ModelError
from scientific_rag.hybrid import BM25, RetrievalConfig, RetrievalPipeline, reciprocal_rank
from scientific_rag.query_rewrite import QueryRewriter
from scientific_rag.rerank import prepare
from scientific_rag.research_agent import RecordedModel
from scientific_rag.retrieval_feedback import followup, run_feedback


def row(chunk, text, version="v1", **extra):
    return {"chunk_id": chunk, "text": text, "version_id": version, "section": "I", "page_numbers": [1],
            "refs": [{"evidence_id": chunk}], "unit_sizes": [1], **extra}


def test_bm25_and_rrf_preserve_scope_and_exclude_abstracts():
    rows = [row("a", "stabilizer code"), row("b", "quantum subspace"), row("c", "stabilizer", "v2"),
            row("d", "stabilizer")]
    index = SimpleNamespace(papers={"v1": {}, "v2": {}}, evidence={
        r["chunk_id"]: {"evidence_scope": "abstract" if r["chunk_id"] == "d" else "pdf_text"} for r in rows})
    sparse = BM25({r["chunk_id"]: r for r in rows}, index)
    assert [x["chunk_id"] for x in sparse.search("stabilizer", 20, {"version_id": "v1", "page_numbers": 1})] == ["a"]
    assert not sparse.search("stabilizer", 20, {"section": "II"})
    assert [x["chunk_id"] for x in reciprocal_rank(([rows[1], rows[0], rows[0]], [rows[0]]), 60, 2)] == ["a", "b"]
    calls = []

    def dense(query, **options):
        calls.append((query, options))
        return [rows[1], rows[0]]

    pipeline = RetrievalPipeline(RetrievalConfig(), SimpleNamespace(retrieve=dense), {}, index, sparse=sparse)
    output = pipeline.retrieve("stabilizer", filters={"version_id": "v1"})
    assert [entry["chunk_id"] for entry in output] == ["a", "b"]
    assert calls[0][1]["filters"] == {"version_id": "v1"} and calls[0][1]["top_k"] == 20


def test_rewriting_preserves_question_and_cache():
    question = "量子子空间验证的谱隙是什么，适用于 CSS 吗？"
    rewriter = QueryRewriter()
    queries = rewriter.queries(question)
    assert queries[0] == question and 1 < len(queries) <= 3
    assert all(query.startswith(question) for query in queries)
    assert any("spectral gap" in query and "Calderbank" in query for query in queries[1:])
    assert rewriter.queries(question) is queries
    assert QueryRewriter(Path("missing-test-resource.json")).queries(question) == (question,)


def test_mock_reranker_condition_group_and_duplicate_removal():
    base = row("a", "stabilizer")
    paired = {**base, "refs": [
        {"evidence_id": "a", "text": "Assume the state is pure.", "page_number": 2, "artifact_sha256": "p",
         "char_start": 0, "char_end": 25},
        {"evidence_id": "b", "text": "The following test applies.", "page_number": 2, "artifact_sha256": "p",
         "char_start": 26, "char_end": 53}], "unit_sizes": [1, 1]}
    duplicate = {**paired, "chunk_id": "d"}
    other = row("c", "code", "v2")
    ranked = prepare("q", [duplicate, other, paired], lambda q, rows: [0, 1, 2], diversify=True)
    assert [r["chunk_id"] for r in ranked] == ["a", "c"]
    assert ranked[0]["refs"] == paired["refs"] and ranked[0]["unit_sizes"] == [2]


def test_feedback_one_pass_preserves_verified_partial_and_checks_new_source():
    old = {"question": "original", "hits": [{"version_id": "v1"}], "registry": [{"sources": [
        {"pdf_sha256": "h", "page_number": 1, "char_start": 0, "char_end": 10}]}]}
    first = {"published": {"status": "partial", "reason": None}, "raw_gate": {"verification": {
        "condition_checks": [{"state": "missing"}]}}}
    assert followup(first, "original")[0] == "missing_conditions"
    candidate = dict(old)
    calls = []

    def retrieve(q, v, **opts):
        calls.append((q, v, opts))
        return candidate

    tools = SimpleNamespace(retrieve_evidence=retrieve)
    no_more = lambda *args, **kwargs: pytest.fail("Generation must be skipped")
    assert run_feedback(tools, old, first, None, no_more, version="v1")[2]["status"] == "no_new_evidence"
    candidate["registry"] = [{"sources": [{"pdf_sha256": "h", "page_number": 2, "char_start": 0, "char_end": 10}]}]
    result = run_feedback(tools, old, first, SimpleNamespace(next_round=lambda: None),
                          lambda *args, **kwargs: {"published": {"status": "refused"}}, version="v1")
    assert result[0] is old and result[1] is first and result[2]["status"] == "first_retained"
    assert all(q == "original" and v == "v1" and opts["broaden"] for q, v, opts in calls)


def test_recorded_model_keeps_one_pair_per_feedback_round(tmp_path):
    ledger = {"maximum": 4, "requests": []}
    client = SimpleNamespace(model_name="stub", http=None, structured=lambda *a, **k: {})
    model = RecordedModel(client, "ask", ledger, tmp_path / "ledger.json")
    for runner in (model, model.next_round()):
        runner.structured([], {})
        runner.structured([], {})
        with pytest.raises(ModelError, match="budget"):
            runner.structured([], {})
    assert [entry["round"] for entry in ledger["requests"]] == [1, 1, 2, 2]
