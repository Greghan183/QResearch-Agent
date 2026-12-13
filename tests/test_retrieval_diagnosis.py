from types import SimpleNamespace

from scientific_rag.evidence_first import evidence_registry
from scientific_rag.hybrid import RetrievalConfig, RetrievalPipeline, reciprocal_rank
import test_scientific_rag as fixtures


def test_weighted_fusion_and_explicit_dense_anchors_are_independent():
    dense = [{"chunk_id": value} for value in "abcd"]
    sparse = [{"chunk_id": value} for value in "xeac"]
    weighted = reciprocal_rank([dense, sparse], 60, 4, weights=[0.7, 0.3])
    assert [row["chunk_id"] for row in weighted] == list("acbd")

    pipeline = RetrievalPipeline(
        RetrievalConfig(candidates=4, dense_anchor_count=2),
        SimpleNamespace(retrieve=lambda *args, **kwargs: dense), {}, None,
        sparse=SimpleNamespace(search=lambda *args: sparse),
    )
    results = pipeline.retrieve("q")
    assert [row["chunk_id"] for row in results] == list("abcx")
    assert [row.get("context_anchor", False) for row in results] == [True, True, False, False]
    assert [row["rank"] for row in results] == [1, 2, 3, 4]


def test_dense_anchor_prefix_keeps_the_existing_registry_and_audit_is_observational():
    fixture = fixtures.ScientificRAGTests("test_answer_with_bound_citations_or_fail_closed")
    fixture.setUp()
    try:
        count = fixtures.FixtureCounter()
        question = "如何识别故障？"
        baseline, _ = evidence_registry(fixture.index, question, fixture.hits, count)
        anchors = [{**hit, "context_anchor": True} for hit in fixture.hits]
        supplement = {**fixture.hits[0], "chunk_id": "same-spans-supplement", "context_priority": True}
        events = []
        result, skipped = evidence_registry(fixture.index, question, [supplement, *anchors], count,
                                            audit=lambda hit, refs, result, **kw: events.append((hit["chunk_id"], result)))
        assert result == baseline
        assert skipped["duplicate"] == len(supplement["unit_sizes"])
        assert events[-1] == ("same-spans-supplement", "duplicate")
    finally:
        fixture.doCleanups()
