import json

from scientific_rag.evidence_first import evidence_registry, generation_prompt, public_evidence, semantic_request
from scientific_rag.evidence_packing import PackingBudget
import test_scientific_rag as fixtures


def test_compact_wire_keeps_source_identity_and_counts_shared_title_once():
    entry = {"citation_id": "E01", "chunk_id": "a", "text": "source words", "math_status": "ordinary_text",
             "sources": [{"title": "Independent research paper title", "version_id": "1234.5678v1"}],
             "_compact_prompt": True, "repair": None}
    other = {**entry, "citation_id": "E02", "text": "exact condition"}
    payload = json.loads(generation_prompt("question", [entry, other])[1]["content"])
    assert payload["papers"] == {"P1": entry["sources"][0]["title"]}
    assert payload["evidence"]["E02"] == {"text": other["text"], "math_status": "ordinary_text", "paper": "P1"}
    assert "_compact_prompt" not in public_evidence(entry)
    verify, _ = semantic_request("question", [{"unit": 1, "text": "claim", "evidence": ["E01"]}], [entry])
    assert json.loads(verify[1]["content"])["evidence"]["E01"]["paper"] == entry["sources"][0]["title"]


def test_packing_keeps_source_groups_and_exact_budget_for_both_contexts():
    fixture = fixtures.ScientificRAGTests("test_answer_with_bound_citations_or_fail_closed")
    fixture.setUp()
    try:
        count = fixtures.FixtureCounter()
        hits = [{**row, "original_dense_rank": rank} for rank, row in enumerate(fixture.hits, 1)]
        p0, _ = evidence_registry(fixture.index, "故障", hits, count)
        for context, expected in ((4096, 2544), (8192, 6640)):
            budget = PackingBudget(context)
            assert budget.prompt_limit == expected
            for strategy in ("p1", "p2"):
                ordered, _ = evidence_registry(fixture.index, "故障", hits, count, strategy=strategy, budget=budget)
                assert {item["text"] for item in ordered} == {item["text"] for item in p0}
                assert budget.check("故障", ordered, count)[2]
                assert all(item["sources"] for item in ordered)
                if strategy == "p2":
                    assert [public_evidence(item) for item in ordered] == [public_evidence(item) for item in p0]
    finally:
        fixture.doCleanups()
