import pytest

from scientific_rag.chunks import TokenCounter
from scientific_rag.evidence_packing import PackingBudget, Unit
from scientific_rag.evidence_replacement import SwapLimits, exchange, make_registry, protection
from scientific_rag.research_agent import DEFAULT_TOKENIZER


def unit(label, value, text=None, *, rank=None, refs=1, math="ordinary_text", repair=None):
    hit = {"chunk_id": label, "original_dense_rank": rank}
    source = {"title": "Source", "version_id": "paper-v1", "page_number": 2, "char_start": 5, "char_end": 15}
    entry = {"text": text or label, "sources": [source] * refs, "math_status": math, "repair": repair, "chunk_id": label}
    return Unit(hit, [source] * refs, [source] * refs, entry, (label,), {label}, 3, value)


def roomy_check(entries):
    return 2000, 260, True


def test_swap_is_deterministic_preserves_sources_and_reindexes_ids():
    anchor, weak, stronger = unit("keep", 12, rank=1), unit("weak", 1), unit("strong", 20)
    baseline = make_registry([weak, anchor], True)
    args = baseline, [weak, anchor], [stronger], {"strong"}, True, roomy_check
    after, events = exchange(*args)
    assert (after, events) == exchange(*args)
    assert [entry["chunk_id"] for entry in after] == ["keep", "strong"]
    assert [entry["citation_id"] for entry in after] == ["E01", "E02"]
    assert after[0]["sources"] == baseline[1]["sources"]
    assert after[1]["sources"] == stronger.entry["sources"]
    assert events[-1]["decision"] == "accepted"


@pytest.mark.parametrize("protected", [
    unit("anchor", 1, rank=5),
    unit("formula-and-conditions", 1, refs=2),
    unit("reviewed-formula", 1, math="verified_formula"),
    unit("repaired", 1, repair={"components": ["bound"]}),
    unit("explicit-condition", 1, text="The identity holds only when the state is pure."),
    unit("unmarked-math", 1, text="Multiplication by x ≤ 0 reverses the inequality."),
])
def test_bound_conditions_and_anchors_cannot_be_removed(protected):
    initial = make_registry([protected], False)
    assert protection(protected)
    assert exchange(initial, [protected], [unit("strong", 100)], set(), False, roomy_check) == (initial, [])


def test_duplicate_and_non_improving_swaps_leave_original_intact():
    present, weak = unit("present", 10), unit("weak", 1)
    initial = make_registry([present], False)
    after, events = exchange(initial, [present], [unit("present", 100), weak], set(), False, roomy_check)
    assert after is initial
    assert {event["decision"] for event in events} == {"duplicate", "no_value_gain"}


def test_attempts_and_accepted_swaps_are_bounded():
    selected = [unit(f"weak{i}", 1) for i in range(6)]
    excluded = [unit(f"strong{i}", 100) for i in range(6)]
    initial = make_registry(selected, False)
    limits = SwapLimits(candidates=3, singles=2, double_pool=2, accepted=1)
    _, events = exchange(initial, selected, excluded, set(), False, roomy_check, limits=limits)
    assert sum(event["decision"] == "accepted" for event in events) == 1
    _, rejected = exchange(initial, selected, excluded, set(), False, lambda _: (2700, 200, False), limits=limits)
    assert len(rejected) == 3 * (2 + 1)


@pytest.mark.skipif(not DEFAULT_TOKENIZER.is_file(), reason="Local Qwen tokenizer unavailable")
def test_real_tokenizer_accepts_fitting_exchange_and_blocks_underestimated_text():
    count = TokenCounter(DEFAULT_TOKENIZER)
    budget = PackingBudget()
    anchors = unit("long", 1, " method" * 2190, rank=4)
    weak = unit("weak", 1, " detail" * 65)
    good = unit("good", 10, " useful" * 55)
    oversized = unit("oversized", 20, " impossible" * 900)

    def check(registry):
        return budget.check("Which method applies?", registry, count)

    initial = make_registry([anchors, weak], True)
    assert check(initial)[2] and check(initial)[0] > 2300
    assert not check(make_registry([anchors, weak, good], True))[2]
    after, events = exchange(initial, [anchors, weak], [oversized, good], set(), True, check)
    assert [entry["chunk_id"] for entry in after] == ["long", "good"]
    assert [step["decision"] for step in events] == ["context_budget", "accepted"]
    assert check(after)[2]
