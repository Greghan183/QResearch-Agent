"""Experimental bounded exchanges over evidence units already admitted by P2."""

from dataclasses import dataclass
from itertools import combinations
import re

from .evidence_packing import SIGNAL, marginal


CONDITION = re.compile(r"\b(?:where|when|unless|only|requires?|assuming|otherwise|for all|"
                       r"necessary|sufficient|defined as|denotes|inequality|equation|lemma|"
                       r"corollary|proposition)\b|[≤≥≠≈∑∏∫√±λψΩ]|前提|条件|当且仅当|其中", re.I)


@dataclass(frozen=True)
class SwapLimits:
    candidates: int = 10
    singles: int = 10
    double_pool: int = 5
    accepted: int = 2


def protection(unit):
    dense = unit.hit.get("original_dense_rank")
    if unit.hit.get("context_anchor") or (dense is not None and dense <= 5):
        return "dense_anchor"
    if (len(unit.group) != 1 or len(unit.components) != 1 or unit.entry["repair"]
            or unit.entry["math_status"] != "ordinary_text"):
        return "bound_or_mathematical_unit"
    if SIGNAL.search(unit.entry["text"]) or CONDITION.search(unit.entry["text"]):
        return "explicit_condition_or_experimental_context"
    return None


def make_registry(units, compact):
    return [{**unit.entry, "citation_id": f"E{index:02d}", **({"_compact_prompt": True} if compact else {})}
            for index, unit in enumerate(units, 1)]


def terms_in(units):
    return set().union(*(unit.terms for unit in units))


def identity(unit):
    return {"chunk_id": unit.hit["chunk_id"], "span_ids": unit.identity}


def exchange(registry, selected, excluded, query_terms, compact, check, *, limits=SwapLimits()):
    """Use the same context check as P2 for each positive-value exchange."""
    score = lambda unit, terms: marginal(unit, terms, query_terms)
    current_terms = terms_in(selected)
    candidates = sorted(excluded, key=lambda unit: -score(unit, current_terms))[:limits.candidates]
    trace = []
    accepted = 0
    for candidate in candidates:
        if accepted >= limits.accepted:
            break
        if any(unit.identity == candidate.identity for unit in selected):
            trace.append({"added": identity(candidate), "decision": "duplicate"})
            continue
        low_value = sorted((unit for unit in selected if not protection(unit)),
                           key=lambda unit: score(unit, terms_in(other for other in selected if other is not unit)))
        attempts = [(unit,) for unit in low_value[:limits.singles]]
        attempts.extend(combinations(low_value[:limits.double_pool], 2))
        for removed in attempts:
            removed_ids = {unit.identity for unit in removed}
            common = [unit for unit in selected if unit.identity not in removed_ids]
            common_terms = terms_in(common)
            # Compare both sides against the same retained evidence. Credit shared
            # terms among removed units only when first encountered.
            gain = score(candidate, common_terms)
            loss = 0.0
            for unit in removed:
                loss += score(unit, common_terms)
                common_terms.update(unit.terms)
            event = {"added": identity(candidate), "removed": [identity(unit) for unit in removed],
                     "utility_delta": gain - loss}
            if gain - loss <= 1e-12:
                trace.append({**event, "decision": "no_value_gain"})
                continue
            proposed = [*common, candidate]
            entries = make_registry(proposed, compact)
            prompt, schema, fits = check(entries)
            trace.append({**event, "decision": "accepted" if fits else "context_budget",
                          "prompt_tokens": prompt, "schema_tokens": schema})
            if fits:
                selected, registry = proposed, entries
                accepted += 1
                break
    return registry, trace
