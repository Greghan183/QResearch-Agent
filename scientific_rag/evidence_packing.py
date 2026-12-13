"""Evidence-unit ranking and budget accounting without changing source spans."""

from collections import Counter
from dataclasses import dataclass
import json
from math import log1p
import re
from itertools import zip_longest

from .answer import CONTEXT, OUTPUT, RESERVE, tokens
from .query_rewrite import QueryRewriter

WORD = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]", re.I)
SIGNAL = re.compile(r"\b(?:if|assume|assuming|provided|under|experiment|measured|device|theorem)\b|\d\s*%|若|假设|实验", re.I)


@dataclass(frozen=True)
class PackingBudget:
    context: int = CONTEXT

    @property
    def prompt_limit(self):
        return self.context - OUTPUT - RESERVE - 768

    def check(self, question, entries, count, *, contract=None):
        from .evidence_first import generation_prompt, generation_schema

        prompt = tokens(count, generation_prompt(question, entries, contract=contract))
        schema = count(json.dumps(generation_schema(entries, contract=contract), ensure_ascii=False, separators=(",", ":")))
        return prompt, schema, (prompt <= self.prompt_limit and prompt + schema + OUTPUT + RESERVE <= self.context
                                and prompt + schema + OUTPUT + 128 <= self.context)


@dataclass
class Unit:
    hit: dict
    group: list
    components: list
    entry: dict
    identity: tuple
    terms: set
    cost: int
    relevance: float = 0


def marginal(unit, selected_terms, query_terms):
    novelty = len(unit.terms & (query_terms - selected_terms))
    overlap = len(unit.terms & selected_terms) / max(1, len(unit.terms))
    return (unit.relevance + novelty * 1.5) * (1 - 0.65 * overlap) / unit.cost


def pack_units(question, ordered_groups, make_entry, count, budget, strategy, skipped, audit, *, contract=None,
               after_p2=None):
    from .evidence_first import generation_prompt

    base = tokens(count, generation_prompt(question, [], contract=contract))
    units = []
    for hit, group in ordered_groups:
        prepared = make_entry(hit, group)
        if prepared is None:
            continue
        entry, components, key = prepared
        cost = tokens(count, generation_prompt(question, [{**entry, "citation_id": "E01"}], contract=contract)) - base
        units.append(Unit(hit, group, components, entry, key, set(WORD.findall(entry["text"].casefold())), max(1, cost)))
    queries = QueryRewriter().queries(question, 2)
    query_terms = set(WORD.findall("\n".join(queries).casefold()))
    frequencies = Counter(term for unit in units for term in unit.terms & query_terms)
    for unit in units:
        matched = unit.terms & query_terms
        rank = unit.hit.get("rank", 1)
        unit.relevance = (sum(log1p(len(units) / frequencies[term]) for term in sorted(matched))
                          + 2 / log1p(rank) + 0.7 * bool(SIGNAL.search(unit.entry["text"])))

    registry, used, selected_terms = [], set(), set()
    selected, excluded = [], []

    def note(unit, decision, **details):
        if audit is not None:
            audit(unit.hit, unit.group, decision, components=unit.components, relevance=unit.relevance,
                  estimated_tokens=unit.cost, **details)

    def consider(unit, *, compact=False):
        if unit.identity in used:
            skipped["duplicate"] += 1
            note(unit, "duplicate")
            return
        entry = {**unit.entry, "citation_id": f"E{len(registry) + 1:02d}"}
        if compact:
            entry["_compact_prompt"] = True
        prompt, schema, fits = budget.check(question, [*registry, entry], count, contract=contract)
        if not fits:
            skipped["context_budget"] += 1
            if after_p2 is not None:
                excluded.append(unit)
            note(unit, "context_budget", attempted_tokens=prompt, schema_tokens=schema)
            return
        registry.append(entry)
        if after_p2 is not None:
            selected.append(unit)
        used.add(unit.identity)
        selected_terms.update(unit.terms)
        note(unit, "admitted", attempted_tokens=prompt, schema_tokens=schema, citation_id=entry["citation_id"])

    if strategy == "p1":
        for unit in sorted(units, key=lambda unit: -unit.relevance):
            consider(unit)
        return registry

    # Preserve the original Dense evidence pass when those original candidates are present.
    seed, remaining = {}, []
    for unit in units:
        dense_rank = unit.hit.get("original_dense_rank")
        if dense_rank is not None and dense_rank <= 5:
            seed.setdefault(dense_rank, []).append(unit)
        else:
            remaining.append(unit)
    for batch in zip_longest(*(seed[key] for key in sorted(seed))):
        for unit in batch:
            if unit is not None:
                consider(unit)
    # Encode the retained seed once. Its selection used the historical uncompressed budget.
    compact_seed = [{**entry, "_compact_prompt": True} for entry in registry]
    if not registry or budget.check(question, compact_seed, count, contract=contract)[2]:
        registry[:] = compact_seed
    compact = not registry or bool(registry[0].get("_compact_prompt"))
    while remaining:
        winner = max(range(len(remaining)), key=lambda idx: marginal(remaining[idx], selected_terms, query_terms))
        consider(remaining.pop(winner), compact=compact)
    if after_p2 is not None:
        return after_p2(registry, selected, excluded, query_terms, compact, units)
    return registry
