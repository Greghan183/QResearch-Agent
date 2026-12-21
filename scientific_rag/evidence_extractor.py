"""Select whole, source-bound evidence groups from the existing ranked hits."""
from itertools import zip_longest
import re

from qa_generation.admission import resolve_ref
from . import candidate_v510
from .evidence_first import evidence_registry
from .question_planner import DIMENSION_PATTERNS

CONDITION = re.compile(
    r"\b(?:if|only if|provided that|assuming|under|unless|requires?|subject to|independent|"
    r"identically distributed|for all|for a fixed|we assume)\b|假设|前提|仅当|适用于", re.I)
ANCHORS = re.compile(
    r"\b(?:definition|theorem|lemma|experiment|simulation|noise|protocol|algorithm|"
    r"probability|qubit|measurement|threshold)\w*\b|[<>≤≥=]|定理|公式|测量|噪声", re.I)
TERM = re.compile(r"[a-z0-9][a-z0-9_-]{2,}|[\u3400-\u9fff]{2,}", re.I)
SUBJECT = re.compile(r"\b(?:the|this|our|each|a)\s+[\w ()/−-]{3,68}?\s+"
                     r"(?=is\b|are\b|uses?\b|requires?\b|achieves?\b|consists?\b)", re.I)


class CollectBudget:
    """Collect the admitted post-reranking pool before applying the actual prompt budget."""
    prompt_limit = 8192

    def check(self, question, entries, count, *, contract=None):
        return 0, 0, True


def exact_parts(index, entry):
    parts = []
    refs = entry["repair"]["components"] if entry["repair"] else entry["refs"]
    for ref, source in zip(refs, entry["sources"], strict=True):
        item = resolve_ref(index, ref)
        if item["version_id"] != source["version_id"] or item["artifact_sha256"] != source["pdf_sha256"]:
            raise ValueError("Extracted span identity differs from source")
        parts.append({"source_version": item["version_id"], "paper_title": source["title"],
                      "page_number": item["page_number"], "evidence_id": source["evidence_id"],
                      "original_quote": item["text"],
                      "source_span": {"span_id": source["span_id"], "pdf_sha256": item["artifact_sha256"],
                                      "char_start": item["char_start"], "char_end": item["char_end"]}})
    return parts


def describe(index, entry):
    parts = exact_parts(index, entry)
    versions = {part["source_version"] for part in parts}
    if len(versions) != 1:
        raise ValueError("Evidence group crosses paper versions")
    text = " ".join(part["original_quote"] for part in parts)
    match = SUBJECT.search(text)
    return {"source_version": parts[0]["source_version"],
            "subject": match.group().strip() if match else parts[0]["paper_title"],
            "property": [name for name, pattern in DIMENSION_PATTERNS.items() if re.search(pattern, text, re.I)],
            "conditions": [part["original_quote"] for part in parts if CONDITION.search(part["original_quote"])],
            "result": [part["original_quote"] for part in parts if re.search(DIMENSION_PATTERNS["results"], part["original_quote"], re.I)],
            "evidence_ids": list(dict.fromkeys(part["evidence_id"] for part in parts)),
            "original_quote": [part["original_quote"] for part in parts],
            "page_number": sorted({part["page_number"] for part in parts}),
            "source_span": [part["source_span"] | {"page_number": part["page_number"]} for part in parts]}


def pack(index, plan, streams, count, budget, *, mode="extracted"):
    if mode not in {"p0", "extracted"}:
        raise ValueError("Unknown evidence mode")
    if candidate_v510.mode() == "aware":
        raise ValueError("V0.6.0 evidence selection requires the P0 registry")
    if mode == "p0" and len(streams) == 1:
        selected, skips = evidence_registry(index, plan.question, streams[0], count, budget=budget, strategy="p0")
        return selected, [describe(index, unit) for unit in selected], [skips]

    selected = []
    public = []
    skips = []
    terms = {term.casefold() for term in TERM.findall(plan.question)}
    ordered = []
    for hits in streams:
        candidates, omitted = evidence_registry(index, plan.question, hits, count,
                                                  budget=CollectBudget(), strategy="p0")
        skips.append(omitted)
        annotated = [(unit, describe(index, unit)) for unit in candidates]
        if mode == "extracted":
            def priority(pair):
                unit, fact = pair
                words = {term.casefold() for term in TERM.findall(unit["text"])}
                direct = len(words & terms)
                typed = len(set(plan.dimensions) & set(fact["property"]))
                return (bool(direct or typed), typed, direct, bool(fact["conditions"]),
                        bool(ANCHORS.search(unit["text"])))
            annotated.sort(key=priority, reverse=True)
        ordered.append(annotated)

    # Interleave matching-length scopes. No candidate can evict a complete admitted group.
    seen = set()
    for row in zip_longest(*ordered):
        for pair in row:
            if pair is None:
                continue
            unit, fact = pair
            spans = tuple((source["version_id"], source["pdf_sha256"], source["page_number"],
                           source["char_start"], source["char_end"]) for source in unit["sources"])
            if spans in seen:
                continue
            trial = {**unit, "citation_id": f"E{len(selected) + 1:02d}"}
            if budget.check(plan.question, [*selected, trial], count)[2]:
                selected.append(trial)
                public.append(fact)
                seen.add(spans)
    return selected, public, skips
