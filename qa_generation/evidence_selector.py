"""Load eligible evidence and allocate independent works before generating questions."""

from collections import Counter
import json
import re
from urllib.parse import urlsplit

from ingestion.corpus_snapshot import verify
from ingestion.evidence import canonical_text
from ingestion.models import PAPER_ID
from ingestion.parsers.schema import fingerprint
from ingestion.scheduler import rows
from ingestion.storage import digest

ARXIV = re.compile(rf"(?:arxiv(?:\.org/(?:abs|pdf)/|:\s*))({PAPER_ID})(?:v\d+)?", re.I)
HEX = re.compile(r"[a-f0-9]{64}")
MATH = {
    "theorem_condition": "theorem_condition", "verified_theorem_condition": "theorem_condition",
    "equation_candidate": "mathematical_formula", "verified_equation": "mathematical_formula",
}
CLASSIFIERS = {
    "concept_definition": r"\b(?:defined as|refers to|is called|known as|defined by)\b",
    "research_method": r"\b(?:method|protocol|approach|procedure|strategy)\b",
    "algorithm_description": r"\b(?:algorithm|decoder|decoding|update rule)\b",
    "experimental_result": r"\b(?:measured|measuring|experimental|observed|simulations?)\b",
    "limitation": r"\b(?:however|limitation|restricted|drawback|only when|we assume)\b",
    "comparison": r"\b(?:in contrast|compared (?:with|to)|unlike|whereas)\b",
}


def read_baselines(paths):
    data, provenance = [], []
    for path in paths:
        entries = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(entries, list) or len(entries) != 20:
            raise ValueError(f"Exactly 20 protected baseline records required in {path}")
        data.extend(entries)
        provenance.append({"file": str(path), "sha256": digest(path)[0],
                           "review_status_counts": dict(Counter(row.get("review_status") for row in entries))})
    return data, provenance


def work_split(works, protected, seed):
    held_arxiv = {m.group(1).lower() for row in protected for m in ARXIV.finditer(str(row.get("source", "")))}
    held_works = set()
    groups = {}
    for row in works:
        title = re.sub(r"\W+", "", str(row.get("title") or "").casefold())
        key = row.get("normalized_doi") or ("title:" + title if title else row["work_id"])
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        if any(str(r.get("arxiv_base_id", "")).lower() in held_arxiv for r in group):
            held_works.add(key)
    result = {}
    for key, group in groups.items():
        rank = int(fingerprint([seed, key])[:8], 16) % 100
        split = ("held_out" if key in held_works or rank < 10
                 else "development" if rank < 20 else "generation")
        result.update({r["work_id"]: split for r in group})
    return result, sorted(held_arxiv)


def source_valid(row):
    url = urlsplit(row.get("source_url") or "")
    return (url.scheme == "https" and url.hostname in {"arxiv.org", "export.arxiv.org"}
            and url.username is None and url.password is None and url.port in {None, 443}
            and not url.query and not url.fragment
            and url.path == "/abs/" + row["version_id"]
            and HEX.fullmatch(row.get("artifact_sha256") or "") is not None)


def passages(record, source, topic):
    scope = record["evidence_scope"]
    in_latex = scope == "verified_equation"
    text = record["raw_latex"] if in_latex else record["text"]
    if scope in MATH:
        options = [(0, len(text), MATH[scope])]
    else:
        options = []
        # Prefer a full paragraph of page text. Keep verbatim offsets for auditing.
        for paragraph in re.finditer(r"(?s)\S.*?(?=\n\s*\n|\Z)", text):
            raw = paragraph.group()
            if re.search(r"^\s*(?:references|bibliography|fig(?:ure)?[.: ]+\d|table[.: ]+\d)", raw, re.I):
                continue
            for match in re.finditer(r"(?s)(?:^|(?<=[.!?])\s+)(\S.*?[.!?])(?=\s|$)", raw):
                start, _ = match.span(1)
                left = paragraph.start() + start
                right = paragraph.end()
                if right-left > 1250:
                    endings = [m.end() + left for m in re.finditer(r"[.!?](?=\s|$)", text[left:left+1250])]
                    right = endings[-1] if endings else left
                excerpt = text[left:right]
                if not 155 <= len(excerpt) <= 1300 or re.search(r"[\uFFFD\u25A1]", excerpt):
                    continue
                kinds = [k for k, pattern in CLASSIFIERS.items() if re.search(pattern, excerpt, re.I)]
                kind = kinds[0] if kinds else "research_method"
                options.append((left, right, kind))
                break
            if len(options) >= 2:
                break
    for start, end, kind in options:
        if not text[start:end].strip():
            continue
        yield {
            "work_id": record["work_id"], "version_id": record["version_id"],
            "evidence_id": record["evidence_id"], "source_url": source["source_url"],
            "artifact_sha256": source["artifact_sha256"], "section_path": record["section_path"],
            "page_number": record["page_number"], "bbox": record["bbox"],
            "char_start": start, "char_end": end, "offset_coordinate_system": (
                "evidence_raw_latex_unicode_codepoints" if in_latex else "evidence_text_unicode_codepoints"),
            "content_hash": fingerprint(text[start:end]), "quality_status": record["quality_status"],
            "review_status": record["review_status"], "license_status": source["license_status"],
            "kind": kind, "topic": topic, "text": text[start:end], "parent_content_hash": record["normalized_content_hash"],
        }


def select(snapshot, protected, seed):
    manifest = verify(snapshot)
    work_rows = list(rows(snapshot/"works.jsonl"))
    splits, baseline_sources = work_split(work_rows, protected, seed)
    versions = {r["version_id"]: r for r in rows(snapshot/"versions.jsonl")}
    sources = {r["artifact_id"]: r for r in rows(snapshot/"sources.jsonl")}
    papers = {r["version_id"]: r for r in rows(snapshot/"paper_manifest.jsonl")}
    counts = Counter()
    evidence = []
    seen = set()
    for filename in ("evidence.jsonl", "theorem_conditions.jsonl"):
        for r in rows(snapshot/filename):
            if r['evidence_id'] in seen:
                continue
            seen.add(r['evidence_id'])
            scope = r["evidence_scope"]
            if scope not in {"pdf_text", *MATH}:
                continue
            if (scope in MATH and (r["review_status"] != "verified" or not r.get("bbox"))
                    or scope == "pdf_text" and r["formula_risk"]):
                counts["math_risk_excluded"] += 1
                continue
            if r["quality_status"] not in {"accepted", "accepted_with_warning"}:
                counts["quality_excluded"] += 1
                continue
            if splits.get(r["work_id"]) != "generation":
                counts["work_split_excluded"] += 1
                continue
            paper, version, source = papers.get(r["version_id"]), versions.get(r["version_id"]), sources.get(r["artifact_id"])
            if not (paper and version and source and source_valid(source)
                    and version["work_id"] == r["work_id"] and source["version_id"] == r["version_id"]
                    and version["pdf_sha256"] == paper["pdf_sha256"] == source["artifact_sha256"]
                    and r["page_number"] in paper["processed_pages"]
                    and r["normalized_content_hash"] == fingerprint([canonical_text(r["text"]), r.get("raw_latex")])):
                counts["source_excluded"] += 1
                continue
            evidence.extend(passages(r, source, paper["primary_topic"]))
    counts["eligible_passages"] = len(evidence)
    counts["generation_works_with_evidence"] = len({r["work_id"] for r in evidence})
    return manifest["snapshot_id"], evidence, {
        "seed": seed, "work_splits": splits, "held_out_baseline_arxiv": baseline_sources,
        "counts": dict(Counter(splits.values())),
    }, dict(counts)


def allocate(evidence, seed, kind=None):
    """Round-robin by work and group provenance by version-independent split."""
    groups = {}
    seen = set()
    for row in sorted(evidence, key=lambda r: (r["quality_status"] != "accepted",
                                                fingerprint([seed, r["evidence_id"], r["char_start"]]))):
        if (kind and row["kind"] != kind) or row["content_hash"] in seen:
            continue
        seen.add(row["content_hash"])
        groups.setdefault(row["work_id"], []).append(row)
    queue = []
    while groups:
        for key in list(groups):
            queue.append([groups[key].pop(0)])
            if not groups[key]:
                del groups[key]
    return queue

def review_context(snapshot):
    """Inspect exact v0.2.9 review spans while keeping legacy selection replayable."""
    from .evidence_context import EvidenceIndex

    return EvidenceIndex(snapshot)
