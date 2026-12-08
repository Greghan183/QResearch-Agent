"""Build reproducible, page-bound chunks from a verified paper snapshot."""

from collections import Counter
from pathlib import Path
import re
from statistics import median

from ingestion.parser_runner import read_json, write_json
from ingestion.parsers.schema import fingerprint
from ingestion.storage import digest, write_jsonl
from qa_generation.admission import admission_preflight, non_body_spans, resolve_ref, span_ref
from qa_generation.evidence_context import ABBREVIATION, COMPLETE, SPLIT_SENTENCE, clean
from qa_generation.review_feedback import read_jsonl

SCHEMA = "qresearch-rag-chunks-v030.1"
HEADING = re.compile(
    r"(?m)^[ \t]*((?:(?:[IVX]+\.|\d+(?:\.\d+)*\.?|Appendix [A-Z]\.?)[ \t]+"
    r"[A-Z][^\n.!?]{2,75}|Abstract|Introduction|Methods|Results|Discussion|Conclusions?))[ \t]*$"
)
THEOREM = re.compile(r"^\s*(?:theorem|lemma|proposition|corollary)\b", re.I)
CONDITION = re.compile(r"^\s*(?:if|when|where|provided|under|assuming|for all|then|and)\b", re.I)
ESTIMATE = re.compile(r"[A-Za-z]+|\d{1,3}|[^\w\s]|[^\x00-\x7f]", re.UNICODE)


class TokenCounter:
    def __init__(self, path=None):
        self.codec = None
        self.identity = {"mode": "estimated"}
        if path:
            from tokenizers import Tokenizer

            path = Path(path)
            self.codec = Tokenizer.from_file(str(path))
            self.codec.no_truncation()
            self.codec.no_padding()
            self.identity = {"mode": "tokenizer", "sha256": digest(path)[0]}

    def __call__(self, text):
        if self.codec:
            return len(self.codec.encode(text, add_special_tokens=False).ids)
        return sum(max(1, (len(piece) + 3) // 4) for piece in ESTIMATE.findall(text))


def clean_ranges(text, blocked):
    cursor = 0
    for start, end in sorted(blocked):
        if cursor < start:
            yield cursor, start
        cursor = max(cursor, end)
    if cursor < len(text):
        yield cursor, len(text)


def sentence_ranges(text, start, end):
    cursor = start
    for match in SPLIT_SENTENCE.finditer(text, start, end):
        if ABBREVIATION.search(text[max(cursor, match.start() - 16):match.start()]):
            continue
        yield cursor, match.start()
        cursor = match.end()
    yield cursor, end


def make_unit(index, record, start, end, section):
    text = record["text"][start:end]
    start += len(text) - len(text.lstrip())
    end -= len(text) - len(text.rstrip())
    if end <= start:
        return None
    ref = span_ref(index.make_ref(record, start, end))
    if admission_preflight(index, {}, [ref]):
        return None
    return {
        "section": section, "refs": [ref], "text": clean(ref["text"]),
        "formula_risk": bool(record["formula_risk"]),
        "protected": bool(THEOREM.match(ref["text"])),
    }


def page_units(index, version, page, record, section, stats):
    text = record["text"]
    flagged = [*index.risks[version, page], *non_body_spans(text)]
    cuts = [(start, end) for start, end, reason in flagged if reason]
    stats["non_body_pages"] += bool(cuts)
    items = []
    for start, end in clean_ranges(text, cuts):
        cursor = start
        boundaries = [(m.start(), m.end(), m[1].strip()) for m in HEADING.finditer(text, start, end)]
        for left, right, label in [*boundaries, (end, end, section)]:
            for para in re.finditer(r"\S[\s\S]*?(?=\n[ \t]*\n|\Z)", text[cursor:left]):
                a, b = cursor + para.start(), cursor + para.end()
                candidate = text[a:b]
                # Prefer whole statements. Split oversized ordinary paragraphs at sentences only.
                if THEOREM.match(candidate):
                    spans = [(a, b)]
                else:
                    spans = list(sentence_ranges(text, a, b))
                for lo, hi in spans:
                    unit = make_unit(index, record, lo, hi, section)
                    if unit:
                        items.append(unit)
                    elif clean(text[lo:hi]):
                        stats["rejected_spans"] += 1
            cursor = right
            if right != end or left != end:
                section = label
    return items, section


def join_units(units):
    result = []
    for unit in units:
        if result:
            prior = result[-1]
            previous = prior["refs"][-1]
            current = unit["refs"][0]
            contiguous = (
                current["page_number"] == previous["page_number"] + 1
                or (current["page_number"] == previous["page_number"]
                    and current["char_start"] - previous["char_end"] <= 4)
            )
            continues = CONDITION.match(unit["text"]) or (
                current["page_number"] != previous["page_number"]
                and not COMPLETE.search(prior["text"]) and unit["text"][:1].islower()
            )
            if contiguous and prior["section"] == unit["section"] and continues and not unit["protected"]:
                prior["refs"].extend(unit["refs"])
                prior["text"] += "\n" + unit["text"]
                prior["protected"] |= unit["protected"]
                prior["formula_risk"] |= unit["formula_risk"]
                continue
        result.append(unit)
    return result


def pack(units, count, target, overlap, maximum, stats):
    pending = []

    def size(parts):
        return count("\n".join(item["text"] for item in parts))

    for unit in units:
        if pending and (pending[-1]["section"] != unit["section"] or
                        unit["refs"][0]["page_number"] > pending[-1]["refs"][-1]["page_number"] + 1):
            yield pending
            pending = []
        if size([unit]) > maximum:
            # A hard limit keeps a broken PDF extraction from forcing a truncated embedding.
            # Preserve an oversized theorem in the source snapshot for review.
            if pending:
                yield pending
                pending = []
            stats["oversized_protected" if unit["protected"] else "oversized_sentence"] += 1
            continue
        if pending and size([*pending, unit]) > target:
            yield pending
            suffix = []
            for previous in reversed(pending):
                if size([previous, *suffix]) > overlap or size([previous, *suffix, unit]) > maximum:
                    break
                suffix.insert(0, previous)
            pending = suffix
        pending.append(unit)
    if pending:
        yield pending


def chunk_id(refs, section, policy):
    stable_refs = [(r["evidence_id"], r["content_hash"]) for r in refs]
    return fingerprint([SCHEMA, policy, section, stable_refs])


def build_chunks(index, count, *, target=512, overlap=64, maximum=768):
    if not 0 <= overlap < target <= maximum <= 768:
        raise ValueError("Chunk settings require 0 <= overlap < target <= maximum <= 768")
    policy = {"target": target, "overlap": overlap, "maximum": maximum, **count.identity}
    stats = Counter()
    for version, pages in sorted(index.pages.items()):
        units, section = [], "未标注章节"
        for page, record in sorted(pages.items()):
            stats["pages_considered"] += 1
            if (record["quality_status"] not in {"accepted", "accepted_with_warning"}
                    or "ordinary_text" not in record["allowed_usage"]):
                continue
            parts, section = page_units(index, version, page, record, section, stats)
            units.extend(parts)
        for group in pack(join_units(units), count, target, overlap, maximum, stats):
            refs = [ref for unit in group for ref in unit["refs"]]
            body = "\n".join(unit["text"] for unit in group)
            record = refs[0]
            section = group[0]["section"]
            yield {
                "chunk_id": chunk_id(refs, section, policy),
                "snapshot_id": index.snapshot, "work_id": record["work_id"], "version_id": version,
                "section": section, "page_number": record["page_number"],
                "page_numbers": sorted({r["page_number"] for r in refs}),
                "evidence_ids": list(dict.fromkeys(r["parent_evidence_id"] for r in refs)),
                "source_url": record["source_url"], "token_count": count(body),
                "math_status": "unverified_math_risk" if any(u["formula_risk"] for u in group) else "ordinary_text",
                "contains_theorem": any(u["protected"] for u in group),
                "text": body, "refs": refs, "unit_sizes": [len(u["refs"]) for u in group],
            }, stats


def export_chunks(index, root, count, *, target=512, overlap=64, maximum=768):
    pairs = list(build_chunks(index, count, target=target, overlap=overlap, maximum=maximum))
    if not pairs:
        raise ValueError("No admissible scientific paper text in this snapshot")
    rows = [row for row, _ in pairs]
    if len({r["chunk_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate chunk ID")
    lengths = sorted(row["token_count"] for row in rows)
    papers = {r["version_id"] for r in rows}
    pages = {(r["version_id"], p) for r in rows for p in r["page_numbers"]}
    path = root / "chunks.jsonl"
    write_jsonl(path, rows)
    report = {
        "schema": SCHEMA, "snapshot_id": index.snapshot, "tokenizer": count.identity,
        "target": target, "overlap": overlap, "maximum": maximum, "chunks_sha256": digest(path)[0],
        "chunks": len(rows), "papers": len(papers), "snapshot_papers": len(index.papers), "pages": len(pages),
        "cross_page_chunks": sum(len(r["page_numbers"]) > 1 for r in rows),
        "theorem_chunks": sum(r["contains_theorem"] for r in rows),
        "math_status": dict(Counter(r["math_status"] for r in rows)),
        "filter_counts": dict(pairs[-1][1]),
        "length": {"min": lengths[0], "median": median(lengths),
                   "p95": lengths[(95 * len(lengths) + 99) // 100 - 1], "max": lengths[-1]},
    }
    write_json(root / "chunking_report.json", report)
    return report


def load_chunks(root, index):
    path = root / "chunks.jsonl"
    report = read_json(root / "chunking_report.json")
    if (report["schema"] != SCHEMA or report["snapshot_id"] != index.snapshot
            or report["chunks_sha256"] != digest(path)[0]):
        raise ValueError("Chunk manifest does not match the verified snapshot and file")
    rows = read_jsonl(path)
    result = {}
    for row in rows:
        refs = row["refs"]
        valid = [resolve_ref(index, ref) for ref in refs]
        policy = {**report["tokenizer"], **{k: report[k] for k in ("target", "overlap", "maximum")}}
        keys = {r["version_id"] for r in valid}
        if (not valid or row["snapshot_id"] != index.snapshot or keys != {row["version_id"]}
                or any(ref["text"] != exact["text"] for ref, exact in zip(refs, valid))
                or row["text"] != "\n".join(clean(r["text"]) for r in valid)
                or row["page_numbers"] != sorted({r["page_number"] for r in valid})
                or row["chunk_id"] != chunk_id(refs, row["section"], policy)
                or sum(row["unit_sizes"]) != len(refs)
                or any(type(size) is not int or size < 1 for size in row["unit_sizes"])
                or any(index.evidence[x["evidence_id"]]["evidence_scope"] != "pdf_text" for x in valid)
                or row["evidence_ids"] != list(dict.fromkeys(r["evidence_id"] for r in valid))
                or row["work_id"] != valid[0]["work_id"] or row["source_url"] != valid[0]["source_url"]
                or row["page_number"] != row["page_numbers"][0] or row["chunk_id"] in result):
            raise ValueError("Chunk source, identity or rendered text does not match")
        result[row["chunk_id"]] = row
    if len(result) != report["chunks"]:
        raise ValueError("Unexpected chunk count")
    return report, result
