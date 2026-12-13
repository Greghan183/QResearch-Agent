"""Locate body text, adjacent-page context and exact quotes in a verified snapshot."""

from collections import defaultdict
import re

from ingestion.corpus_snapshot import verify
from ingestion.evidence import canonical_text, evidence_content_hash
from ingestion.parsers.schema import fingerprint
from .evidence_selector import source_valid
from .review_feedback import read_jsonl

HEADING = re.compile(r"^\s*(?:(?:[IVX]+|\d+)[.)]?\s+)?(references|bibliography|acknowledg(?:e)?ments?|"
                     r"funding(?: information)?|author contributions?|(?:table of )?contents)\s*[.:]?\s*$", re.I)
RESUME = re.compile(r"^\s*(?:appendix\b|supplemental (?:material|information)\b|"
                    r"(?:[IVX]+|\d+)\.\s+(?:discussion|methods|results|conclusions|introduction)\s*$)", re.I)
BIB_HEAD = re.compile(r"^\s*(?:\[\d+\]\s+)?(?:[A-Z]\.\s*(?:[A-Z]\.\s*)?(?:[A-Z][\w’ʼ-]+)|"
                      r"[A-Z][\w’ʼ-]+,\s+[A-Z]\.)")
BIB_MARK = re.compile(r"\b(?:Phys\. Rev|arXiv:|Quantum \d|vol\.|Springer|University Press|doi:|Proc\.)|\((?:19|20)\d\d[a-z]?\)", re.I)
TOC = re.compile(r"\.{3,}\s*\d+\s*$|^\s*(?:[IVX]+\.|[A-Z]\.)\s+\S.{3,120}\s+\d+\s*$")
MARGIN = re.compile(r"^\s*(?:\d{1,3}|arXiv:\S+\s+\[[^]]+\].*|[\w.+-]+@[\w.-]+\.\w+)\s*$")
TABLE = re.compile(r"^\s*(?:table\s+[IVX\d]+[.:]|\S.{0,22}\s+(?:MHz|GHz|kHz|mK|μs|µs|ns)\b)", re.I)
COMPLETE = re.compile(r'[.!?][”"\')\]]*$')
SPLIT_SENTENCE = re.compile(r'(?<=[.!?])\s+(?=[“"\[(A-Z0-9])')
ABBREVIATION = re.compile(r"(?i)(?:\b(?:e\.g|i\.e|ref|refs|fig|figs|eq|eqs|et al|sec|phys|rev|lett|proc|dr|vol)\.|\b[A-Z]\.)$")
COMPARISON_BOUNDARY = re.compile(r'(?<=[!?])\s+|(?<![A-Z])(?<=[.])\s+(?=(?:[A-Z][a-z]{2,}|[“"])[^.]|[\[(])')


def clean(value):
    return canonical_text(re.sub(r"(?<=[A-Za-z])-\s*\r?\n\s*(?=[a-z])", "", value or ""))


def heading_type(line):
    header = HEADING.fullmatch(line)
    if not header:
        return None
    label = header[1].casefold()
    if label in {"references", "bibliography"}:
        return "REFERENCE_POLLUTION"
    if label.endswith("contents"):
        return "TOC_POLLUTION"
    return "ACKNOWLEDGEMENT_POLLUTION"


def regions(text, previous=None):
    """Classify bounded regions without discarding inline citations or appendix body."""
    state = previous
    spans = []
    for match in re.finditer(r"[^\r\n]+", text):
        line = match.group()
        heading = heading_type(line)
        if heading:
            state = heading
        elif RESUME.match(line):
            state = None
        elif state in {"ACKNOWLEDGEMENT_POLLUTION", "TOC_POLLUTION"} and re.match(
                r"^\s*(?:[IVX]+\.|\d+\.)\s+\S", line) and not TOC.search(line):
            state = None
        kind = state
        if MARGIN.fullmatch(line):
            kind = "PAGE_MARGIN"
        elif TOC.search(line):
            kind = "TOC_POLLUTION"
        elif TABLE.search(line):
            kind = "TABLE_STRUCTURE_LOSS"
        elif BIB_HEAD.match(line) and BIB_MARK.search(line):
            kind = "REFERENCE_POLLUTION"
        spans.append((match.start(), match.end(), kind))
    return spans, state if state == "REFERENCE_POLLUTION" else None


def section_flags(text, start, end, prev=None):
    spans,_ = regions(text, prev)
    return {kind for left,right,kind in spans if kind and start < right and end > left}


def span_segments(text, legacy=False):
    cursor = 0
    for sep in (COMPARISON_BOUNDARY if legacy else SPLIT_SENTENCE).finditer(text):
        if not legacy and ABBREVIATION.search(text[max(0,sep.start()-14):sep.start()]):
            continue
        if sep.start()-cursor >= 38:
            yield cursor, sep.start()
        cursor = sep.end()
    if len(text)-cursor >= 38:
        yield cursor,len(text)


class EvidenceIndex:
    def __init__(self, snapshot):
        self.snapshot = verify(snapshot)["snapshot_id"]
        self.works = {r["work_id"]:r for r in read_jsonl(snapshot/"works.jsonl")}
        self.sources = {r["artifact_id"]:r for r in read_jsonl(snapshot/"sources.jsonl")}
        self.versions = {r["version_id"]:r for r in read_jsonl(snapshot/"versions.jsonl")}
        self.papers = {r["version_id"]:r for r in read_jsonl(snapshot/"paper_manifest.jsonl")}
        self.evidence = {r["evidence_id"]:r for r in read_jsonl(snapshot/"evidence.jsonl")}
        self.pages = defaultdict(dict)
        self.risks = {}
        for record in self.evidence.values():
            if record["evidence_scope"] == "pdf_text":
                self.pages[record["version_id"]][record["page_number"]] = record
        for version, pages in self.pages.items():
            prior = None
            for page,r in sorted(pages.items()):
                spans, prior = regions(r["text"], prior)
                self.risks[(version,page)] = spans

    def make_ref(self, record, start, end):
        source = self.sources[record["artifact_id"]]
        version = self.versions[record["version_id"]]
        paper = self.papers[record["version_id"]]
        is_latex = record["evidence_scope"]=="verified_equation"
        raw = record["raw_latex"] if is_latex else record["text"]
        hash_options = {evidence_content_hash(record["text"], record["raw_latex"], equation=is_latex)}
        if is_latex:  # Existing frozen equation records used an empty textual component.
            hash_options.add(fingerprint(["", raw]))
        if not (isinstance(raw,str) and source_valid(source) and source["version_id"] == record["version_id"]
                and version["work_id"] == record["work_id"] and record["page_number"] in paper["processed_pages"]
                and version["pdf_sha256"] == paper["pdf_sha256"] == source["artifact_sha256"]
                and 0 <= start < end <= len(raw)
                and record["normalized_content_hash"] in hash_options):
            raise ValueError("Evidence source, PDF hash or span is inconsistent")
        return {"evidence_id":record["evidence_id"],"version_id":record["version_id"],"work_id":record["work_id"],
                "page_number":record["page_number"],"bbox":record["bbox"],"source_url":source["source_url"],
                "artifact_sha256":source["artifact_sha256"],"char_start":start,"char_end":end,
                "offset_coordinate_system":"evidence_raw_latex_unicode_codepoints" if is_latex else "evidence_text_unicode_codepoints",
                "content_hash":fingerprint(raw[start:end]),"review_status":record["review_status"],
                "parent_content_hash":record["normalized_content_hash"],"text":raw[start:end]}

    def resolve(self, ref):
        result = self.make_ref(self.evidence[ref["evidence_id"]],ref["char_start"],ref["char_end"])
        for key,value in result.items():
            if key != "text" and ref.get(key) != value:
                raise ValueError(f"Frozen evidence mismatch: {key}")
        return result

    def flags(self, ref):
        return sorted({kind for left,right,kind in self.risks[(ref["version_id"],ref["page_number"])]
                       if kind and ref["char_start"] < right and ref["char_end"] > left})

    def anchors(self, ref, include_neighbors=True, *, legacy=False):
        """Expose parseable sentence spans and both components of defensible page joins."""
        page = ref["page_number"]
        version = ref["version_id"]
        before = page-1 if include_neighbors else page
        after = page+1 if include_neighbors else page
        out, first, last = [], {}, {}
        for p in range(before,after+1):
            record = self.pages[version].get(p)
            if not record:
                continue
            text = record["text"]
            for a,b in span_segments(text,legacy):
                raw_left = text[a:b]
                left = a+len(raw_left)-len(raw_left.lstrip())
                right = a+len(raw_left.rstrip())
                if not 35 <= right-left <= 430:
                    continue
                candidate = self.make_ref(record,left,right)
                if set(self.flags(candidate))-{"PAGE_MARGIN"} or "\ufffd" in candidate["text"]:
                    continue
                quoted = clean(candidate["text"])
                if a == 0:
                    first[p] = candidate
                if b == len(text):
                    last[p] = candidate
                if COMPLETE.search(quoted) and not re.match(r"^[a-z]",quoted):
                    out.append([candidate])
        for p, left in last.items():
            right = first.get(p+1)
            if right and not COMPLETE.search(clean(left["text"])) and re.match(r"^[a-z]",clean(right["text"])):
                if COMPLETE.search(clean(right["text"])):
                    out.append([left,right])
        return out


def anchor_text(group):
    return " ".join(clean(r["text"]) for r in group)
