"""Expand an incomplete PDF evidence span only along verified original text."""

import re

from qa_generation.admission import reference_reasons, resolve_ref, span_ref, TRAILING, visible
from qa_generation.evidence_context import COMPLETE
from .chunks import sentence_ranges

WORD_END = re.compile(r"([A-Za-z]{2,})-$")
WORD_START = re.compile(r"([a-z]{2,})\b")
LAYOUT_WRAP = re.compile(r"(?<=[A-Za-z])-[ \t\r]*\n\s*(?=[a-z])")


def render_located(parts, seam=None):
    """Return displayed text and one immutable raw origin per character."""
    chars, locations = [], []
    for part in parts:
        if chars and seam:
            if seam == "dehyphenate":
                chars.pop()
                locations.pop()
        source = part["text"]
        drop = {i for match in LAYOUT_WRAP.finditer(source) for i in range(match.start(), match.end())}
        for offset, ch in enumerate(source):
            if offset in drop:
                continue
            if ch.isspace():
                if not chars or chars[-1] == " ":
                    continue
                ch = " "
            chars.append(ch)
            locations.append([part["evidence_id"], part["char_start"] + offset])
        while chars and chars[-1] == " ":
            chars.pop()
            locations.pop()
    return "".join(chars), locations


def repair_span(index, old):
    if not TRAILING.search(visible(old["text"])) or reference_reasons(index, old):
        return None
    exact = resolve_ref(index, old)
    match = WORD_END.search(exact["text"])
    if not match:
        return None
    page = index.evidence[exact["evidence_id"]]
    if page["evidence_scope"] != "pdf_text":
        return None
    start = exact["char_end"]
    right_page = page
    tail = page["text"][start:]
    if not tail.strip():
        right_page = index.pages[page["version_id"]].get(page["page_number"] + 1)
        if right_page is None:
            return None
        start = 0
        tail = right_page["text"]
    skip = len(tail) - len(tail.lstrip())
    word = WORD_START.match(tail[skip:])
    if not word or (skip and "\n" not in tail[:skip] and right_page is page):
        return None
    crossing_page = right_page is not page
    wrapped = crossing_page or bool(skip)
    glued = match[1] + word[1]
    hyphenated = match[1] + "-" + word[1]
    surrounding = [page["text"][:exact["char_start"]], tail[skip + len(word[1]):]]
    surrounding.extend(p["text"] for number, p in index.pages[page["version_id"]].items()
                       if p is not page and p is not right_page and abs(number - page["page_number"]) <= 1)
    surrounding.append(index.works[page["work_id"]].get("title", ""))
    witness = visible(" ".join(surrounding))
    has_glued = bool(re.search(r"\b" + re.escape(glued) + r"\b", witness, re.I))
    has_hyphen = bool(re.search(r"\b" + re.escape(hyphenated) + r"\b", witness, re.I))
    if wrapped and has_glued == has_hyphen:
        return None
    right_start = start + skip
    right_end = next((b for _, b in sentence_ranges(
        right_page["text"], right_start, min(len(right_page["text"]), right_start + 320)
    ) if COMPLETE.search(visible(right_page["text"][right_start:b]))), None)
    if right_end is None or right_end - right_start + len(exact["text"]) > 540:
        return None
    right = span_ref(index.make_ref(right_page, right_start, right_end))
    if (right["artifact_sha256"] != old["artifact_sha256"] or reference_reasons(index, right)):
        return None
    seam = "dehyphenate" if wrapped and has_glued else "retain_hyphen"
    parts = [old, right]
    display, locations = render_located(parts, seam)
    if not COMPLETE.search(display) or TRAILING.search(display):
        return None
    if crossing_page:
        refs = parts
    else:
        merged = span_ref(index.make_ref(page, old["char_start"], right_end))
        if reference_reasons(index, merged):
            return None
        refs = [merged]
    return {
        "kind": ("cross_page_continuation" if crossing_page else
                 "layout_hyphenation" if seam == "dehyphenate" else "literal_hyphen_continuation"),
        "refs": refs, "components": parts, "display": display, "origins": locations,
    }


def adapt_slots(index, slots):
    adapted, repaired = [], {}
    for number, group in enumerate(slots, 1):
        repair = repair_span(index, group[0]) if len(group) == 1 else None
        if not repair:
            adapted.append(group)
            continue
        adapted.append(repair["refs"])
        repaired[number] = repair
    return adapted, repaired
