"""Conservative Markdown normalization and RAG claim extraction with source offsets."""

from dataclasses import dataclass
import re

BLOCK = re.compile(r"^[ \t]{0,3}(?P<marker>>|#{1,6}|[-+*]|\d{1,9}[.)])[ \t]+(?=\S)")
MATH_START = re.compile(r"^[−+<>=×÷±\d]|^\$|^\\[([]")
STRONG = re.compile(r"(?<![\w*_])(?P<marker>\*\*|__)(?=\S)(?P<content>[^\n]+?)(?<=\S)(?P=marker)(?![\w*_])")
# Match complete, narrowly defined phrases. Unknown prose stays subject to verification.
TRANSITION = re.compile(
    r"(?:根据(?:当前|所给|已提供|提供的)?(?:检索)?证据|根据上述(?:文献|证据)|"
    r"现有文献数据主要描述了以下相关事实|以下是(?:相关事实|主要发现)|下面分点说明|简而言之)"
)
PREFIX = re.compile(r"^\s*(?:根据(?:当前|所给|已提供|提供的)?(?:检索)?证据|根据上述(?:文献|证据)|简而言之)[，,：:]\s*")
SCOPE = re.compile(r"^(?:现有|当前|检索到的)?证据(?:中)?(?:未包含|不足以|无法|不能|未覆盖)|^无法直接回答")
LABEL = re.compile(r"^(?:测量机制|综合征提取|识别方法|图表示|连接规则|适用条件|研究结果|实验设置|概述|结论)$")
BOUNDARY = re.compile(r"[。！？；;]+|\n+|(?<!\d)[.!?](?=\s|$)")


@dataclass(frozen=True)
class Normalized:
    text: str
    offsets: tuple
    headings: frozenset

    def original_range(self, begin, end):
        return self.offsets[begin], self.offsets[end - 1] + 1


def normalize_markdown(source):
    chars, origins, headings = [], [], set()
    cursor = 0
    for line in source.splitlines(keepends=True):
        start = 0
        end = len(line.rstrip("\r\n"))
        heading = False
        while True:
            match = BLOCK.match(line[start:end])
            if not match:
                break
            marker = match["marker"]
            rest = line[start + match.end():end]
            # Operators and decimal/scientific expressions at the start are ambiguous.
            if not marker.startswith("#") and MATH_START.match(rest) and marker in {"-", "+", ">"}:
                break
            if marker[0].isdigit() and re.match(r"^(?:[×÷±/^=]|\*(?!\*))", rest):
                break
            start += match.end()
            heading |= marker.startswith("#")
        if heading:
            closing = re.search(r"[ \t]+#{1,6}[ \t]*$", line[start:end])
            if closing:
                end = start + closing.start()
            headings.add(len(chars))
        omit = set()
        for strong in STRONG.finditer(line, start, end):
            omit.update(range(strong.start(), strong.start("content")))
            omit.update(range(strong.end("content"), strong.end()))
        for n in (*range(start, end), *range(len(line.rstrip("\r\n")), len(line))):
            if n not in omit:
                chars.append(line[n])
                origins.append(cursor + n)
        cursor += len(line)
    return Normalized("".join(chars), tuple(origins), frozenset(headings))


def normalized_span(normalized, start, end):
    return "".join(ch for ch, pos in zip(normalized.text, normalized.offsets) if start <= pos < end)


def claim_units(source, normalized=None):
    """Keep complete Chinese sentences so clauses and their conditions stay together."""
    normalized = normalized or normalize_markdown(source)
    text = normalized.text
    units = []
    cursor = 0
    for boundary in [*BOUNDARY.finditer(text), None]:
        end = boundary.start() if boundary else len(text)
        raw = text[cursor:end]
        left = cursor + len(raw) - len(raw.lstrip())
        right = cursor + len(raw.rstrip())
        is_heading = cursor in normalized.headings
        if boundary:
            cursor = boundary.end()
        if right <= left:
            continue
        trimmed = text[left:right]
        if TRANSITION.fullmatch(trimmed.rstrip("：:，,")) or (
            is_heading and LABEL.fullmatch(trimmed.rstrip("：:，,"))
        ):
            continue
        prefix = PREFIX.match(trimmed)
        if prefix:
            left += prefix.end()
        if right <= left:
            continue
        raw_start, raw_end = normalized.original_range(left, right)
        units.append({
            "unit": len(units) + 1, "answer_span": text[left:right],
            "answer_char_start": raw_start, "answer_char_end": raw_end,
            "normalized_start": left, "normalized_end": right,
            "type": "evidence_scope" if SCOPE.search(text[left:right]) else "scientific_claim",
        })
    return units


def classify_fragment(text):
    stripped = text.strip().rstrip("：:，,")
    if TRANSITION.fullmatch(stripped):
        return "structure_transition"
    if SCOPE.search(stripped):
        return "evidence_scope"
    return "scientific_claim_fragment"
