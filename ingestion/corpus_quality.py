"""Deterministic text admission and conservative PDF formula association."""
from collections import defaultdict
import math
import unicodedata

from .parser_audit import math_tokens

PROFILES = ("exploratory", "standard", "strict_scientific")
LAYOUT = {"uncertain_column_order"}
GLYPHS = {"possible_formula_or_glyph_loss", "replacement_characters", "suspected_garbled_text"}
FORMULA = {"formula_dense"} | GLYPHS
SEVERE = {"suspected_garbled_text", "suspected_corrupt_characters", "replacement_characters"}


def classify_page(text, flags, missing_coordinates, profile):
    if profile not in PROFILES:
        raise ValueError(f"Unknown corpus profile: {profile}")
    flags = set(flags)
    if not text.strip() or "extraction_error" in flags:
        return "rejected", sorted(flags | {"unusable_page_text"})
    if any(char == "\ufffd" or unicodedata.category(char) in {"Co", "Cs"} for char in text):
        flags.add("suspected_corrupt_characters")
    if missing_coordinates:
        flags.add("missing_block_coordinates")
    if profile == "strict_scientific" and flags.intersection(
        GLYPHS | LAYOUT | SEVERE | {"missing_block_coordinates", "possible_scan_or_figure_page"}
    ):
        return "needs_review", sorted(flags)
    if profile == "standard" and flags.intersection(SEVERE):
        return "needs_review", sorted(flags)
    return ("accepted_with_warning" if flags else "accepted"), sorted(flags)


def usable_box(box, width, height):
    return (
        isinstance(box, (tuple, list)) and len(box) == 4
        and all(type(x) in (int, float) and math.isfinite(x) for x in box)
        and type(width) in (int, float) and type(height) in (int, float)
        and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height
    )


def iou(left, right):
    x = max(0, min(left[2], right[2]) - max(left[0], right[0]))
    y = max(0, min(left[3], right[3]) - max(left[1], right[1]))
    overlap = x * y
    first = (left[2] - left[0]) * (left[3] - left[1])
    second = (right[2] - right[0]) * (right[3] - right[1])
    return overlap / (first + second - overlap) if overlap else 0


def associate_equations(candidates, threshold=0.55, margin=0.12):
    """Pair unique mutual matches on one verified PDF page. Scores are geometric."""
    groups = defaultdict(list)
    for candidate in candidates:
        if candidate["bbox"] is not None:
            source = candidate["source"]
            groups[(candidate["version_id"], source["pdf_sha256"], candidate["page_number"])].append(candidate)

    pairs = {}
    for subset in groups.values():
        primary = [row for row in subset if row["source"]["parser_name"] == "mineru"]
        secondary = [row for row in subset if row["source"]["parser_name"] == "docling"]
        scores = defaultdict(list)
        for left in primary:
            for right in secondary:
                score = iou(left["bbox"], right["bbox"])
                scores[left["candidate_id"]].append((score, right["candidate_id"]))
                scores[right["candidate_id"]].append((score, left["candidate_id"]))
        best = {}
        for candidate_id, ranking in scores.items():
            ranking.sort(key=lambda item: (-item[0], item[1]))
            score, match = ranking[0]
            runner_up = ranking[1][0] if len(ranking) > 1 else 0
            if score >= threshold and score - runner_up >= margin:
                best[candidate_id] = score, match
        for left in primary:
            left_id = left["candidate_id"]
            if left_id not in best:
                continue
            score, right_id = best[left_id]
            if right_id in best and best[right_id][1] == left_id:
                pairs[left_id] = right_id, round(score, 6)
                pairs[right_id] = left_id, round(score, 6)
    return pairs


def formula_sequence_agreement(left, right):
    if not left["latex"] or not right["latex"]:
        return None
    return math_tokens(left["latex"]) == math_tokens(right["latex"])
