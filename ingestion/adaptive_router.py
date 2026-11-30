"""Explainable diagnostics and careful selection of a single PDF page representation."""
from collections import Counter
import re
import unicodedata

from .corpus_quality import usable_box
from .parser_benchmark import uncertain_columns

SUBSUP = re.compile(r"[₀-₉⁰-⁹⁺⁻⁽⁾]|\w[_^]\w")
THEOREM = re.compile(r"\b(?:theorem|lemma|corollary|proposition|proof)\b", re.I)
CAPTION = re.compile(r"(?:^|\n)\s*(?:fig(?:ure)?\.?|table)\s+\d", re.I)
EXPERIMENT = re.compile(r"\b(?:experiment|experimental results|logical error rate|decoder latency)\b", re.I)
CONDITION = re.compile(r"\b(?:if and only if|provided that|under the assumption|subject to)\b", re.I)
MATH_CHARS = set("∑∫∏⊗⊕†‡⟨⟩〈〉∥≤≥≠≈∞±")
EQUATION_NUMBER = re.compile(r"\([A-Z]?\d{1,3}\)\s*$",re.M)


def visible_text(page):
    return "\n\n".join(b["text"] for b in sorted(page["blocks"], key=lambda item:item["reading_order"])
                       if b.get("text") and b.get("block_type") not in {"equation","figure","table"})


def margin_repeats(pages):
    locations = Counter()
    per_page = {}
    for page in pages:
        margins = set()
        for block in page["blocks"]:
            text = (block.get("text") or "").strip()
            box = block.get("bbox")
            if box and 3 <= len(text) <= 90 and (
                box[1] <= 0.08*page["height_pt"] or box[3] >= 0.92*page["height_pt"]
            ):
                margins.add(re.sub(r"\d+","#",text).casefold())
        per_page[page["page_number"]] = margins
        locations.update(margins)
    return {n:sum(locations[t]>=3 for t in text) for n,text in per_page.items()}


def inspect_page(page, options, *, repeated_margin=0, seed=False, qsv=False):
    text = visible_text(page)
    flags = set(page.get("quality_flags", ()))
    n = max(len(text),1)
    letters = sum(ch.isalnum() for ch in text)
    controls = sum(unicodedata.category(ch) in {"Cc","Cs"} and ch not in "\n\t\r" for ch in text)
    private = sum(unicodedata.category(ch) == "Co" for ch in text)
    replacements = text.count("\ufffd")
    cid = len(re.findall(r"\(cid:\d+\)",text,re.I))
    broken = len(re.findall(r"[A-Za-z]-\s*\n\s*[a-z]",text))
    math = sum(ch in MATH_CHARS or unicodedata.category(ch) == "Sm" for ch in text)
    dirac = len(re.findall(r"[⟨〈][^⟨〈\n]{1,120}[|⟩〉]|\|[^|\n]{1,120}[⟩〉]",text))
    sub = len(SUBSUP.findall(text))
    number = len(EQUATION_NUMBER.findall(text))
    theorem = bool(THEOREM.search(text)); experiment = bool(EXPERIMENT.search(text))
    conditions = bool(CONDITION.search(text))
    glyph_flag = "possible_formula_or_glyph_loss" in flags
    relevant_blocks = [b for b in page["blocks"] if b.get("text")]
    box_coverage = sum(usable_box(b.get("bbox"), page["width_pt"],page["height_pt"])
                       for b in relevant_blocks)/max(len(relevant_blocks),1)
    boxes = [b["bbox"] for b in relevant_blocks if b.get("bbox")]
    two_columns = (any(b[2]<=page["width_pt"]*.535 for b in boxes)
                   and any(b[0]>=page["width_pt"]*.465 for b in boxes))
    caption_mixing = any(len(b.get("text") or "")>240 and CAPTION.search(b["text"]) and
                         not CAPTION.match(b["text"]) for b in relevant_blocks)
    layout_flag = bool("uncertain_column_order" in flags or uncertain_columns(page))
    severe = bool(replacements or cid or (private+controls)/n >= .02 or "suspected_garbled_text" in flags)
    risk_text = min(1.0, .62*severe+.45*(letters<options["minimum_text_chars"])+
                    .17*bool(private or controls)+.15*("duplicate_page_text" in flags)+.10*(broken>=6))
    risk_formula = min(1.0, .60*glyph_flag+.36*("formula_dense" in flags)+.28*(math/n>.035)+
                      .22*(number>=2)+.18*bool(dirac or sub)+.20*theorem)
    risk_layout = min(1.0, .62*layout_flag+.24*(box_coverage<options["minimum_box_coverage"])+
                      .17*caption_mixing+.12*bool(repeated_margin)+.10*two_columns+
                      .22*("possible_scan_or_figure_page" in flags))
    priority = min(1.0,.30*seed+.25*qsv+.15*theorem+.12*experiment+.18*conditions)
    features = {
        "effective_alnum_chars":letters,"control_ratio":round(controls/n,6),"private_use_ratio":round(private/n,6),
        "replacement_characters":replacements,"cid_markers":cid,"line_break_hyphens":broken,
        "repeated_page_text":"duplicate_page_text" in flags,"math_density":round(math/n,6),
        "dirac_markers":dirac,"sub_super_markers":sub,"daggers":text.count("†")+text.count("‡"),
        "sums_integrals_matrix":sum(text.count(ch) for ch in "∑∫∏⎡⎣"),"formula_numbers":number,
        "two_column_geometry":two_columns,"block_box_coverage":round(box_coverage,6),
        "caption_or_table_mix":caption_mixing,"repeated_margin_blocks":repeated_margin,
        "theorem_or_proof":theorem,"condition_marker":conditions,"experimental_results_marker":experiment,
        "core_seed":seed,"qsv":qsv,"severe_glyph_loss":severe,"layout_conflict":layout_flag,
    }
    scores = {"text_risk":round(risk_text,4),"formula_risk":round(risk_formula,4),
              "layout_risk":round(risk_layout,4),"evidence_priority":round(priority,4)}
    value = max(risk_text,risk_formula,risk_layout)
    level = "high" if value>=options["thresholds"]["high"] else "medium" if value>=options["thresholds"]["medium"] else "low"
    return {"features":features,"risk":scores,"level":level,"rule_version":options["rule_version"]}


def route(assessment, options):
    r = assessment["risk"]; high = options["thresholds"]["high"]
    formula = r["formula_risk"]>=high
    layout = r["layout_risk"]>=high or (r["text_risk"]>=high and not formula)
    if formula and layout:
        backends = ["mineru","docling"] if r["formula_risk"]>=r["layout_risk"] else ["docling","mineru"]
        return "D", backends, "compound_formula_and_layout_risk"
    if formula:
        return "C", ["mineru","docling"], "mathematical_content_or_glyph_risk"
    if layout:
        return "B", ["docling"], "structure_or_text_risk"
    return "A", [], "baseline_without_high_risk"


def compare_page(base, enhanced, current, candidate, options):
    if base["page_number"] != enhanced["page_number"] or (
        (base["width_pt"],base["height_pt"],base["rotation"]) !=
        (enhanced["width_pt"],enhanced["height_pt"],enhanced["rotation"])
    ):
        return False,"source_page_geometry_mismatch"
    original, replacement = visible_text(base),visible_text(enhanced)
    if not replacement.strip() or candidate["features"]["severe_glyph_loss"]:
        return False,"replacement_missing_or_garbled"
    if candidate["features"]["block_box_coverage"] < options["minimum_box_coverage"]:
        return False,"replacement_has_insufficient_coordinates"
    first = Counter(re.findall(r"[^\W\d_]{2,}",original.casefold()))
    second = Counter(re.findall(r"[^\W\d_]{2,}",replacement.casefold()))
    retention = sum((first&second).values())/max(sum(first.values()),1)
    if original and (len(replacement)<options["minimum_retained_text_ratio"]*len(original)
                     or retention<options["minimum_word_retention"]):
        return False,"replacement_loses_text_coverage"
    before,after = current["risk"],candidate["risk"]
    if after["layout_risk"]>max(before["layout_risk"],options["thresholds"]["high"]) or (
        before["text_risk"]-after["text_risk"]<options["minimum_improvement"]
        and before["layout_risk"]-after["layout_risk"]<options["minimum_improvement"]
    ):
        return False,"no_demonstrated_text_or_layout_improvement"
    return True,"demonstrated_text_or_layout_improvement"
