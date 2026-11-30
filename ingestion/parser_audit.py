"""Conservative cross-parser equation matching for the V2 review queue."""
import re
import unicodedata

TOKENS = re.compile(r"\\[a-zA-Z]+|\\.|[^\s]")


def math_tokens(latex):
    return TOKENS.findall(unicodedata.normalize("NFC", latex or ""))


def cautious_candidate(document, sample):
    box = sample.get("bbox")
    if document.get("pdf_sha256") != sample.get("pdf_sha256") or not box or len(box) != 4:
        return None
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        return None
    area = (x1-x0)*(y1-y0)
    matches = []
    for item in document["equations"]:
        other = item.get("bbox")
        if item["page_number"] != sample["page_number"] or not other:
            continue
        a0, b0, a1, b1 = other
        vertical = max(0, min(y1, b1)-max(y0, b0))
        common = max(0, min(x1, a1)-max(x0, a0)) * vertical
        union = area + (a1-a0)*(b1-b0) - common
        score = common / union if union > 0 else 0
        # An equation number can be printed immediately beside the expression.
        label_gap = x0-a1
        nearby_label = 0 <= label_gap <= 8 and vertical >= 0.5*(y1-y0) and x1-x0 <= 22
        if score >= 0.25 or nearby_label:
            matches.append((score, item["block_id"]))
    if matches:
        return {"block_id": max(matches)[1], "candidate_count": len(matches)}
    return None
