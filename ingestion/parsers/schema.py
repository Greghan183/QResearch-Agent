"""Deterministic parser provenance and physical-page records."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math

SCHEMA_VERSION = "1.0"
COORDINATES = "pdf_cropbox_top_left_unrotated_pt"


def fingerprint(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def valid_box(box, width, height):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    if not all(type(value) in (int, float) and math.isfinite(value) for value in box):
        return None
    x0, y0, x1, y1 = box
    if 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height:
        return [x0, y0, x1, y1]
    return None


def make_block(key, number, index, kind, text, box, source, section_path=()):
    return {
        "page_number": number, "block_id": "blk-" + fingerprint([key, number, index, source]),
        "block_type": kind, "reading_order": index, "text": text, "bbox": box,
        "section_path": list(section_path), "source_reference": source,
    }


def make_page(number, dimensions, blocks, flags):
    width, height, rotation = dimensions[number-1]
    return {"page_number": number, "width_pt": width, "height_pt": height, "rotation": rotation,
            "blocks": blocks, "quality_flags": sorted(set(flags))}


@dataclass
class ParsedPaper:
    paper_id: str
    version_id: str
    pdf_sha256: str
    parser_name: str
    parser_version: str
    parser_config_hash: str
    requested_pages: list
    processed_pages: list
    page_count: int
    parse_status: str
    pages: list
    equations: list
    schema_version: str = SCHEMA_VERSION
    coordinate_system: str = COORDINATES

    def as_dict(self):
        return asdict(self)


def make_paper(key, dimensions, requested, pages, equations):
    covered = [page["page_number"] for page in pages]
    if covered != sorted(set(covered)) or set(covered) - set(requested):
        raise ValueError("Invalid physical page coverage")
    complete = "success" if len(requested) == len(dimensions) else "page_subset"
    return ParsedPaper(
        key["version_id"].rsplit("v", 1)[0], key["version_id"], key["pdf_sha256"],
        key["backend"], key["version"], fingerprint(key), requested, covered, len(dimensions),
        complete if covered == requested else "partial", pages, equations,
    )
