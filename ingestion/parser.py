"""Page-level PDF extraction with reproducible layout and quality heuristics."""
from dataclasses import dataclass, asdict, fields
from hashlib import sha256
from importlib.metadata import version
import json
import re
import unicodedata

import pymupdf

from .downloader import usable_pdf
from .models import file_id, json_text
from .repository import Artifact
from .storage import digest, local_path, verified_path, write_jsonl

PARSER_NAME = "PyMuPDF"
PARSER_VERSION = f"1.0+pymupdf.{version('PyMuPDF')}"
SECTION = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+|[IVX]+\.\s+)?"
    r"(?:abstract|introduction|background|preliminaries|methods?|materials and methods|"
    r"results(?: and discussion)?|discussion|conclusions?|references|"
    r"acknowledg[e]?ments?|supplementary (?:material|information)|appendix(?: [a-z])?)$",
    re.I,
)
NUMBERED = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.)\s+[A-Z][^\n]{2,78}$")


@dataclass(frozen=True)
class QualityConfig:
    sparse_chars: int = 30
    garbled_ratio: float = 0.02
    formula_symbols: int = 12
    formula_ratio: float = 0.04
    min_nonempty_ratio: float = 0.05
    max_garbled_pages_ratio: float = 0.5
    allow_partial: bool = True

    @classmethod
    def from_dict(cls, values=None):
        values = {} if values is None else values
        if not isinstance(values, dict) or set(values) - {field.name for field in fields(cls)}:
            raise ValueError("Invalid quality configuration keys")
        config = cls(**values)
        for name in ("sparse_chars", "formula_symbols"):
            if type(getattr(config, name)) is not int or getattr(config, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("garbled_ratio", "formula_ratio", "min_nonempty_ratio", "max_garbled_pages_ratio"):
            number = getattr(config, name)
            if type(number) not in (float, int) or not 0 <= number <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if type(config.allow_partial) is not bool:
            raise ValueError("allow_partial must be boolean")
        return config

    def signature(self):
        # Export thresholds do not change extracted text or page-level flags.
        settings = asdict(self)
        for name in ("min_nonempty_ratio", "max_garbled_pages_ratio", "allow_partial"):
            settings.pop(name)
        return sha256(json_text(settings).encode()).hexdigest()


def clean(text):
    lines = [" ".join(line.split()) for line in unicodedata.normalize("NFC", text).splitlines()]
    return "\n".join(lines).strip()


def reading_order(blocks, width):
    middle = width * 0.5
    gap = width * 0.035
    useful = [block for block in blocks if len(block["text"].strip()) >= 25]
    left = [block for block in useful if block["bbox"][2] <= middle + gap]
    right = [block for block in useful if block["bbox"][0] >= middle - gap]
    by_position = sorted(blocks, key=lambda block: (round(block["bbox"][1] / 3), block["bbox"][0]))
    if not left or not right:
        return by_position, "single_or_undetected", False
    overlaps = any(
        min(first["bbox"][3], second["bbox"][3]) - max(first["bbox"][1], second["bbox"][1]) > 8
        for first in left for second in right
    )
    if not overlaps:
        return by_position, "single_or_undetected", False
    ordered, band = [], []
    uncertain = len(left) == len(right) == 1
    for block in by_position:
        x0, _, x1, _ = block["bbox"]
        if x0 < middle - gap and x1 > middle + gap:
            ordered.extend(sorted(band, key=lambda item: (item["bbox"][0] >= middle - gap, item["bbox"][1])))
            ordered.append(block)
            band.clear()
        else:
            band.append(block)
    ordered.extend(sorted(band, key=lambda item: (item["bbox"][0] >= middle - gap, item["bbox"][1])))
    return ordered, "two_column", uncertain


def page_row(page, common, config, current_section, seen_text):
    blocks = [
        {"source_index": index, "block_number": block[5], "bbox": list(block[:4]), "text": block[4]}
        for index, block in enumerate(page.get_text("blocks", sort=False))
        if block[6] == 0
    ]
    raw_text = "\n".join(block["text"] for block in blocks)
    # Text coordinates use the unrotated page width.
    ordered, layout, uncertain = reading_order(blocks, page.cropbox.width)
    page_section = current_section
    for index, block in enumerate(ordered):
        block["reading_order"] = index
        lines = clean(block["text"]).splitlines()
        if not lines:
            continue
        first = lines[0]
        if len(first) <= 90 and (SECTION.fullmatch(first) or (len(lines) == 1 and NUMBERED.fullmatch(first))):
            current_section = first
            if index == 0 or page_section is None:
                page_section = current_section
        block["section_hint"] = current_section
    cleaned = "\n\n".join(text for block in ordered if (text := clean(block["text"])))
    size = len(cleaned)
    replacements = raw_text.count("\ufffd")
    bad_chars = sum(unicodedata.category(char) in {"Cc", "Co", "Cs"} and not char.isspace()
                    for char in cleaned)
    symbols = sum(unicodedata.category(char) == "Sm" or "\u0370" <= char <= "\u03ff"
                  for char in cleaned)
    flags = []
    if not size:
        flags.append("empty_text")
    if size < config.sparse_chars:
        flags.append("sparse_text")
        if page.get_image_info():
            flags.append("possible_scan_or_figure_page")
    if replacements:
        flags.append("replacement_characters")
    if size and (replacements + bad_chars) / size > config.garbled_ratio:
        flags.append("suspected_garbled_text")
    if raw_text.count("(cid:") or bad_chars or replacements:
        flags.append("possible_formula_or_glyph_loss")
    if symbols >= config.formula_symbols and symbols / max(size, 1) >= config.formula_ratio:
        flags.append("formula_dense")
    if uncertain or (page.rotation and layout == "two_column"):
        flags.append("uncertain_column_order")
    if cleaned:
        fingerprint = sha256(" ".join(cleaned.split()).encode()).hexdigest()
        if fingerprint in seen_text:
            flags.append("duplicate_page_text")
        seen_text.add(fingerprint)
    return {
        **common, "page_number": page.number + 1, "raw_text": raw_text, "cleaned_text": cleaned,
        "blocks": blocks, "section_hint": page_section, "quality_flags": flags,
        "layout": layout, "replacement_characters": replacements,
    }, current_section


def extract_pages(pdf, paper, pdf_sha256, config):
    common = {
        key: paper[key] for key in ("document_id", "arxiv_id", "version_id", "source_url")
    }
    common.update(pdf_sha256=pdf_sha256, parser_name=PARSER_NAME, parser_version=PARSER_VERSION)
    current_section = None
    seen_text = set()
    for number in range(pdf.page_count):
        try:
            row, current_section = page_row(pdf[number], common, config, current_section, seen_text)
        except (ValueError, RuntimeError, UnicodeError) as exc:
            row = {
                **common, "page_number": number + 1, "raw_text": "", "cleaned_text": "",
                "blocks": [], "section_hint": current_section, "quality_flags": ["extraction_error", "empty_text"],
                "layout": "unknown", "replacement_characters": 0,
                "error_type": type(exc).__name__, "error_message": str(exc),
            }
        yield row


def read_pages(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def parse_one(root, paper, pdf_artifact, pdf_path, config):
    version_id = paper["version_id"]
    signature = config.signature()
    relative = f"processed/pages/{file_id(version_id)}.jsonl"
    destination = local_path(root, relative)
    failures = 0
    page_count = 0
    with pymupdf.open(pdf_path) as pdf:
        def rows():
            nonlocal failures, page_count
            for row in extract_pages(pdf, paper, pdf_artifact.sha256, config):
                page_count += 1
                failures += int("extraction_error" in row["quality_flags"])
                yield row
            if failures == page_count:
                raise ValueError("Unable to extract any PDF page")
        write_jsonl(destination, rows())
    sha, size = digest(destination)
    return Artifact(
        version_id, "pages", "partial" if failures else "success", relative, sha, size,
        pdf_artifact.sha256, PARSER_VERSION, signature, page_count,
        "PageExtractionError" if failures else None,
        f"{failures} of {page_count} pages failed extraction" if failures else None,
    )


def parser_cache(root, pages, pdf, config):
    if (pages is not None and pages.parent_sha256 == pdf.sha256
            and pages.parser_version == PARSER_VERSION and pages.config_hash == config.signature()):
        return verified_path(root, pages)
    return None


def parse_papers(repo, root, run_id, papers, config):
    counts = {"selected": len(papers), "success": 0, "partial": 0, "failed": 0,
              "skipped": 0, "not_attempted": 0}
    for paper in papers:
        version_id = paper["version_id"]
        pdf = repo.get_artifact(version_id, "pdf")
        pdf_path = usable_pdf(root, pdf)
        if pdf_path is None and (pdf is None or pdf.status != "success"):
            counts["not_attempted"] += 1
            repo.event(run_id, "parse", "not_attempted", version_id, reason="no_downloaded_pdf")
            continue
        if pdf_path is None:
            artifact = Artifact(version_id, "pages", "failed", error_type="InvalidPDF",
                                error_message="PDF missing, corrupt or inconsistent with its stored hash")
        elif parser_cache(root, repo.get_artifact(version_id, "pages"), pdf, config):
            counts["skipped"] += 1
            repo.event(run_id, "parse", "skipped", version_id, reason="verified_cache")
            continue
        else:
            try:
                artifact = parse_one(root, paper, pdf, pdf_path, config)
            except (OSError, ValueError, RuntimeError) as exc:
                artifact = Artifact(version_id, "pages", "failed", parent_sha256=pdf.sha256,
                                    parser_version=PARSER_VERSION, config_hash=config.signature(),
                                    error_type=type(exc).__name__, error_message=str(exc))
        repo.save_artifact(artifact, run_id, page_count=artifact.page_count)
        counts[artifact.status] += 1
    return counts
