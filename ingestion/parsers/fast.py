"""Adapt the existing PyMuPDF extraction to the parser runner."""
import pymupdf

from ..parser import PARSER_VERSION, QualityConfig, clean, page_row
from .base import BackendError, BackendInfo
from .schema import make_block, make_page, make_paper, valid_box


class PyMuPDFParser:
    def info(self, device="cpu"):
        return BackendInfo(True, PARSER_VERSION, "none")

    def parse(self, pdf, output, options, paper, key, dimensions, requested):
        pages, seen, section = [], set(), None
        config = QualityConfig()
        with pymupdf.open(pdf) as doc:
            if doc.page_count != len(requested):
                raise BackendError("Staged input page count differs from requested pages")
            for index, number in enumerate(requested):
                row, section = page_row(doc[index], {}, config, section, seen)
                width, height, _ = dimensions[number-1]
                blocks = [
                    make_block(key, number, block["reading_order"], "text", clean(block["text"]),
                               valid_box(block["bbox"], width, height),
                               {"native_block_index": block["source_index"]},
                               [block["section_hint"]] if block.get("section_hint") else [])
                    for block in row["blocks"] if clean(block["text"])
                ]
                pages.append(make_page(number, dimensions, blocks, row["quality_flags"]))
        return make_paper(key, dimensions, requested, pages, [])
