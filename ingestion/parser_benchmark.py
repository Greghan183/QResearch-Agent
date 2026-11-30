"""Discover verified parser records without mutating the baseline."""
import sqlite3

from .models import file_id
from .parser import reading_order
from .parser_runner import BACKENDS, read_json, read_paper, verified_run
from .parsers.schema import SCHEMA_VERSION, fingerprint


def find_results(corpus, parser_root, versions):
    manifests, parsed = [], {}
    for version in sorted(set(versions)):
        try:
            paper, _, checksum = read_paper(corpus, version)
        except (OSError, ValueError, sqlite3.Error):
            continue
        for backend in BACKENDS:
            source = parser_root / "processed" / "parsers" / backend / file_id(version)
            best = None
            for marker in sorted(source.glob("*/current.json")):
                hit = verified_run(marker.parent)
                if not hit:
                    continue
                path, manifest = hit
                try:
                    document = read_json(path/"paper.json")
                    key = manifest["key"]
                    pages = document["processed_pages"]
                    if (
                        manifest["pdf_sha256"] != checksum or key["pdf_sha256"] != checksum
                        or manifest["backend"] != backend or key["backend"] != backend
                        or manifest["version_id"] != version or key["version_id"] != version
                        or document["version_id"] != version or document["paper_id"] != paper["arxiv_id"]
                        or document["pdf_sha256"] != checksum or document["parser_name"] != backend
                        or document["parser_version"] != key["version"]
                        or document["parser_config_hash"] != fingerprint(key)
                        or key["schema_version"] != SCHEMA_VERSION or document["schema_version"] != SCHEMA_VERSION
                        or document["parse_status"] != manifest["status"]
                        or document["requested_pages"] != key["requested_pages"]
                        or pages != manifest["processed_pages"] or pages != sorted(set(pages))
                        or [page["page_number"] for page in document["pages"]] != pages
                        or any(type(n) is not int or not 1 <= n <= document["page_count"] for n in pages)
                    ):
                        continue
                    rank = len(pages), manifest["status"] != "partial", bool(key["formula_enabled"]), path.name
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                if best is None or rank > best[0]:
                    best = rank, manifest, document
            if best:
                manifests.append(best[1])
                parsed[backend, version] = best[2]
    return manifests, parsed


def uncertain_columns(page):
    blocks = [block for block in page["blocks"] if block.get("bbox") and block.get("text")]
    _, layout, uncertain = reading_order(blocks, page["width_pt"])
    return uncertain or (layout == "two_column" and bool(page.get("rotation")))
