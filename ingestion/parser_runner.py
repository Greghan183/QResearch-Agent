"""Run local PDF backends with versioned, independently verified caches."""
import argparse
from contextlib import closing
from dataclasses import asdict
import json
import logging
import math
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

import pymupdf

from .downloader import usable_pdf
from .models import file_id, json_text, utc_now
from .parsers.base import DEVICES, BackendError, ParseOptions
from .parsers.registry import ParserRegistry
from .parsers.schema import SCHEMA_VERSION, fingerprint
from .repository import Artifact, corpus_lock
from .storage import atomic_output, digest, local_path

DEFAULT_CORPUS = Path(__file__).resolve().parents[1] / "data" / "corpus"
PAPERS = ("2410.12551v1", "2408.13687v1", "2112.03708v1", "2109.10805v2", "2410.15870v4")
BACKENDS = ("pymupdf", "mineru", "docling")
LOGGER = logging.getLogger(__name__)


def write_json(path, value):
    with atomic_output(path) as stream:
        stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_paper(corpus, paper_id):
    path = local_path(corpus, "literature.db")
    if not path.is_file():
        raise FileNotFoundError(f"Corpus database missing: {path}")
    sql = """
    SELECT v.metadata_json, a.version_id, a.kind, a.status, a.path, a.sha256, a.size
    FROM paper_versions v JOIN papers p USING(arxiv_id)
    LEFT JOIN artifacts a ON a.version_id=v.version_id AND a.kind='pdf'
    WHERE v.version_id=? OR (p.arxiv_id=? AND p.latest_version_no=v.version_no)
    """
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute(sql, (paper_id, paper_id)).fetchone()
    if not row:
        raise ValueError(f"Unknown paper or version: {paper_id}")
    artifact = Artifact(*row[1:]) if row[1] else None
    pdf = usable_pdf(corpus, artifact)
    if pdf is None:
        raise ValueError(f"No valid cached PDF for {paper_id}")
    return json.loads(row[0]), pdf, artifact.sha256


def parse_range(expression, count):
    if not expression:
        return list(range(1, count + 1))
    result = set()
    for part in expression.split(","):
        value = re.fullmatch(r"([1-9][0-9]{0,6})(?:-([1-9][0-9]{0,6}))?", part.strip())
        if not value:
            raise ValueError("Use 1-based page ranges such as 2-4 or 1,3")
        first, last = int(value.group(1)), int(value.group(2) or value.group(1))
        if not 1 <= first <= last <= count:
            raise ValueError(f"Page range outside the PDF (1–{count})")
        result.update(range(first, last + 1))
    return sorted(result)


def identity(pdf_sha, version_id, backend, info, options, pages):
    return {
        "pdf_sha256": pdf_sha, "version_id": version_id, "backend": backend,
        "version": info.version, "models": info.models, "schema_version": SCHEMA_VERSION,
        "adapter_revision": "0.2.7-rebuilt",
        "requested_pages": pages,
        "formula_enabled": options.formula if backend != "pymupdf" else False,
        "threads": options.threads if backend != "pymupdf" else None,
        **({"device": info.device, "runtime": info.runtime,
            "requested_device": options.device, "table_structure_enabled": options.table_structure}
           if backend != "pymupdf" else {}),
        **({"mineru_tier": "basic", "mineru_small_backend": "torch"} if backend == "mineru" else {}),
        **({"table_structure_enabled": True} if backend == "docling" and options.table_structure else {}),
    }


def artifacts_for(run):
    files = {}
    for path in sorted(run.rglob("*")):
        if path.is_symlink():
            raise BackendError("Parser produced an unsafe symbolic link")
        if path.is_file() and path != run / "manifest.json":
            files[path.relative_to(run).as_posix()] = list(digest(path))
    return files


def verified_run(folder, folder_id=None, key=None):
    try:
        name = folder_id or read_json(local_path(folder, "current.json"))["run"]
        if not re.fullmatch(r"[0-9a-f]{32}", name):
            return None
        run = local_path(folder, name)
        manifest = read_json(local_path(run, "manifest.json"))
        if key is not None and manifest["key"] != key:
            return None
        if manifest.get("status") not in {"success", "page_subset", "partial"}:
            return None
        paths = manifest["files"]
        if "paper.json" not in paths or paths != artifacts_for(run):
            return None
        return run, manifest
    except (OSError, ValueError, TypeError, KeyError, BackendError):
        return None


def stage_input(pdf, copied_pdf, requested, n):
    if requested == list(range(1, n + 1)):
        return pdf
    with pymupdf.open(pdf) as source, pymupdf.open() as subset:
        for number in requested:
            subset.insert_pdf(source, from_page=number - 1, to_page=number - 1)
        subset.save(copied_pdf, no_new_id=True)
    return copied_pdf


def parse_paper(registry, corpus, output, backend, paper_id, options,
                *, page_range=None, force=False, dry_run=False, cache_only=False):
    invocation_started = time.perf_counter()
    engine = registry.get(backend)
    paper, pdf, checksum = read_paper(corpus, paper_id)
    with pymupdf.open(pdf) as document:
        dimensions = [(page.cropbox.width, page.cropbox.height, page.rotation) for page in document]
    requested = parse_range(page_range, len(dimensions))
    version_id = paper["version_id"]
    base = {"backend": backend, "version_id": version_id, "requested_pages": requested,
            "pdf_sha256": checksum, "started_at": utc_now()}
    if dry_run:
        return {**base, "status": "planned", "options": asdict(options)}
    store = local_path(output, "processed/parsers")
    info = engine.info(options.device) if backend != "pymupdf" else engine.info()
    if not info.available:
        result = {**base, "status": "unavailable", "error": info.reason,
                  "parser_version": info.version, "requested_device": options.device, "device": info.device}
        if not cache_only:
            failure = local_path(store, f"attempts/{uuid4().hex}.json")
            write_json(failure, result)
        return result
    key = identity(checksum, version_id, backend, info, options, requested)
    folder = local_path(store, f"{backend}/{file_id(version_id)}/{fingerprint(key)}")
    if cache_only:
        hit = verified_run(folder, key=key)
        if hit and hit[1]["status"] in {"success", "page_subset"}:
            return {**hit[1], "cache_hit": True, "cache_path": hit[0].relative_to(output).as_posix()}
        return {**base, "status": "cache_miss"}
    with corpus_lock(store):
        hit = None if force else verified_run(folder, key=key)
        if hit and hit[1]["status"] in {"success", "page_subset"}:
            run, manifest = hit
            lookup = {**base, "status": "cache_hit", "coverage_status": manifest["status"],
                      "cache_path": run.relative_to(output).as_posix(),
                      "lookup_seconds": time.perf_counter() - invocation_started}
            write_json(local_path(store, f"attempts/{uuid4().hex}.json"), lookup)
            return {**manifest, **{k: v for k, v in lookup.items() if k != "status"},
                    "cache_hit": True}
        run_id = uuid4().hex
        folder.mkdir(parents=True, exist_ok=True)
        result = {**base, "key": key, "cache_hit": False}
        with TemporaryDirectory(prefix="parse-", dir=folder) as temporary:
            staging = Path(temporary)
            payload = staging / "native"
            payload.mkdir()
            try:
                material = stage_input(pdf, staging / "input.pdf", requested, len(dimensions))
                result["parsed_input_sha256"] = digest(material)[0]
                started = time.perf_counter()
                parsed = engine.parse(material, payload, options, paper, key, dimensions, requested)
                result["elapsed_seconds"] = time.perf_counter() - started
                result["status"] = parsed.parse_status
                if not parsed.processed_pages:
                    raise BackendError("Backend did not return any processed page")
                result["processed_pages"] = parsed.processed_pages
                result["equation_blocks"] = len(parsed.equations)
                if (payload / "resources.json").is_file():
                    result["resources"] = read_json(payload / "resources.json")
                if (payload / "processing.json").is_file():
                    facts = read_json(payload / "processing.json")
                    result["native_metrics"] = {
                        k: v for k, v in facts.items() if k not in {"errors", "order", "page_indices"}
                    }
                write_json(payload / "paper.json", parsed.as_dict())
            except (BackendError, OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                result["status"] = "failed"
                result["error"] = f"{type(exc).__name__}: {exc}"
            destination = folder / run_id
            result["cache_path"] = destination.relative_to(output).as_posix()
            result["files"] = artifacts_for(payload)
            write_json(payload / "manifest.json", result)
            payload.rename(destination)
        if result["status"] != "failed":
            write_json(folder / "current.json", {"run": run_id})
        return result


def settings(parser):
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--backend", choices=BACKENDS, default="pymupdf")
    parser.add_argument("--page-range", help="1-based inclusive physical pages, for example 2-4 or 1,3")
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--no-formula", action="store_true")
    parser.add_argument("--table-structure", action="store_true", help="enable separately provisioned Docling TableFormer")
    parser.add_argument("--device", choices=DEVICES, default="cpu", help="specialized backend device")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING", "ERROR"), default="INFO")


def options_from(args):
    if not math.isfinite(args.timeout) or not 0 < args.timeout <= 1800:
        raise ValueError("Timeout must be > 0 and <= 1800 seconds")
    if not 1 <= args.threads <= 32:
        raise ValueError("Threads must be between 1 and 32")
    return ParseOptions(args.timeout, args.threads, not args.no_formula, args.table_structure, args.device)


def main(argv=None):
    pymupdf.set_messages(stream=sys.stderr)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("--device", choices=DEVICES, default="cpu")
    ingest = sub.add_parser("parse")
    settings(ingest)
    ingest.add_argument("--paper-id", default=PAPERS[0])
    args = parser.parse_args(argv)
    registry = ParserRegistry()
    if args.command == "check":
        print(json_text({name: asdict(parser.info(args.device)) for name, parser in registry.backends.items()}))
        return 0
    logging.basicConfig(level=args.log_level)
    try:
        corpus = args.data_dir.resolve()
        output = (args.output_dir or corpus).resolve()
        result = parse_paper(registry, corpus, output, args.backend, args.paper_id, options_from(args),
                             page_range=args.page_range, force=args.force, dry_run=args.dry_run)
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        LOGGER.error("%s", exc)
        return 1
    print(json_text({k: v for k, v in result.items() if k != "files"}))
    return 0 if result["status"] in {"success", "page_subset", "planned"} else 3


if __name__ == "__main__":
    sys.exit(main())
