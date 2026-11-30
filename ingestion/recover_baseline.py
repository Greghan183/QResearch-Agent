"""Recover the five exact-version PDFs into an isolated, reproducible baseline."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from shutil import copyfileobj
import sqlite3

import httpx

from ingestion.downloader import DownloadConfig, DownloadError, Downloader, inspect_pdf, usable_pdf
from ingestion.models import file_id
from ingestion.parser import QualityConfig, parse_papers
from ingestion.parser_runner import PAPERS, parse_paper, read_json, write_json
from ingestion.parsers.base import ParseOptions
from ingestion.parsers.registry import ParserRegistry
from ingestion.parsers.schema import fingerprint
from ingestion.repository import Artifact, Repository, corpus_lock
from ingestion.storage import atomic_output, digest, local_path

PROJECT = Path(__file__).resolve().parents[1]


def historical_entries(path):
    entries = read_json(path)["files"]
    result = {Path(entry["path"]).stem: entry for entry in entries
              if entry["path"].endswith(".pdf") and Path(entry["path"]).stem in PAPERS}
    if set(result) != set(PAPERS):
        raise ValueError("Historical manifest must contain all five exact PDF versions")
    return result


def locate(roots, expected):
    sizes = {item["bytes"]: set() for item in expected.values()}
    for version, item in expected.items():
        sizes[item["bytes"]].add(version)
    found, scanned = {}, set()
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*.pdf"):
            try:
                path = path.resolve()
                if path in scanned or not path.is_file():
                    continue
                scanned.add(path)
                for version in sizes.get(path.stat().st_size, ()):
                    if version not in found and digest(path)[0] == expected[version]["sha256"]:
                        inspect_pdf(path)
                        found[version] = path
            except (OSError, DownloadError):
                continue
    return found, len(scanned)


def register_local(root, version, source, expected):
    relative = f"raw/pdf/{file_id(version)}.pdf"
    destination = local_path(root, relative)
    if source != destination:
        with source.open("rb") as inp, atomic_output(destination, binary=True) as out:
            copyfileobj(inp, out)
            out.flush()
            if digest(Path(out.name))[0] != expected:
                raise ValueError(f"Local PDF changed during copy: {version}")
    sha, size = digest(destination)
    if sha != expected:
        raise ValueError(f"Unexpected local PDF hash: {version}")
    return Artifact(version, "pdf", "success", relative, sha, size)


def recover(root, input_file, history, search_roots=(), *, online=False, client=None):
    if root == PROJECT or root == PROJECT/"data" or root == PROJECT/"data/corpus":
        raise ValueError("Select an isolated baseline output directory")
    expected = historical_entries(history)
    src, scanned = locate(search_roots, expected)
    journal = root/"reports/baseline_recovery.json"
    db = root/"literature.db"
    if root.is_dir() and not journal.is_file() and any(root.iterdir()):
        raise ValueError("Use an empty recovery directory or resume an existing recovery")
    report = {"historical_manifest_sha256": digest(history)[0],
              "input_sha256": digest(input_file)[0], "scanned_local_pdfs": scanned,
              "network_enabled": online, "versions": {}}
    with corpus_lock(root):
        prior = read_json(journal) if journal.is_file() else None
        if db.is_file() and not prior:
            raise ValueError("Baseline directory already has an unrelated literature database")
        if prior and any(prior[k] != report[k] for k in ("historical_manifest_sha256","input_sha256")):
            raise ValueError("Baseline provenance differs; use a fresh run directory")
        if prior:
            report["versions"] = prior["versions"]
        write_json(journal, report)
        connection = httpx.Client(
            timeout=httpx.Timeout(30, connect=12),
            headers={"User-Agent": "QResearch-Agent/0.2.7 (bounded research PDF recovery; serial)",
                     "Accept": "application/pdf", "Accept-Encoding": "identity"},
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
        ) if online and client is None else nullcontext(client)
        with Repository(db) as repo, connection as active:
            run = repo.start_run("recover-baseline", {"online": online})
            blocked = None
            try:
                repo.ingest(input_file, run)
                papers = {paper["version_id"]:paper for paper in repo.versions(False)}
                if set(PAPERS) - papers.keys():
                    raise ValueError("Candidate source is missing a required exact version")
                downloader = Downloader(root, active, DownloadConfig(attempts=2)) if online else None
                for version in PAPERS:
                    entry = expected[version]
                    existing = repo.get_artifact(version, "pdf")
                    previous = report["versions"].get(version, {})
                    result = {"historical_sha256":entry["sha256"], "historical_bytes":entry["bytes"],
                              "attempts":previous.get("attempts", [])}
                    artifact = existing if usable_pdf(root, existing) else None
                    origin = previous.get("origin", "verified_baseline_cache")
                    def record(action, **details):
                        result["attempts"].append({"event":action, **details})
                        repo.event(run, "recover_pdf", action, version, **details)
                    try:
                        if artifact is None and version in src:
                            artifact = register_local(root, version, src[version], entry["sha256"])
                            origin = "local_historical_hash_match"
                        if artifact is None:
                            cached = local_path(root, f"raw/pdf/{file_id(version)}.pdf")
                            if cached.is_file() and digest(cached)[0] == entry["sha256"]:
                                inspect_pdf(cached)
                                artifact = register_local(root, version, cached, entry["sha256"])
                                origin = "local_historical_hash_match"
                        if artifact is None and downloader and not blocked:
                            url=f"https://arxiv.org/pdf/{version}"
                            artifact = downloader.fetch({**papers[version], "pdf_url":url}, record)
                            origin = "official_exact_version_download"
                        if artifact:
                            repo.save_artifact(artifact, run)
                            result.update(status="available", origin=origin, actual_sha256=artifact.sha256,
                                          actual_bytes=artifact.size, historical_match=artifact.sha256==entry["sha256"],
                                          physical_pages=inspect_pdf(root/artifact.path))
                        else:
                            result.update(status="pending", reason=blocked or "no matching local PDF")
                    except (DownloadError, OSError) as exc:
                        kind = getattr(exc, "kind", type(exc).__name__)
                        result.update(status="pending", reason=kind, detail=str(exc))
                        if getattr(exc, "stop", False) or kind in {"HTTP503","ConnectError","ConnectTimeout","ReadTimeout","ReadError"}:
                            blocked = kind
                    report["versions"][version] = result
                    write_json(journal, report)
                available = [papers[v] for v in PAPERS if report["versions"][v]["status"] == "available"]
                if available:
                    report["p0"] = parse_papers(repo, root, run, available, QualityConfig())
                repo.finish_run(run, "success" if len(available) == len(PAPERS) else "partial",
                                {"pdfs":len(available)})
            except BaseException:
                repo.finish_run(run, "interrupted", {})
                raise
    # The runner locks the parser store independently of the corpus repository.
    registry = ParserRegistry()
    for version in PAPERS:
        result = report["versions"][version]
        if result["status"] == "available":
            parsed = parse_paper(registry, root, root, "pymupdf", version, ParseOptions())
            result["parser"] = {name:parsed.get(name) for name in
                                ("status","cache_hit","cache_path","processed_pages","elapsed_seconds","error")}
    recovered = [report["versions"][v] for v in PAPERS if report["versions"][v]["status"] == "available"]
    report["baseline_id"] = fingerprint([(v, report["versions"][v].get("actual_sha256")) for v in PAPERS])
    report["status"] = ("historical_pdf_bytes_recovered" if all(r["historical_match"] for r in recovered)
                        else "new_exact_version_baseline") if len(recovered) == len(PAPERS) else "pending_incomplete"
    write_json(journal, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=PROJECT/"metadata/candidates.v027.audit.jsonl")
    parser.add_argument("--history", type=Path, default=PROJECT/"evidence/historical_linux/baseline_integrity.json")
    parser.add_argument("--search-root", action="append", type=Path, default=[])
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = recover(args.root.resolve(), args.input.resolve(), args.history.resolve(),
                         args.search_root, online=args.online)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(2, f"{type(exc).__name__}: {exc}\n")
    print(report["status"], report["baseline_id"])
    return 3 if report["status"] == "pending_incomplete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
