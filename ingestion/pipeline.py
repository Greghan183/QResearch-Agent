"""Offline-first arXiv metadata, PDF and page corpus pipeline."""
import argparse
import json
import logging
from pathlib import Path
import sqlite3
import sys

import httpx

from .classifier import Classifier, classify_repository
from .downloader import PREFERRED, download_papers, select_papers
from .exporter import export_pages
from .models import json_text
from .parser import QualityConfig, parse_papers
from .quality import summarize, write_reports
from .repository import Repository, corpus_lock

LOGGER = logging.getLogger(__name__)
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "corpus"


def bounded_limit(value):
    number = int(value)
    if not 1 <= number <= 20:
        raise argparse.ArgumentTypeError("expected a limit from 1 to 20")
    return number


def options(parser):
    parser.add_argument("--data-dir", type=Path, help="corpus directory")
    parser.add_argument("--log-level", choices=("ERROR", "WARNING", "INFO", "DEBUG"))
    parser.add_argument("--dry-run", action="store_true", help="show the plan without changing files or using network")
    parser.add_argument("--quality-config", type=Path, help="JSON object with quality thresholds")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    options(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("ingest", "classify", "download", "parse", "export", "stats", "run"):
        sub = subparsers.add_parser(name, argument_default=argparse.SUPPRESS)
        options(sub)
        if name in {"ingest", "run"}:
            sub.add_argument("--input", type=Path)
        if name in {"classify", "run"}:
            sub.add_argument("--rules-config", type=Path)
        if name in {"download", "parse", "run"}:
            limit_name = "--download-limit" if name == "run" else "--limit"
            sub.add_argument(limit_name, type=bounded_limit, default=5, dest="limit")
            sub.add_argument("--ids", nargs="+", help="arXiv IDs without version suffix, in desired order")
        if name in {"download", "run"}:
            sub.add_argument("--cache-only", action="store_true", help="verify local PDFs without any HTTP requests")
    return parser


def input_path(root, given=None, *, required=True):
    path = given or root / "candidates.jsonl"
    if not path.exists() and path.name == "candidates.jsonl":
        alternative = path.with_name("candidates(1).jsonl")
        if alternative.is_file():
            path = alternative
    if required and not path.is_file():
        raise FileNotFoundError(f"Candidate file does not exist: {path}")
    return path.resolve()


def object_config(path):
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a configuration object: {path.name}")
    return data


def execute(repo, root, args, run_id, *, client=None, download_config=None):
    command = args.command
    counts = {}
    quality = QualityConfig.from_dict(object_config(getattr(args, "quality_config", None)))
    if command in {"ingest", "run"}:
        path = input_path(root, getattr(args, "input", None))
        LOGGER.info("Importing %s", path)
        counts["ingest"] = repo.ingest(path, run_id)
    if command in {"classify", "run"}:
        classifier = Classifier(object_config(getattr(args, "rules_config", None)))
        counts["classify"] = classify_repository(repo, classifier)
    if command in {"download", "parse", "run"}:
        ids = getattr(args, "ids", ())
        if command == "parse" and not ids:
            available = select_papers(repo, len(list(repo.versions())), prioritize=True)
            papers = [
                paper for paper in available
                if (artifact := repo.get_artifact(paper["version_id"], "pdf"))
                and artifact.status == "success"
            ][:args.limit]
        else:
            papers = select_papers(repo, args.limit, ids)
    if command in {"download", "run"}:
        cache_only = getattr(args, "cache_only", False)
        if cache_only or client is not None:
            counts["download"] = download_papers(repo, root, run_id, papers, client=client,
                                                 config=download_config, cache_only=cache_only)
        else:
            timeout = httpx.Timeout(30, connect=12)
            headers = {
                "User-Agent": "QResearch-Agent/0.2.4 (bounded arXiv research corpus; serial)",
                "Accept": "application/pdf", "Accept-Encoding": "identity",
            }
            with httpx.Client(timeout=timeout, headers=headers,
                              limits=httpx.Limits(max_connections=1, max_keepalive_connections=1)) as active:
                counts["download"] = download_papers(repo, root, run_id, papers, client=active,
                                                     config=download_config)
    if command in {"parse", "run"}:
        counts["parse"] = parse_papers(repo, root, run_id, papers, quality)
    if command in {"export", "run"}:
        counts["export"] = export_pages(repo, root, run_id, quality)
    report = summarize(repo, root, quality, run_id, counts)
    write_reports(repo, root, report)
    return report


def run_pipeline(args, *, client=None, download_config=None):
    root = getattr(args, "data_dir", DEFAULT_ROOT).resolve()
    params = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    params["data_dir"] = str(root)
    if args.command in {"ingest", "run"}:
        params["input"] = str(input_path(
            root, getattr(args, "input", None), required=getattr(args, "dry_run", False),
        ))
    if getattr(args, "dry_run", False):
        return {"dry_run": True, "plan": params, "preferred_ids": PREFERRED}, 0
    db_path = root / "literature.db"
    with corpus_lock(root), Repository(db_path) as repo:
        run_id = repo.start_run(args.command, params)
        try:
            report = execute(repo, root, args, run_id, client=client, download_config=download_config)
        except KeyboardInterrupt:
            repo.finish_run(run_id, "interrupted", {})
            raise
        except Exception as exc:
            repo.event(run_id, args.command, "fatal", error_type=type(exc).__name__, error_message=str(exc))
            repo.finish_run(run_id, "failed", {"error_type": type(exc).__name__, "error_message": str(exc)})
            try:
                report = summarize(repo, root, QualityConfig(), run_id, {})
                write_reports(repo, root, report)
            except (OSError, ValueError, RuntimeError, sqlite3.Error):
                LOGGER.debug("Could not write a report for the failed run", exc_info=True)
            raise
        stages = report["stage_counts"]
        problems = any(
            totals.get("failed", 0) or totals.get("rejected", 0) or totals.get("partial", 0)
            or totals.get("not_attempted", 0) or totals.get("quality_excluded", 0)
            for totals in stages.values()
        )
        repo.finish_run(run_id, "partial" if problems else "success", stages)
        return report, 3 if problems else 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(args, "log_level", "INFO"), format="%(levelname)s %(message)s")
    # Packet-level HTTP logs are unnecessary for normal runs and can be verbose.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    try:
        report, status = run_pipeline(args)
    except KeyboardInterrupt:
        LOGGER.error("Interrupted")
        return 130
    except (ImportError, OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        LOGGER.error("%s: %s", type(exc).__name__, exc)
        return 1
    if report.get("dry_run"):
        print(json_text(report))
    else:
        print(json_text({key: report[key] for key in (
            "run_id", "stage_counts", "table_counts", "download", "parse", "pages", "relevance_labels",
        )}))
    return status


if __name__ == "__main__":
    sys.exit(main())
