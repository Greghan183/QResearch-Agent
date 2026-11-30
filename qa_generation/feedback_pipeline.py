"""Run local QA admission, frozen comparison replay and bounded validation."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

from ingestion.parser_runner import read_json
from ingestion.repository import corpus_lock
from ingestion.task_queue import TaskQueue
from llm_client import ModelError, OllamaClient
from .evidence_selector import read_baselines, review_context
from .review_feedback import PILOT_DS, PILOT_SNAPSHOT, import_feedback, pilot, read_jsonl, validate_reviews
from .revise_feedback import regress
from .review_page import export_review
from .validation_fix import ARCHIVE, audit_special_pilot, replay, run_retest

DEFAULT_ROOT=Path("local-runs/campaign-v0291")


def build_cli():
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest="command",required=True)
    help_by_name={"compare":"offline replay of the 60 frozen candidates",
                  "resume":"replay and reapply current admission to persisted verifier receipts",
                  "revise":"recheck the three targeted historical pilot revisions without changing the Q&A"}
    for command in ("import","revise","regress","compare","review-export","resume","status"):
        sub=commands.add_parser(command,help=help_by_name.get(command))
        sub.add_argument("--output-dir",type=Path,default=DEFAULT_ROOT)
        if command=="import":
            sub.add_argument("--reviews",type=Path,required=True)
        if command in {"compare","resume"}:
            sub.add_argument("--retest",action="store_true",help="run compact verifier for the frozen bounded cohort")
            sub.add_argument("--offline",action="store_true",help="read only saved verifier results")
    return cli


def check_import(root):
    report=read_json(root/"human_review_import_report.json")
    records, summary, _=validate_reviews(Path(report["source_path"]),PILOT_DS)
    if records!=read_jsonl(root/"human_reviews_imported.jsonl") or summary!=report:
        raise ValueError("Imported feedback no longer matches its frozen source and binding")
    return records


def execute(args):
    root=args.output_dir.resolve()
    if args.command=="status":
        if root not in {DEFAULT_ROOT.resolve(),ARCHIVE.resolve()}:
            raise ValueError("Select the formal V0.2.9 or V0.2.9.1 run")
        return {name:read_json(root/name) for name in ("human_review_import_report.json","qa_revision_report.json",
                "qa_comparison_metrics.json","evidence_gate_audit.json","validator_efficiency_report.json") if (root/name).is_file()}
    if root!=DEFAULT_ROOT.resolve():
        raise ValueError("Historical results are read-only. Use local-runs/campaign-v0291.")
    with corpus_lock(root/".qa-review-lock"):
        if args.command=="import":
            return import_feedback(args.reviews,PILOT_DS,root)
        if args.command=="revise":
            return audit_special_pilot(root)
        if args.command in {"regress","review-export"}:
            imported=check_import(ARCHIVE)
            originals,samples=pilot(PILOT_DS)
            if args.command=="review-export":
                return export_review(root,imported,samples)
            protected,_=read_baselines([Path("data/baseline_qa.json")])
            return regress(root,imported,originals,review_context(PILOT_SNAPSHOT),protected)
        result={"comparison":replay(root)}
        restore=args.command=="resume" and (root/"verification_plan.json").is_file()
        if args.retest or restore:
            client_scope=nullcontext() if args.offline or not args.retest else OllamaClient(timeout=60)
            with TaskQueue(root/"tasks.db") as queue,client_scope as client:
                result["verification"]=run_retest(root,queue,client)
        return result


def main(argv=None):
    try:
        print(json.dumps(execute(build_cli().parse_args(argv)),ensure_ascii=False,indent=2))
    except (OSError,KeyError,ValueError,RuntimeError,ModelError) as exc:
        print(f"{type(exc).__name__}: {exc}",file=sys.stderr)
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
