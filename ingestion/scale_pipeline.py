"""Bounded V0.2.7 campaign CLI built on the existing SQLite queue and parsers."""
import argparse
from contextlib import closing, nullcontext
import json
from pathlib import Path
from shutil import copytree
import sqlite3
import sys

import httpx
import pymupdf

from .adaptive_parser import assess
from .batch_collector import TOPICS, choose_papers, score_record
from .corpus_builder import read_approvals
from .campaign_quality import TIERS, copy_seed_pdfs, validate_campaign
from .corpus_quality import PROFILES
from .corpus_snapshot import NAMES, publish, verify
from .evidence import SCHEMA_VERSION, build_evidence, doi, work_id
from .external_source import external_rows, import_passages
from .models import file_id
from .parser_runner import DEFAULT_CORPUS, PAPERS, read_json, read_paper, verified_run, write_json
from .parsers.base import DEVICES, ParseOptions
from .parsers.registry import ParserRegistry
from .repository import Repository, corpus_lock
from .resource_manager import GIB, resources
from .scheduler import Scheduler, initialize_campaign, rows
from .storage import local_path
from .task_queue import TaskQueue

CONFIGS = Path(__file__).resolve().parents[1]/"configs"
DEFAULT_ROOT = DEFAULT_CORPUS/"campaign-v027"
SNAPSHOT_CHOICES = (
    "check", "audit", "plan", "run", "resume", "status", "benchmark", "import-external",
    "add-paper", "snapshot", "verify",
)


def bounded(maximum, minimum=0):
    def parse(value):
        number = int(value)
        if not minimum <= number <= maximum:
            raise argparse.ArgumentTypeError(f"expected {minimum}–{maximum}")
        return number
    return parse


def build_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in SNAPSHOT_CHOICES:
        sub = commands.add_parser(name)
        sub.add_argument("--root", "--data-dir", type=Path, default=DEFAULT_ROOT)
        sub.add_argument("--dry-run", action="store_true")
        if name == "verify":
            sub.add_argument("--snapshot", type=Path, required=True)
        if name in {"check","audit","plan","run","resume","add-paper","benchmark"}:
            sub.add_argument("--baseline", type=Path, default=DEFAULT_CORPUS)
        if name in {"audit","plan","run","resume","add-paper","import-external"}:
            sub.add_argument("--input", type=Path, required=name=="import-external")
        if name in {"plan","run","resume","add-paper","snapshot","benchmark"}:
            sub.add_argument("--seed", type=int, default=27)
            sub.add_argument("--config", type=Path, default=CONFIGS/"adaptive_parsing.json")
        if name in {"plan","run","resume","add-paper"}:
            sub.add_argument("--target-papers", type=bounded(5000,5), default=5)
            sub.add_argument("--max-downloads", type=bounded(500), default=0)
            sub.add_argument("--max-enhanced-pages", type=bounded(110), default=0)
            sub.add_argument("--parser-cache", type=Path)
            sub.add_argument("--parser-device", choices=DEVICES, default="cpu")
            permission = sub.add_mutually_exclusive_group()
            permission.add_argument("--offline", dest="online", action="store_false", default=False)
            permission.add_argument("--online", dest="online", action="store_true")
            sub.add_argument("--resume", action="store_true")
        if name in {"plan", "run", "resume"}:
            sub.add_argument("--corpus-tier", type=int, choices=TIERS)
            sub.add_argument("--selection", type=Path)
            sub.add_argument("--seed-snapshot", type=Path)
            sub.add_argument("--previous-quality", type=Path)
            sub.add_argument("--traffic-gib", type=bounded(20, 1), default=2)
            sub.add_argument("--metadata-only", action="store_true",
                             help="publish metadata and abstract evidence without the PDF baseline")
        if name in {"run", "resume"}:
            sub.add_argument("--allow-partial-baseline", action="store_true",
                             help="reuse verified PDFs in a recovered database when some fixed versions are missing")
        if name == "check":
            sub.add_argument("--parser-device", choices=DEVICES, default="cpu")
        if name in {"run","resume","add-paper","snapshot"}:
            sub.add_argument("--profile", choices=sorted(PROFILES), default="standard")
            sub.add_argument("--snapshot", default="corpus_pilot")
            sub.add_argument("--previous", type=Path)
            sub.add_argument("--approvals", type=Path)
            sub.add_argument("--condition-reviews", type=Path)
        if name == "add-paper":
            sub.add_argument("paper", help="exact arXiv ID, DOI, existing work_id, or local review item JSON")
        if name == "import-external":
            sub.add_argument("--authorized", action="store_true")
        if name == "benchmark":
            sub.add_argument("--scope", type=Path, required=True)
            sub.add_argument("--attempts", type=Path)
            sub.add_argument("--output", type=Path)
    return parser


def catalog(args):
    if not args.input:
        return []
    topic_config = read_json(TOPICS)["topics"]
    return [row if all(name in row for name in ("score", "relevance", "topic_scores")) else
            {**row, **score_record(row, topic_config)} for row in rows(args.input)]


def resolve_selector(value, scored, known):
    source = Path(value)
    if source.suffix.lower() == ".json" and source.is_file():
        value = read_json(source)["version_id"]
    cleaned = value.removeprefix("arXiv:").removeprefix("https://arxiv.org/abs/")
    exact = next((item for item in known+scored if item["version_id"] == cleaned),None)
    if exact:
        return exact
    matching = [item for item in (scored or known) if cleaned == item["arxiv_id"]
                or cleaned == work_id("arxiv",item["arxiv_id"])
                or (item.get("doi") and doi(cleaned) == doi(item["doi"]))]
    if len({item["arxiv_id"] for item in matching}) != 1:
        raise ValueError("Selector does not resolve uniquely to one known work; use its exact arXiv version")
    return matching[0]


def plan_campaign(args, scored):
    plan_file = args.root/"plan.json"
    saved = read_json(plan_file)["selection"] if plan_file.is_file() else None
    if args.command=="resume" or args.resume:
        if saved is None:
            raise FileNotFoundError("No saved plan to resume")
        return saved
    if getattr(args, "selection", None):
        selected = list(rows(args.selection))
        if not selected or any(not item.get("primary_topic") for item in selected):
            raise ValueError("An explicit stage selection must have a version and primary topic for each work")
        if len(selected) > args.target_papers:
            raise ValueError("Selection exceeds the explicitly requested target")
        return selected
    if args.command=="add-paper":
        if saved is None:
            raise FileNotFoundError("An existing campaign plan is required")
        with closing(sqlite3.connect((args.root/"literature.db").as_uri()+"?mode=ro",uri=True)) as db:
            known = [json.loads(row[0]) for row in db.execute(
                "SELECT metadata_json FROM paper_versions v JOIN papers p USING (arxiv_id) "
                "WHERE p.latest_version_no=v.version_no")]
            known += [json.loads(row[0]) for row in db.execute("SELECT metadata_json FROM paper_versions")]
        item = resolve_selector(args.paper,scored,known)
        key = item["version_id"]
        if key in {row["version_id"] for row in saved}:
            return saved
        if len(saved) >= 20:
            raise ValueError("This campaign already contains 20 planned PDF versions")
        scores = item.get("topic_scores") or {}
        return saved + [{"version_id":key,"primary_topic":max(scores,key=scores.get) if scores else "manual",
                         "reason":"explicit_selection"}]
    if args.target_papers > len(PAPERS) and not scored:
        raise ValueError("Supply the real scored candidate file to plan beyond the baseline")
    reserved = []
    if args.target_papers >= 10:
        core_qsv = [row for row in scored if row.get("relevance") == "CORE"
                    and row["topic_scores"].get("qsv",0) >= 3
                    and row["arxiv_id"] not in {v.split("v",1)[0] for v in PAPERS}]
        reserved = sorted(core_qsv,key=lambda row:(-row["topic_scores"]["qsv"],row["version_id"]))[:2]
    versions = tuple(row["version_id"] for row in reserved)
    selected = choose_papers(scored,read_json(CONFIGS/"corpus_topics.json")["topics"],
                            (*PAPERS,*versions),args.target_papers,args.seed)
    for row in selected:
        if row["version_id"] in versions:
            row.update(primary_topic="qsv",reason="qsv_core_coverage")
    return selected


def adopt_cache(campaign, known, plan):
    for item in plan:
        version = item["version_id"]
        try:
            _,_,checksum = read_paper(campaign,version)
        except (OSError,ValueError):
            continue
        for backend in ("pymupdf","docling","mineru"):
            for marker in (known/"processed/parsers"/backend/file_id(version)).glob("*/current.json"):
                hit = verified_run(marker.parent)
                if not hit or hit[1]["pdf_sha256"] != checksum:
                    continue
                folder, manifest = hit
                target = local_path(campaign, manifest["cache_path"])
                if target != folder and not target.exists() and not (target.parent/"current.json").exists():
                    copytree(folder, target)
                    if not verified_run(target.parent, target.name):
                        raise ValueError("Copied parser cache does not verify")
                    write_json(target.parent/"current.json", {"run":target.name})


def materialize(args, repo, plan, config, scheduler=None):
    reviews = list(rows(args.condition_reviews)) if args.condition_reviews else []
    bundle, quality, decisions = assess(args.root,plan,args.profile,config,scheduler=scheduler,
                                        approvals=read_approvals(args.approvals))
    versions = repo.versions(False)
    external = external_rows(args.root/"literature.db")
    packed = {**bundle,**build_evidence(versions,bundle,external,condition_reviews=reviews)}
    for condition in packed["theorem_conditions.jsonl"]:
        if condition["review_status"] == "pending":
            packed["review_queue.jsonl"].append(condition)
    quality.update({
        "independent_works":len(packed["works.jsonl"]),
        "versions":len(packed["versions.jsonl"]),
        "external_passages":len(external),
        "abstracts":sum(r["evidence_scope"]=="abstract" for r in packed["evidence.jsonl"]),
        "verified_theorem_conditions":sum(r["review_status"]=="verified" for r in packed["theorem_conditions.jsonl"]),
        "verified_equations":len(packed["equations.jsonl"]),
        "documented_pdf_licenses":sum(r["license_status"]=="documented" and r["provider"]=="arxiv_pdf"
                                     for r in packed["sources.jsonl"]),
    })
    identity = {"seed":args.seed,"profile":args.profile,"evidence_schema":SCHEMA_VERSION,"router":config,"plan":plan}
    name = args.snapshot
    if getattr(args, "corpus_tier", None):
        name = f"v028-partial-{quality['fulltext_with_admitted_content']}"
    destination, manifest = publish(args.root/"snapshots",name,{name:packed[name] for name in NAMES},
                                    quality,identity,previous=args.previous)
    write_json(args.root/"reports/routing_statistics.json",{"quality":quality,"decisions":decisions})
    return {"path":str(destination),"snapshot_id":manifest["snapshot_id"],"quality":quality}


def execute(args):
    args.root = args.root.resolve()
    if hasattr(args,"baseline"):
        args.baseline = args.baseline.resolve()
    name = args.command
    if name == "verify":
        return verify(args.snapshot.resolve())
    if name == "check":
        existing = next(parent for parent in (args.root,*args.root.parents) if parent.is_dir())
        registry = ParserRegistry()
        return {**resources(existing),
                "requested_parser_device":args.parser_device,
                "backends":{name:vars(registry.get(name).info(args.parser_device))
                            for name in ("pymupdf","docling","mineru")}}
    if name == "benchmark":
        from .adaptive_benchmark import compare_scope
        if args.dry_run:
            return {"scope":read_json(args.scope),"root":str(args.root),"mode":"dry_run"}
        result = compare_scope(args.root,read_json(args.scope),read_json(args.config),
                               read_json(args.attempts) if args.attempts else [])
        if args.output:
            write_json(args.output,result)
        return result
    if name == "audit":
        scored = catalog(args)
        return {"works":len({row["arxiv_id"] for row in scored}),"version_rows":len(scored),
                "baseline_exists":(args.baseline/"literature.db").is_file(),
                "with_doi":sum(bool(row.get("doi")) for row in scored)}
    if name == "status":
        path = args.root/"tasks.db"
        if not path.is_file():
            return {"status":"unavailable","reason":"no task ledger"}
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
            return {"tasks":dict(db.execute("SELECT status,count(*) FROM tasks GROUP BY status")),
                    "budget":dict(db.execute("SELECT name,used FROM budget"))}
    if name == "import-external" and args.dry_run:
        return import_passages(None,args.input,authorized=args.authorized,dry_run=True)
    if name == "snapshot" and args.dry_run:
        return {"status":"dry_run","plan":read_json(args.root/"plan.json")["selection"]}
    if name in {"import-external","snapshot"}:
        database = args.root/"literature.db"
        if not database.is_file():
            raise FileNotFoundError("Initialize the separate campaign first")
        with corpus_lock(args.root/".campaign-lock"), Repository(database) as repo:
            if name == "import-external":
                return import_passages(repo,args.input,authorized=args.authorized)
            return materialize(args,repo,read_json(args.root/"plan.json")["selection"],read_json(args.config))

    mode_file = args.root/"plan.json"
    saved_mode = read_json(mode_file).get("metadata_only", False) if mode_file.is_file() else None
    requested_mode = getattr(args, "metadata_only", False)
    metadata_only = saved_mode if saved_mode is not None else requested_mode
    if requested_mode and saved_mode is False:
        raise ValueError("Use a fresh campaign root for metadata-only mode")
    if metadata_only:
        if args.online or args.max_downloads or args.max_enhanced_pages or args.parser_cache:
            raise ValueError("Metadata-only mode requires offline execution without parser or download budgets")
        if saved_mode is None and (args.root/"literature.db").exists():
            raise ValueError("Use a fresh campaign root for metadata-only mode")
        if saved_mode is None and not args.input:
            raise ValueError("Metadata-only mode requires --input")
    scored = catalog(args)
    plan = plan_campaign(args,scored)
    tier = getattr(args, "corpus_tier", None)
    if not tier:
        if args.max_downloads > 15 or (name != "plan" and (args.target_papers > 20 or len(plan) > 20)):
            raise ValueError("Legacy execution supports 20 planned works and 15 new PDF attempts")
        if getattr(args, "selection", None) or getattr(args, "seed_snapshot", None) or getattr(args, "traffic_gib", 2) != 2:
            raise ValueError("Explicit campaign selection, seeds and traffic require a corpus tier")
    else:
        if metadata_only:
            raise ValueError("A fulltext campaign cannot use metadata-only mode")
        if args.target_papers != tier:
            raise ValueError("Match --target-papers to the explicit --corpus-tier")
        if not args.selection and not (name == "resume" or args.resume):
            raise ValueError("Supply the reviewed candidate selection file")
        seed_versions = validate_campaign(args, plan)
    if name == "plan" or args.dry_run:
        return {"status":"planned","selection":plan,"online":args.online,"max_downloads":args.max_downloads,
                "target":args.target_papers,"candidate_shortfall":max(0,args.target_papers-len(plan)),
                "authorized_execution_cap":tier or 20}
    if args.baseline.is_relative_to(args.root) or (
        args.root.is_relative_to(args.baseline) and args.root != args.baseline/"campaign-v027"
    ):
        raise ValueError("Campaign must use a dedicated output root")
    if args.online:
        probe = resources(next(parent for parent in (args.root,*args.root.parents) if parent.is_dir()))
        if probe["free_disk_bytes"] < 20*GIB:
            raise RuntimeError("Online pilot requires 20 GiB free before making any request")
    input_versions = args.input
    with corpus_lock(args.root/".campaign-lock"):
        if mode_file.is_file() and read_json(mode_file).get("metadata_only", False) != metadata_only:
            raise ValueError("Campaign mode changed before execution")
        if not metadata_only:
            initialize_campaign(args.root, args.baseline, allow_partial=getattr(args, "allow_partial_baseline", False))
            if tier:
                copy_seed_pdfs(args.root, args.baseline, seed_versions)
                adopt_cache(args.root, args.baseline, plan)
        else:
            write_json(mode_file, {"selection": plan, "seed": args.seed, "metadata_only": True})
        database = args.root/"literature.db"
        with Repository(database) as repo, TaskQueue(args.root/"tasks.db") as queue:
            if input_versions:
                run_id = repo.start_run("scale-import",{})
                stats = repo.ingest(input_versions,run_id)
                repo.finish_run(run_id,"success",stats)
            elif metadata_only and not repo.db.execute(
                "SELECT 1 FROM ingestion_runs WHERE command='scale-import' AND status='success' LIMIT 1"
            ).fetchone():
                raise ValueError("Metadata import did not finish. Resume with the original --input.")
            if args.parser_cache:
                adopt_cache(args.root,args.parser_cache.resolve(),plan)
            config = read_json(args.config)
            opts = ParseOptions(timeout=180,threads=2,device=args.parser_device)
            connection = httpx.Client(timeout=httpx.Timeout(30,connect=8), headers={
                "User-Agent":f"QResearch-Agent/{'0.2.8' if tier else '0.2.7'} (scientific corpus)",
                "Accept-Encoding":"identity",
            }) if args.online and args.max_downloads else nullcontext(None)
            with connection as client:
                if not metadata_only:
                    write_json(mode_file, {"selection": plan, "seed": args.seed, "metadata_only": False})
                scheduler = Scheduler(args.root,repo,queue,ParserRegistry(),opts,config,
                                      max_downloads=args.max_downloads,traffic=getattr(args,"traffic_gib",2)*GIB,
                                      max_enhanced_pages=args.max_enhanced_pages,max_retries=1,
                                      offline=client is None,client=client, harvesting=bool(tier))
                versions = scheduler.queue_base(plan)
                try:
                    scheduler.download(versions)
                    scheduler.parse_fast()
                    parts = materialize(args,repo,plan,config,scheduler)
                except BaseException:
                    repo.finish_run(scheduler.run_id,"interrupted",dict(scheduler.stats))
                    raise
                repo.finish_run(scheduler.run_id,"success",dict(scheduler.stats))
            ops = {"tasks":queue.counts(),"failures":queue.failures(),"operations":dict(scheduler.stats),
                   "unavailable":scheduler.unavailable,"pdf_payload_bytes":queue.used("pdf_payload_bytes")}
            write_json(args.root/"reports/latest_run.json",ops)
            return {**parts,**ops}


def main(argv=None):
    args = build_cli().parse_args(argv)
    pymupdf.set_messages(stream=sys.stderr)
    try:
        print(json.dumps(execute(args),ensure_ascii=False,indent=2))
    except (OSError, ValueError, KeyError, sqlite3.Error, RuntimeError) as exc:
        print(f"{type(exc).__name__}: {exc}",file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
