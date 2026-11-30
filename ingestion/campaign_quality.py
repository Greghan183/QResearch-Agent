"""Select and audit bounded QuantumCorpus stages using the existing campaign assets."""

import argparse
from collections import Counter
import json
from pathlib import Path
from shutil import copy2, disk_usage
import sys

from .batch_collector import SEEDS, TOPICS, choose_papers, normalize
from .corpus_snapshot import verify
from .evidence import doi
from .models import split_version
from .parser_runner import read_json, read_paper, write_json
from .parsers.schema import fingerprint
from .scheduler import rows
from .storage import digest, local_path, write_jsonl

TIERS = (100, 300, 500)
QUOTAS = {"stabilizer": 70, "surface": 60, "qldpc": 50, "decoding": 50, "fault_tolerance": 50,
          "qec_experiment": 40, "qsv": 30, "state_verification": 50, "fidelity": 30,
          "bosonic": 30, "measurement": 40}
MIN_COVERAGE = .65


def qsv_scope(row):
    scores = row.get("topic_scores", {})
    matches = row.get("matches", {}).get("qsv", {})
    direct = scores.get("qsv", 0) >= 3
    qec = max((scores.get(k, 0) for k in ("stabilizer", "surface", "qldpc", "decoding", "fault_tolerance")), default=0)
    if direct and qec >= 3:
        return "QEC_QSV_INTERSECTION"
    if direct and (matches.get("title") or matches.get("contribution")):
        return "QSV_CORE"
    if scores.get("state_verification", 0) >= 3:
        return "STATE_VERIFICATION"
    if direct or any(scores.get(k, 0) >= 3 for k in ("fidelity", "measurement")):
        return "VERIFICATION_ADJACENT"
    return None


def select_stage(scored, previous, target, seed=28):
    fixed = {r["version_id"]: r for r in previous}
    fixed_base = {split_version(k)[0] for k in fixed}
    doi_seen, title_seen, versions = set(), set(), {}
    for row in sorted(scored, key=lambda r: (r["version_id"] not in fixed, -r["score"], r["version_id"])):
        base, _ = split_version(row["version_id"])
        if base in versions or (base in fixed_base and row["version_id"] not in fixed):
            continue
        normalized = doi(row.get("doi"))
        title = normalize(row.get("title")).strip()
        if row["version_id"] not in fixed and ((normalized and normalized in doi_seen) or (title and title in title_seen)):
            continue
        if normalized:
            doi_seen.add(normalized)
        if title:
            title_seen.add(title)
        versions[base] = row
    direct = sorted((r for r in versions.values() if r["arxiv_id"] not in fixed_base
                     and qsv_scope(r) in {"QSV_CORE", "QEC_QSV_INTERSECTION"}),
                    key=lambda r: (-r["topic_scores"].get("qsv", 0), -r["score"], r["version_id"]))
    reserved = [r["version_id"] for r in direct[:max(0, round(target*QUOTAS["qsv"]/500)-sum(
        row["primary_topic"]=="qsv" for row in fixed.values()))]]
    settings = [{**r, "quota": QUOTAS[r["id"]]/5} for r in read_json(TOPICS)["topics"]]
    proposed = choose_papers(list(versions.values()), settings, (*fixed, *reserved), target, seed)
    for row in proposed:
        candidate = versions.get(split_version(row["version_id"])[0], {})
        old = fixed.get(row["version_id"])
        if old:
            row.update(primary_topic=old["primary_topic"], reason="frozen_verified_pdf")
        elif row["version_id"] in reserved:
            row.update(primary_topic="qsv", reason="qsv_direct_title_or_contribution")
        scope = qsv_scope(candidate)
        row.update({"qsv_scope": scope, "tags": sorted(candidate.get("topics", [])), "candidate_title": candidate.get("title"),
                    "tier": "A" if scope in {"QSV_CORE", "QEC_QSV_INTERSECTION"} or candidate.get("arxiv_id") in SEEDS
                    else "B" if candidate.get("relevance") == "CORE" else "C"})
    return proposed


def assess_snapshot(path, corpus):
    manifest = verify(path)
    versions = {r["version_id"]: r for r in rows(path/"versions.jsonl")}
    works = {r["work_id"]: r for r in rows(path/"works.jsonl")}
    documents = {}
    for record in rows(path/"documents.jsonl"):
        if record.get("quality_status") in {"accepted", "accepted_with_warning"}:
            documents.setdefault(record["version_id"], set()).add(record["page_number"])
    occupied = set()
    outcomes = []
    seen_hashes = set()
    for paper in rows(path/"paper_manifest.jsonl"):
        version = paper["version_id"]
        version_row = versions.get(version, {})
        work_id = version_row.get("work_id")
        work = works.get(work_id, {})
        identifiers = {("base", paper["paper_id"]), ("work", work_id)}
        if work.get("normalized_doi"):
            identifiers.add(("doi", work["normalized_doi"]))
        if work.get("title"):
            identifiers.add(("title", normalize(work["title"]).strip()))
        flags = []
        digest_value = None
        try:
            _, _, digest_value = read_paper(corpus, version)
        except (OSError, ValueError):
            flags.append("unavailable_or_invalid_pdf")
        page_count = paper["pdf_pages"]
        accepted = documents.get(version, set())
        if not (work_id and digest_value and digest_value == paper["pdf_sha256"] == version_row.get("pdf_sha256")):
            flags.append("source_version_hash")
        if occupied & identifiers or digest_value in seen_hashes:
            flags.append("duplicate_work")
        if sorted(paper["processed_pages"]) != list(range(1, page_count+1)):
            flags.append("missing_physical_pages")
        if (len(accepted) != paper["admitted_pages"] or len(accepted) < 2 or not page_count
                or len(accepted)/page_count < MIN_COVERAGE or not accepted <= set(paper["processed_pages"])):
            flags.append("insufficient_body")
        elif max(accepted) - min(accepted) + 1 < max(2, page_count//2):
            flags.append("body_concentrated_on_one_section")
        if not flags:
            occupied.update(identifiers)
            seen_hashes.add(digest_value)
        outcomes.append({"version_id":version, "work_id":work_id, "pdf_sha256":digest_value,
                         "pdf_pages":page_count, "admitted_pages":len(accepted), "flags":flags,
                         "status":"admitted" if not flags else "needs_review",
                         "primary_topic":paper["primary_topic"], "license":paper["license"],
                         "source_url":paper["source_url"]})
    limits = read_json(path/"quality_report.json")
    admissible = [r for r in outcomes if r["status"]=="admitted"]
    return {"snapshot_id": manifest["snapshot_id"], "snapshot_path":str(path.resolve()),
            "corpus_path":str(corpus.resolve()), "admitted_works":len(admissible),
            "verified_pdf_records":sum(r["pdf_sha256"] is not None for r in outcomes),
            "works_in_metadata":len(works), "raw_pages":limits["pdf_pages"], "admitted_pages":limits["admitted_documents"],
            "verified_equations":limits["verified_equations"], "human_quality_gate":"pending",
            "strict_math_quality_gate":"pending",
            "topic_counts":dict(Counter(r["primary_topic"] for r in admissible)), "papers":outcomes}


def validate_campaign(args, selection):
    if not any(part == "campaign-v028" for part in args.root.parts) or not args.seed_snapshot:
        raise ValueError("Use a distinct campaign-v028 subdirectory and a verified seed snapshot")
    seed = args.seed_snapshot.resolve()
    if (not seed.is_relative_to(args.baseline) or seed.is_relative_to(args.root)
            or args.root.is_relative_to(seed)):
        raise ValueError("Seed snapshot must belong to the read-only baseline corpus")
    review = assess_snapshot(seed, args.baseline)
    previous = {r["version_id"] for r in rows(seed/"paper_manifest.jsonl")}
    selected = {item["version_id"] for item in selection}
    if (len(selection) > args.corpus_tier or not previous <= selected or
            len({split_version(v)[0] for v in selected}) != len(selection)):
        raise ValueError("The selection must keep existing works and respect the stage limit")
    if args.max_downloads > args.corpus_tier-len(previous)+5:
        raise ValueError("Download budget exceeds available new works plus five retry slots")
    if args.corpus_tier > 100:
        threshold = 100 if args.corpus_tier == 300 else 300
        if not args.previous_quality:
            raise ValueError("The previous batch needs a matching recorded human quality review")
        decision = read_json(args.previous_quality)
        if (review["admitted_works"] < threshold or decision.get("snapshot_id") != review["snapshot_id"]
                or decision.get("quality_sha256") != fingerprint(review) or decision.get("decision") != "passed"
                or not str(decision.get("reviewer", "")).strip()):
            raise ValueError(f"A reviewed seed snapshot with at least {threshold} admissible works is required")
    if args.online:
        root = next(p for p in (args.root, *args.root.parents) if p.is_dir())
        # Allow for the full PDF cap and a 2x working/cache expansion per new slot.
        disk_floor = 20*1024**3 + max(0, args.corpus_tier-len(previous))*3*64*1024**2
        if disk_usage(root).free < disk_floor:
            raise RuntimeError(f"Campaign requires {disk_floor} free bytes")
    return previous


def copy_seed_pdfs(destination, source, versions):
    for version in sorted(versions):
        _, original, expected = read_paper(source, version)
        target = local_path(destination, original.relative_to(source))
        if target.is_file() and digest(target)[0] == expected:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(original, target)
        if digest(target)[0] != expected:
            raise ValueError(f"Seed PDF copy is corrupt: {version}")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    planner = sub.add_parser("select")
    planner.add_argument("--input", type=Path, required=True)
    planner.add_argument("--previous", type=Path, required=True)
    planner.add_argument("--target", type=int, choices=TIERS, required=True)
    planner.add_argument("--exclude-version", action="append", default=[],
                         help="exclude a failed preprint work and all of its versions from replacement planning")
    planner.add_argument("--output-dir", type=Path, required=True)
    auditor = sub.add_parser("audit")
    auditor.add_argument("--snapshot", type=Path, required=True)
    auditor.add_argument("--corpus", type=Path, required=True)
    auditor.add_argument("--output-dir", type=Path, required=True)
    args = cli.parse_args(argv)
    try:
        root = args.output_dir.resolve()
        if "campaign-v028" not in root.parts:
            raise ValueError("Use a V0.2.8 campaign output directory")
        if args.command == "select":
            prior = verify(args.previous)
            source_rows = list(rows(args.input))
            admitted = list(rows(args.previous/"paper_manifest.jsonl"))
            excluded = {split_version(v)[0] for v in args.exclude_version}
            if excluded & {split_version(r["version_id"])[0] for r in admitted}:
                raise ValueError("Replacement planning must preserve the previous full texts")
            scored = [r for r in source_rows if r["arxiv_id"] not in excluded]
            selected = select_stage(scored, admitted, args.target)
            counts = dict(Counter(r["primary_topic"] for r in selected))
            output = {"target":args.target, "seed_snapshot_id":prior["snapshot_id"], "selection_count":len(selected),
                      "source_metadata_rows":len(source_rows), "source_metadata_sha256":digest(args.input)[0],
                      "excluded_works":sorted(excluded),
                      "topic_counts":counts, "qsv_scopes":dict(Counter(r["qsv_scope"] or "OTHER" for r in selected)),
                      "quota_plan_500":QUOTAS, "topic_shortfall":{k:max(0, round(v*args.target/500)-counts.get(k, 0))
                                                                 for k,v in QUOTAS.items()}}
            write_jsonl(root/"corpus_selection.jsonl", selected)
            write_json(root/"topic_coverage.json", output)
        else:
            output = assess_snapshot(args.snapshot, args.corpus)
            write_json(root/"corpus_quality_report.json", output)
            write_json(root/"corpus_manifest.json", verify(args.snapshot))
        print(json.dumps({k:v for k,v in output.items() if k != "papers"}, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
