"""Generate, review, and verify local evidence-grounded QA datasets."""

import argparse
from collections import Counter
from math import sqrt
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import time
from uuid import uuid4

from jsonschema import ValidationError

from ingestion.campaign_quality import assess_snapshot
from ingestion.models import json_text
from ingestion.parser_runner import read_json, write_json
from ingestion.parsers.schema import fingerprint
from ingestion.repository import corpus_lock
from ingestion.scheduler import rows
from ingestion.storage import digest, local_path, write_jsonl
from ingestion.task_queue import TaskQueue
from llm_client import ModelError, OllamaClient

from .evidence_selector import allocate, read_baselines, select
from .quality import (DRAFT, FINAL, INDEXED_DRAFT, INDEXED_PROMPT, LEGACY_PROMPT, OUTCOMES, PROMPT_VERSION, SCREEN,
                      SINGLE_CLAIM_DRAFT, TYPES, attach, bind_quotes, concise_draft, concise_messages, deduplicate,
                      draft_messages, indexed_draft_messages, parse_response, principal_claim, quote_choices, screen_messages, validate)
from jsonschema import Draft202012Validator

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT/"local-runs/campaign-v0291/qa"
STAGES = {100: None, 1000: (100, 100), 3000: (1000, 300), 5000: (3000, 500)}
ARTIFACTS = ("candidates.jsonl", "accepted.jsonl", "rejected.jsonl", "review_queue.jsonl",
             "qa_review_samples.jsonl", "human_reviews.jsonl", "split_manifest.json",
             "qa_generation_report.json", "qa_validation_report.json", "qa_deduplication_report.json",
             "failed_items.jsonl", "dataset_card.md")


class BudgetExceeded(RuntimeError):
    pass


def bounded(low, high):
    def number(text):
        value = int(text)
        if not low <= value <= high:
            raise argparse.ArgumentTypeError(f"expected {low}–{high}")
        return value
    return number


def build_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "plan", "run", "resume", "status", "review-export", "review-import", "export", "verify"):
        sub = commands.add_parser(name)
        sub.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT)
        if name in {"plan", "run"}:
            sub.add_argument("--snapshot", type=Path, required=True)
            sub.add_argument("--baseline", action="append", type=Path)
            sub.add_argument("--target-qa", type=bounded(1, 5000), default=100)
            sub.add_argument("--batch-size", type=bounded(1, 100), default=10)
            sub.add_argument("--question-type", choices=TYPES)
            sub.add_argument("--prompt-version", choices=(LEGACY_PROMPT, INDEXED_PROMPT, PROMPT_VERSION), default=PROMPT_VERSION)
            sub.add_argument("--seed", type=bounded(0, 2147483647), default=28)
            sub.add_argument("--max-attempts", type=bounded(1, 3), default=2)
            sub.add_argument("--max-calls", type=bounded(1, 50000), default=330)
            sub.add_argument("--max-tokens", type=bounded(4096, 500000000), default=1550000)
            sub.add_argument("--previous-qa", type=Path)
            sub.add_argument("--corpus-quality", type=Path)
            sub.add_argument("--dry-run", action="store_true")
        if name in {"check", "plan", "run"}:
            sub.add_argument("--model", default="qwen3.5:9b")
            sub.add_argument("--timeout", type=bounded(1, 300), default=90)
        if name in {"check", "plan", "run", "resume"}:
            sub.add_argument("--offline", action="store_true", help="disallow local inference and use stored results")
        if name == "review-import":
            sub.add_argument("--input", required=True, type=Path)
        if name == "verify":
            sub.add_argument("--dataset", type=Path)
    return parser


def setup(args):
    paths = [p.resolve() for p in (args.baseline or [PROJECT/"data/baseline_qa.json"])]
    protected, provenance = read_baselines(paths)
    snapshot, evidence, splits, counts = select(args.snapshot.resolve(), protected, args.seed)
    if args.prompt_version == PROMPT_VERSION and args.question_type in {
            "comparison", "abstention", "false_premise", "mathematical_formula", "theorem_condition"}:
        args.prompt_version = INDEXED_PROMPT
    if args.prompt_version == PROMPT_VERSION:
        evidence = [r for r in evidence if r["kind"] not in {"mathematical_formula", "theorem_condition"}
                    and principal_claim(r)]
    if args.prompt_version == INDEXED_PROMPT:
        evidence = [r for r in evidence if (quote_choices(r["text"]) or (
                    r["kind"] == "mathematical_formula" and 10 <= len(r["text"]) <= 230)) and not any(
                    line.lstrip().startswith("[") and "]." in line for line in r["text"].splitlines())]
    selected_type = None if args.question_type in {"comparison", "abstention", "false_premise"} else args.question_type
    from .admission import body_fragments, policy_index
    admission_index = policy_index(args.snapshot.resolve())
    evidence = [part for ref in evidence for part in body_fragments(admission_index,ref)]
    if args.prompt_version==PROMPT_VERSION:
        evidence=[ref for ref in evidence if principal_claim(ref)]
    queue = allocate(evidence, args.seed, selected_type)
    # Use distinct paperwork per task. Cross-paper work requires two actual references.
    if args.question_type == "mathematical_formula":
        links = {r["equation_evidence_id"]: r["condition_evidence_ids"] for r in rows(
                 args.snapshot/"claims.jsonl") if r["review_status"] == "verified"}
        conditions = {r["evidence_id"]: r for r in evidence if r["kind"] == "theorem_condition"}
        bundles = []
        for group in queue:
            equation = group[0]
            attached = links.get(equation["evidence_id"])
            if attached and len(attached) == 1 and attached[0] in conditions:
                condition = conditions[attached[0]]
                if condition["version_id"] == equation["version_id"]:
                    bundles.append([equation, condition])
        queue = bundles
    if args.question_type == "comparison":
        paired = []
        for i, a in enumerate(queue):
            for b in queue[i+1:]:
                if a[0]["work_id"] != b[0]["work_id"] and a[0]["topic"] == b[0]["topic"]:
                    paired.append(a + b)
                    break
        queue = paired
    settings = {k: getattr(args, k) for k in ("target_qa", "seed", "max_attempts", "max_calls",
                "max_tokens", "batch_size", "model", "timeout", "question_type")}
    settings.update({"context": 4096, "draft_tokens": {PROMPT_VERSION: 180, INDEXED_PROMPT: 320}.get(args.prompt_version, 600), "screen_tokens": 180})
    config = {
        "snapshot_path": str(args.snapshot.resolve()), "snapshot_id": snapshot,
        "protected": provenance, "evidence_counts": counts, "split_manifest": splits,
        "prompt_version": args.prompt_version, "settings": settings,
    }
    cap = min(len(queue), (3 if args.prompt_version == PROMPT_VERSION else 2)*args.target_qa, args.max_calls)
    return config, queue[:cap], protected


def stage_gate(args, config):
    target = args.target_qa
    if target <= 100:
        return
    if target not in STAGES:
        raise ValueError("Targets above 100 must use 1000, 3000, or 5000")
    if not args.previous_qa or not args.corpus_quality:
        raise ValueError("Pass the verified previous QA dataset and its reviewed corpus quality gate")
    previous, corpus_target = STAGES[target]
    qa = verify_dataset(args.previous_qa.resolve())
    from .admission import POLICY
    if (qa.get("admission_policy")!=POLICY or qa["accepted_count"]<previous
            or qa["quality_gate"].get("status")!="passed"):
        raise ValueError("Previous QA dataset and a passing human review gate are required")
    decision = read_json(args.corpus_quality)
    snapshot = Path(config["snapshot_path"])
    corpus_root = next((p.parent for p in snapshot.parents if p.name == "snapshots"), None)
    if corpus_root is None:
        raise ValueError("The reviewed corpus path must be available from its standard snapshot directory")
    corpus = assess_snapshot(snapshot, corpus_root)
    if (corpus["admitted_works"] < corpus_target or decision.get("snapshot_id") != config["snapshot_id"]
            or decision.get("quality_sha256") != fingerprint(corpus) or decision.get("decision") != "passed"
            or not str(decision.get("reviewer", "")).strip()):
        raise ValueError("A matching and reviewed corpus batch is required")
    config["previous_qa"] = {"path": str(args.previous_qa.resolve()), "dataset_id": qa["dataset_id"]}


def budget(queue, settings, maximum_tokens, *, reserve_extra=None):
    charges = {"qa_calls_reserved": (1, settings["max_calls"]),
               "qa_token_ceiling_reserved": (maximum_tokens, settings["max_tokens"])}
    with queue.transaction():
        if reserve_extra is not None:
            reserve_extra()
        for name, (amount, maximum) in charges.items():
            if queue.used(name) + amount > maximum:
                raise BudgetExceeded(name)
        for name, (amount, _) in charges.items():
            queue.db.execute("INSERT INTO budget(name,used) VALUES(?,?) "
                             "ON CONFLICT(name) DO UPDATE SET used=used+excluded.used", (name, amount))


def request_binding(item, name, messages, schema, tokens):
    return fingerprint([item["input_hash"], item["config_hash"], name, messages, schema, tokens])


def request(root, queue, settings, client, item, name, messages, schema, tokens, *, reserve_extra=None):
    binding = request_binding(item, name, messages, schema, tokens)
    directory = root/"raw"/item["task_id"][:24]
    saved = directory/(name + ".json")
    if saved.is_file():
        if reserve_extra is not None:
            raise BudgetExceeded("Concurrent or unbound receipt")
        result = read_json(saved)
        if result["request_sha256"] != binding or result["response_sha256"] != fingerprint(result["response"]):
            raise ValueError("Stored response failed integrity validation")
        return result["response"]
    if not client:
        raise BudgetExceeded("offline_missing_response")
    budget(queue, settings, settings["context"] + tokens, reserve_extra=reserve_extra)
    attempt_start = time.perf_counter()
    try:
        raw = client.structured(messages, schema, seed=settings["seed"], context=settings["context"], output_tokens=tokens)
    except ModelError as exc:
        write_json(directory/f"{name}.error.{item['attempts']}.json", {
            "error": str(exc), "elapsed_seconds": time.perf_counter()-attempt_start, "request_sha256": binding,
        })
        raise
    write_json(saved, {"request_sha256": binding, "response_sha256": fingerprint(raw), "response": raw})
    return raw


def process(root, queue, config, client, item, idx, refs, protected, index=None):
    from .admission import admission_preflight

    if index:
        preflight = admission_preflight(index, {}, refs)
        if preflight:
            queue.finish(item, "NEEDS_REVIEW", result={"flags":sorted(preflight),"stage":"evidence"},
                         error_type="EvidenceAdmissionGate")
            return
    settings, ident = config["settings"], config["model_identity"]
    indexed = config["prompt_version"] == INDEXED_PROMPT
    concise = config["prompt_version"] == PROMPT_VERSION
    stage = "draft"
    try:
        schema = SINGLE_CLAIM_DRAFT if concise else INDEXED_DRAFT if indexed else DRAFT
        if concise:
            messages = concise_messages(refs[0])
        elif indexed:
            messages = indexed_draft_messages(refs, settings["question_type"])
        else:
            messages = draft_messages(refs)
        raw = request(root, queue, settings, client, item, stage, messages, schema, settings["draft_tokens"])
        if raw["model"] != ident["model"]:
            raise ValueError("Response model did not match the pinned local model")
        draft = parse_response(raw, schema)
        if indexed:
            draft = bind_quotes(draft, refs)
        elif concise:
            draft = concise_draft(draft, refs[0])
        flags = validate(draft, refs, protected)
        if settings["question_type"] and draft["question_type"] != settings["question_type"]:
            flags.append("question_type_mismatch")
        if flags:
            queue.finish(item, "NEEDS_REVIEW", result={"draft": draft, "flags": flags, "stage": stage},
                         error_type="DeterministicGate")
            return
        stage = "screen"
        result = attach(draft, refs, config["snapshot_id"], {**ident, "prompt_version": config["prompt_version"]},
                        item["config_hash"], idx)
        if index:
            from .validation_fix import verify_generated
            gate=verify_generated(root,queue,settings,client,item,draft,refs,index,ident["model"])
            if gate["status"]!="admitted":
                queue.finish(item,"NEEDS_REVIEW",result={"draft":draft,"flags":gate["reasons"],"stage":stage},
                             error_type="EvidenceAdmissionGate")
                return
            result["admission"]=gate
            screening={}
        else:
            raw=request(root,queue,settings,client,item,stage,screen_messages(draft,refs,concise=concise),
                        SCREEN,settings["screen_tokens"])
            if raw["model"]!=ident["model"]:
                raise ValueError("Screening response model mismatch")
            screening=parse_response(raw,SCREEN)
            flags=[k for k,v in screening.items() if v is False]
            if flags:
                queue.finish(item,"NEEDS_REVIEW",result={"draft":draft,"flags":flags,"screen":screening,"stage":stage},
                             error_type="SemanticGate")
                return
        queue.finish(item,"SUCCEEDED",result={"qa":result,"screen":screening,"verified_artifact":fingerprint(result)})
    except BudgetExceeded as exc:
        queue.defer(item, str(exc))
        raise
    except ModelError as exc:
        queue.finish(item, "RETRYABLE_FAILED", error_type="ModelRequestError", error_message=str(exc))
    except (ValidationError, ValueError, KeyError) as exc:
        queue.finish(item, "NEEDS_REVIEW", error_type="InvalidStructuredResponse",
                     error_message=f"{stage}: {type(exc).__name__}")


def frozen(root, *, fixed_inputs=None):
    config = read_json(root/"plan.json")
    specs = list(rows(root/"task_inputs.jsonl"))
    if fingerprint(specs) != config["inputs_sha256"] or config["prompt_version"] not in {LEGACY_PROMPT, INDEXED_PROMPT, PROMPT_VERSION}:
        raise ValueError("Stored plan inputs or prompt revision changed")
    protected, provenance = read_baselines([Path(row["file"]) for row in config["protected"]])
    if provenance != config["protected"]:
        raise ValueError("Protected evaluation data changed; start a new campaign")
    if fixed_inputs is not None:
        if specs != fixed_inputs:
            raise ValueError("Frozen fixed task evidence changed")
        return config, specs, protected
    snapshot, eligible, _, _ = select(Path(config["snapshot_path"]), protected, config["settings"]["seed"])
    from .admission import body_fragments, policy_index
    index=policy_index(Path(config["snapshot_path"]).resolve())
    lookups = {fingerprint(r) for r in eligible}
    lookups.update(fingerprint(part) for ref in eligible for part in body_fragments(index,ref))
    if snapshot != config["snapshot_id"] or any(fingerprint(r) not in lookups for group in specs for r in group):
        raise ValueError("Snapshot or frozen evidence inputs changed")
    return config, specs, protected


def queue_tasks(queue, config, specs):
    identity = fingerprint([config["settings"]["seed"], config["settings"]["context"],
        config["settings"]["draft_tokens"], config["settings"]["screen_tokens"], config["settings"]["question_type"],
        config["model_identity"], config["prompt_version"], config["protected"], config["split_manifest"]["seed"],
        {PROMPT_VERSION:SINGLE_CLAIM_DRAFT, INDEXED_PROMPT:INDEXED_DRAFT}.get(config["prompt_version"], DRAFT), SCREEN])
    if "snapshot_path" in config:
        from .admission import POLICY
        identity=fingerprint([identity,POLICY])
    return [queue.add("GENERATE_GROUNDED_QA", fingerprint([config["snapshot_id"], idx, refs]), identity,
                      max_attempts=config["settings"]["max_attempts"], priority=len(specs)-idx)
            for idx, refs in enumerate(specs)]


def raw_metrics(root):
    totals = Counter()
    for file in root.glob("raw/*/*.json"):
        record = read_json(file)
        if "response" not in record:
            totals["request_errors"] += 1
            totals["attempt_elapsed_seconds"] += record.get("elapsed_seconds", 0)
            continue
        raw = record["response"]
        if record["response_sha256"] != fingerprint(raw):
            raise ValueError(f"Raw response has been modified: {file.name}")
        totals[file.stem + "_responses"] += 1
        totals["elapsed_seconds"] += raw.get("elapsed_seconds", 0)
        for field in ("input_tokens", "output_tokens"):
            if type(raw.get(field)) is int:
                totals[field] += raw[field]
            else:
                totals["responses_missing_" + field] += 1
    return dict(totals)


def ledger_results(root):
    with closing(sqlite3.connect((root/"tasks.db").as_uri()+"?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        result = [dict(row) for row in db.execute(
            """SELECT task_id, status, attempts, result_json, error_type, error_message
            FROM tasks WHERE task_type='GENERATE_GROUNDED_QA' ORDER BY priority DESC, task_id""")]
    valid, rejected, failures = [], [], []
    for row in result:
        payload = json.loads(row.pop("result_json") or "{}")
        if row["status"] == "SUCCEEDED":
            if fingerprint(payload["qa"]) != payload["verified_artifact"]:
                raise ValueError("Stored QA result failed verification")
            valid.append(payload["qa"])
        elif payload or row["error_type"]:
            failure = {**row, **payload}
            rejected.append(failure)
            failures.append({k: v for k, v in row.items() if k != "attempts"} | {"attempts": row["attempts"]})
    return valid, rejected, failures, dict(Counter(r["status"] for r in result))


def review_binding(row):
    return fingerprint({**row, "human_review_status": "pending"})


def read_reviews(path, by_id):
    reviews = {}
    if not path.is_file():
        return reviews
    for row in rows(path):
        key = row.get("qa_id")
        if key not in by_id or row.get("binding_sha256") != review_binding(by_id[key]):
            raise ValueError(f"Review {key} no longer binds to the current QA")
        if (row.get("decision") not in OUTCOMES or not str(row.get("reviewer", "")).strip()
                or type(row.get("evidence_supported")) is not bool or key in reviews):
            raise ValueError(f"Invalid or duplicate human review for {key}")
        reviews[key] = row
    return reviews


def proportion(success, total):
    if not total:
        return {"status": "pending", "n": 0, "rate": None, "wilson_95": None}
    z_sq = 1.959964**2
    estimate = success / total
    center = (estimate + z_sq/(2*total))/(1+z_sq/total)
    radius = sqrt(z_sq*(estimate*(1-estimate)/total+z_sq/(4*total**2)))/(1+z_sq/total)
    return {"status": "observed", "n": total, "rate": estimate,
            "wilson_95": [max(0, center-radius), min(1, center+radius)]}


def stratify_review(rows, limit):
    buckets = {}
    for row in sorted(rows, key=lambda r:r["qa_id"]):
        key = (row["topic"], row["question_type"], row["difficulty"], row["source_work_ids"][0])
        buckets.setdefault(key, []).append(row)
    ordered = []
    while buckets and len(ordered) < limit:
        for key in sorted(buckets):
            ordered.append(buckets[key].pop(0))
            if not buckets[key]:
                del buckets[key]
            if len(ordered) == limit:
                break
    return [{"review_order": i, **row} for i, row in enumerate(ordered, 1)]


def aggregates(valid, rejected, failures, statuses, accepted, review, duplicate_signals, root, config):
    metrics = raw_metrics(root)
    attempted = metrics.get("draft_responses", 0)
    errors = Counter(row.get("error_type") for row in failures)
    flags = Counter(flag for row in rejected for flag in row.get("flags", []))
    generation = {"snapshot_id": config["snapshot_id"], "local_model": config["model_identity"], "tasks": statuses,
                  "raw_metrics": metrics, "generated_responses": attempted,
                  "valid_pre_dedup": len(valid), "accepted_count": len(accepted),
                  "seconds_per_response": metrics.get("elapsed_seconds", 0)/attempted if attempted else None,
                  "seconds_per_accepted": metrics.get("elapsed_seconds", 0)/len(accepted) if accepted else None}
    validation = {"deterministic_and_semantic_failures": dict(errors), "flags": dict(flags),
                  "generation_evidence": config["evidence_counts"],
                  "automatic_screening_is_independent": False, "pending_human_review": sum(
                      r["human_review_status"] == "pending" for r in accepted),
                  "human_reviews": len(review),
                  "review_accuracy": proportion(sum(r["decision"]=="correct" for r in review.values()),len(review)),
                  "review_evidence_support": proportion(sum(r["evidence_supported"] for r in review.values()),len(review)),
                  "review_sampling": "round robin by topic, question type, difficulty, and first work",
                  "confidence_interval_scope": "reviewed records; unweighted descriptive intervals",
                  "topic_counts": dict(Counter(r["topic"] for r in accepted)),
                  "question_types": dict(Counter(r["question_type"] for r in accepted)),
                  "difficulty": dict(Counter(r["difficulty"] for r in accepted)),
                  "accepted_math": sum(r["question_type"] in {"theorem_condition", "mathematical_formula"} for r in accepted),
                  "detected_baseline_overlap": flags["baseline_overlap"],
                  "accepted_evidence_link_rate": 1.0 if accepted else None,
                  "accepted_version_match_rate": 1.0 if accepted else None}
    duplicate_report = {"detected": duplicate_signals, "semantic_embedding": "unavailable",
                        "exact_duplicates_accepted": 0, "method": "normalized text, near match, evidence and claim overlap"}
    return generation, validation, duplicate_report


def can_admit(row, reviews):
    review = reviews.get(row["qa_id"])
    if review:
        return review["decision"] == "correct" and review["evidence_supported"]
    return (row["question_type"] not in {"mathematical_formula", "theorem_condition"}
            and not row["mathematical_conditions"])


def current_qa_checks(root, config, specs, protected):
    from .admission import POLICY, evaluate, policy_index, production_gate

    valid, rejected, failures, statuses = ledger_results(root)
    # Direct schema fixtures can exercise exports without a corpus. Every CLI run
    # stores its immutable snapshot_path and takes the complete production gate.
    index=policy_index(Path(config["snapshot_path"]).resolve()) if "snapshot_path" in config else None
    screenings={}
    if index:
        with closing(sqlite3.connect((root/"tasks.db").as_uri()+"?mode=ro",uri=True)) as db:
            for (blob,) in db.execute("SELECT result_json FROM tasks WHERE task_type='GENERATE_GROUNDED_QA' AND status='SUCCEEDED'"):
                receipt=json.loads(blob)
                screenings[receipt["qa"]["qa_id"]]=receipt.get("screen",{})
    evidence_text = {fingerprint({k: v for k, v in ref.items() if k not in {"text", "topic"}}): ref["text"]
                     for group in specs for ref in group}
    admissible = []
    for row in valid:
        refs = []
        for ref in row["evidence_refs"]:
            text = evidence_text.get(fingerprint(ref))
            if text is None:
                raise ValueError(f"Cached QA has an unresolved reference: {row['qa_id']}")
            refs.append({**ref, "text":text})
        flags = validate(row, refs, protected)
        if index:
            proof=row.get("admission",{})
            if proof.get("policy")==POLICY:
                bindings=[{"unit":c["unit"],"quotes":c["evidence_refs"],"support":c["support_status"]}
                          for c in proof["claims"]]
                gate=evaluate(index,row,refs,bindings,validation_method="compact_model_screened",
                              conditions_complete=proof.get("conditions_complete") is True)
            else:
                gate=production_gate(index,row,refs,screenings.get(row["qa_id"],{}))
                gate["reasons"].append("PRIOR_POLICY_PROOF")
            flags=sorted(set(flags)|set(gate["reasons"]))
        if flags:
            rejected.append({**row, "validation_status":"deterministic_recheck", "flags":flags})
            failures.append({"qa_id":row["qa_id"],"error_type":"CachedDeterministicGate","flags":flags})
        else:
            admissible.append(row)
    return admissible, rejected, failures, statuses


def export_dataset(root, config, specs):
    protected_files = [Path(p["file"]) for p in config.get("protected", [])]
    protected, _ = read_baselines(protected_files)
    valid, rejected, failures, statuses = current_qa_checks(root, config, specs, protected)
    ordered, duplicates, duplicate_signals = deduplicate(valid)
    by_id = {r["qa_id"]: r for r in ordered}
    reviews = read_reviews(root/"reviews.jsonl", by_id)
    accepted, review_queue = [], []
    ref_text = {fingerprint({k: v for k, v in r.items() if k not in {"text", "topic"}}): r["text"]
                for group in specs for r in group}
    for row in ordered:
        key = row["qa_id"]
        review = reviews.get(key, {})
        outcome = review.get("decision", "pending")
        item = {**row, "human_review_status": outcome}
        passed = outcome == "correct" and review.get("evidence_supported") is True
        if outcome != "pending" and not passed:
            rejected.append({**item, "validation_status": "human_rejected"})
            continue
        if can_admit(row, reviews):
            accepted.append(item)
        if not passed:
            review_queue.append({**item, "binding_sha256": review_binding(row),
                                 "source_passages": [ref_text[fingerprint(ref)] for ref in row["evidence_refs"]]})
    generation, validation, dedup = aggregates(valid, rejected, failures, statuses, accepted, reviews,
                                                 duplicate_signals, root, config)
    files = {
        "candidates.jsonl": valid, "accepted.jsonl": accepted, "rejected.jsonl": rejected + duplicates,
        "review_queue.jsonl": review_queue, "qa_review_samples.jsonl": stratify_review(review_queue, 100 if config["settings"]["target_qa"] <= 100 else 300),
        "human_reviews.jsonl": list(reviews.values()), "split_manifest.json": config["split_manifest"],
        "qa_generation_report.json": generation, "qa_validation_report.json": validation,
        "qa_deduplication_report.json": dedup, "failed_items.jsonl": failures,
    }
    planned = config["settings"]["target_qa"]
    gate_samples = 100 if planned <= 100 else 300
    human_good = sum(row["decision"] == "correct" and row["evidence_supported"] is True for row in reviews.values())
    gate = {"status": "passed" if len(accepted) >= planned and len(reviews) >= gate_samples
            and human_good/len(reviews) >= .95 else "pending",
            "reviewed": len(reviews), "correct_and_supported": human_good, "required_samples": gate_samples}
    canonical = {}
    for name, content in files.items():
        qa_ids = name.endswith(".jsonl") and content and all("qa_id" in row for row in content)
        canonical[name] = sorted(content, key=lambda row: row["qa_id"]) if qa_ids else content
    body = {"schema": 2, "snapshot_id": config["snapshot_id"], "accepted_count": len(accepted),
            "target": planned, "quality_gate": gate, "config_sha256": fingerprint(config),
            "content_sha256": fingerprint(canonical), "publication": "local_only"}
    if "snapshot_path" in config:
        from .admission import POLICY
        body["admission_policy"]=POLICY
    dataset_id = fingerprint(body)
    dataset = local_path(root, f"datasets/{dataset_id}")
    if (dataset/"qa_dataset_manifest.json").is_file():
        verified = verify_dataset(dataset)
        write_json(root/"latest.json", {"path": str(dataset), "dataset_id": dataset_id})
        return {"path": str(dataset), **verified}
    dataset.mkdir(parents=True, exist_ok=True)
    for name, content in canonical.items():
        if name.endswith(".jsonl"):
            write_jsonl(dataset/name, content)
        else:
            write_json(dataset/name, content)
    (dataset/"dataset_card.md").write_text(
        f"# QuantumQA 本地快照\n\n快照 {config['snapshot_id']}。\n\n"
        f"自动筛选并通过导出门禁 {len(accepted)} 条，人工审核 {len(reviews)} 条。"
        "来源正文仅供本地复核。正式数学问答要求基础证据和问答本身均经人工核验。\n",
        encoding="utf-8")
    manifest = {**body, "dataset_id": dataset_id,
                "files": {name: list(digest(dataset/name)) for name in ARTIFACTS}}
    write_json(dataset/"qa_dataset_manifest.json", manifest)
    write_json(root/"latest.json", {"path": str(dataset), "dataset_id": dataset_id})
    return {"path": str(dataset), **verify_dataset(dataset)}


def verify_dataset(dataset):
    manifest = read_json(dataset/"qa_dataset_manifest.json")
    body = {k: v for k, v in manifest.items() if k not in {"dataset_id", "files"}}
    if fingerprint(body) != manifest["dataset_id"] or dataset.name != manifest["dataset_id"]:
        raise ValueError("Dataset identity mismatch")
    if manifest["schema"] not in {1, 2} or set(manifest["files"]) != set(ARTIFACTS):
        raise ValueError("Unexpected dataset files")
    for name, expected in manifest["files"].items():
        if list(digest(local_path(dataset, name))) != expected:
            raise ValueError(f"Dataset artifact mismatch: {name}")
    if manifest["schema"] == 2:
        stored = {name: list(rows(dataset/name)) if name.endswith(".jsonl") else read_json(dataset/name)
                  for name in ARTIFACTS if name != "dataset_card.md"}
        if fingerprint(stored) != manifest["content_sha256"]:
            raise ValueError("Dataset semantic content hash mismatch")
    accepted = list(rows(dataset/"accepted.jsonl"))
    if len(accepted) != manifest["accepted_count"] or len({r["qa_id"] for r in accepted}) != len(accepted):
        raise ValueError("Accepted QA count or identity mismatch")
    splits = read_json(dataset/"split_manifest.json")["work_splits"]
    for row in accepted:
        Draft202012Validator(FINAL).validate(row)
        refs = row["evidence_refs"]
        if (any(splits.get(ref["work_id"]) != row["split"] for ref in refs)
                or sorted({ref["version_id"] for ref in refs}) != row["source_version_ids"]
                or sorted({ref["work_id"] for ref in refs}) != row["source_work_ids"]
                or sorted({ref["evidence_id"] for ref in refs}) != row["evidence_ids"]):
            raise ValueError("QA provenance or work split mismatch")
        if row["corpus_snapshot_id"] != manifest["snapshot_id"]:
            raise ValueError("QA references the wrong corpus snapshot")
    _, duplicates, _ = deduplicate(accepted)
    if duplicates:
        raise ValueError("Accepted QA dataset contains duplicates")
    return manifest


def run(root, config, specs, protected, client):
    from .admission import policy_index
    index=policy_index(Path(config["snapshot_path"]).resolve())
    target = config["settings"]["target_qa"]
    stop = None
    with TaskQueue(root/"tasks.db") as queue:
        tasks = queue_tasks(queue, config, specs)
        start = 0
        while start < len(tasks):
            check, _, _, _ = current_qa_checks(root, config, specs, protected)
            prioritised, _, _ = deduplicate(check)
            completed = {row["qa_id"]: row for row in prioritised}
            reviews = read_reviews(root/"reviews.jsonl", completed)
            admitted = sum(can_admit(row, reviews) for row in prioritised)
            if admitted >= target:
                break
            remaining = []
            for idx in range(start, len(tasks)):
                if queue.get(tasks[idx])["status"] not in {"PENDING", "RETRYABLE_FAILED", "RUNNING"}:
                    continue
                remaining.append(idx)
                if len(remaining) >= min(config["settings"]["batch_size"], max(1, target-admitted)):
                    break
            if not remaining:
                break
            for idx in remaining:
                item = queue.claim("qa-"+uuid4().hex[:8], task_id=tasks[idx])
                if not item:
                    continue
                try:
                    process(root, queue, config, client, item, idx, specs[idx], protected,index)
                except BudgetExceeded as exc:
                    stop = str(exc)
                    break
            start = remaining[-1]+1
            if stop:
                break
    result = export_dataset(root, config, specs)
    return {**result, "stop_reason": stop, "model_processes": client.processes() if client else []}


def isolated_root(root):
    root = root.resolve()
    if not any(part.startswith("campaign-v028") or part=="campaign-v0291" for part in root.parts):
        raise ValueError("Use an independent QA campaign output directory")
    return root


def latest(root):
    return Path(read_json(root/"latest.json")["path"])


def execute(args):
    root = isolated_root(args.output_dir)
    command = args.command
    if command in {"run","resume","export","review-import"} and not getattr(args,"dry_run",False):
        historical={"qa","qa-indexed","qa-pilot"}
        if any(root.is_relative_to((PROJECT/"local-runs/campaign-v028"/name).resolve()) for name in historical):
            raise ValueError("Frozen V0.2.8 output is read-only. Use a separate output directory.")
        if root==(PROJECT/"local-runs/campaign-v0291").resolve():
            raise ValueError("Choose a QA subdirectory of campaign-v0291")
    if command == "check":
        if args.offline:
            return {"status": "offline", "model": args.model, "model_contacted": False}
        with OllamaClient(args.model, timeout=args.timeout) as client:
            return {**client.identity(), "processes": client.processes()}
    if command in {"plan", "run"}:
        config, specs, protected = setup(args)
        if command == "plan" or args.dry_run:
            return {"snapshot_id": config["snapshot_id"], "target": args.target_qa, "tasks": len(specs),
                    "evidence_counts": config["evidence_counts"], "splits": config["split_manifest"]["counts"],
                    "requires_previous_stage": args.target_qa > 100, "model_contacted": False}
        stage_gate(args, config)
        if args.offline:
            raise ValueError("Use resume --offline to replay a frozen run without contacting Ollama")
        with corpus_lock(root/".qa-lock"), OllamaClient(args.model, timeout=args.timeout) as client:
            config["model_identity"] = client.identity()
            config["inputs_sha256"] = fingerprint(specs)
            persisted = root/"plan.json"
            if persisted.exists() and read_json(persisted) != config:
                raise ValueError("A different run already owns this output directory")
            if not persisted.exists():
                write_jsonl(root/"task_inputs.jsonl", specs)
                write_json(persisted, config)
            return run(root, config, specs, protected, client)
    if command == "verify":
        return verify_dataset(args.dataset.resolve() if args.dataset else latest(root))
    if command == "status":
        if not (root/"tasks.db").exists():
            return {"status": "no_run"}
        _, _, _, counts = ledger_results(root)
        return {"tasks": counts, "raw_metrics": raw_metrics(root)}
    if command == "review-export":
        path = latest(root)
        verify_dataset(path)
        return {"path": str(path/"qa_review_samples.jsonl"), "records": sum(1 for _ in rows(path/"qa_review_samples.jsonl"))}
    with corpus_lock(root/".qa-lock"):
        config, specs, protected = frozen(root)
        if command == "review-import":
            viable, _, _, _ = current_qa_checks(root, config, specs, protected)
            accepted, _, _ = deduplicate(viable)
            lookup = {r["qa_id"]: r for r in accepted}
            path = root/"reviews.jsonl"
            merged = read_reviews(path, lookup)
            for key, value in read_reviews(args.input, lookup).items():
                if key in merged and merged[key] != value:
                    raise ValueError(f"Existing review is immutable: {key}")
                merged[key] = value
            write_jsonl(path, [merged[key] for key in sorted(merged)])
            return export_dataset(root, config, specs)
        if command == "export":
            return export_dataset(root, config, specs)
        if args.offline:
            return run(root, config, specs, protected, None)
        with OllamaClient(config["settings"]["model"], timeout=config["settings"]["timeout"]) as client:
            if config["model_identity"] != client.identity():
                raise ValueError("Ollama/model revision changed; create a separate run")
            return run(root, config, specs, protected, client)


def main(argv=None):
    try:
        result = execute(build_cli().parse_args(argv))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, ModelError, RuntimeError, sqlite3.Error, ValidationError) as exc:
        print(json_text({"error": type(exc).__name__, "detail": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
