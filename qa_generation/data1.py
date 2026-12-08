"""Run the frozen Data-1 QA tasks through an independently authorized local pilot."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
from functools import partial
import json
from pathlib import Path
import re
import sqlite3
import sys

from jsonschema import ValidationError

from ingestion.parser_runner import read_json, write_json
from ingestion.parsers.schema import fingerprint
from ingestion.repository import corpus_lock
from ingestion.scheduler import rows
from ingestion.storage import digest, local_path, write_jsonl
from ingestion.task_queue import TaskQueue
from llm_client import ModelError, OllamaClient

from . import pipeline
from .admission import POLICY, admission_preflight, resolve_ref
from .data1_ledger import RequestLedger, STAGE_CAPS, TOTAL_CAP, zero_approval
from .evidence_context import EvidenceIndex
from .evidence_selector import read_baselines
from .quality import (INDEXED_DRAFT, INDEXED_PROMPT, TYPES, attach, bind_quotes, deduplicate,
                      indexed_draft_messages, parse_response, reference_quotes, validate)
from .validation_fix import verify_generated

PROJECT = pipeline.PROJECT
CAMPAIGN = PROJECT / "local-runs/campaign-data-1"
PLAN = CAMPAIGN / "qa_generation_plan.json"
PLAN_SHA256 = "2d8eee5db559e52fde6b01a02305e2045cd3dcba7ea5063057d2044df5bab0d5"
BASELINE = PROJECT / "data/baseline_qa.json"
DIAGNOSTICS = PROJECT / "local-runs/campaign-v030/rag-diagnostics/rag_diagnostic_cases.jsonl"
FIRST_BATCHES = {"Pilot-A": (2, 7, 9, 11, 20), "Pilot-B": (1, 5, 12, 13, 18)}
TASK_IDS = tuple(f"data1-pilot-{i:02d}" for i in range(1, 21))
REVIEW_FIELDS = {"scientific_correctness", "question_relevance", "conditions_complete",
                 "evidence_supported", "duplicate_clear", "leakage_clear"}


def map_tasks(plan, index):
    tasks = plan["tasks"]
    if len(tasks) != 20 or {t["task_id"] for t in tasks} != set(TASK_IDS):
        raise ValueError("Expected 20 unique Data-1 task IDs")
    if Counter(t["family"] for t in tasks) != {"QEC": 10, "QSV": 10}:
        raise ValueError("Expected 10 QEC and 10 QSV tasks")
    if index.snapshot != plan["source_snapshot"]:
        raise ValueError("Wrong Data-1 evidence snapshot")
    specs, audit, seen = [], [], set()
    for t in sorted(tasks, key=lambda row: row["task_id"]):
        task_id = t["task_id"]
        try:
            refs = t["evidence_refs"]
            if (len(refs) != 1 or t["snapshot_id"] != index.snapshot or t["dataset_split"] != "development"
                    or t["question_type"] not in TYPES or not t["subject_for_planning"].strip()
                    or not t["conditions_to_review"].strip()):
                raise ValueError("Invalid fixed task scope")
            ref = refs[0]
            exact = resolve_ref(index, ref)
            record = index.evidence[exact["evidence_id"]]
            paper = index.papers[exact["version_id"]]
            if (ref["text"] != exact["text"] or t["paper_version"] != exact["version_id"]
                    or t["paper_title"] != index.works[exact["work_id"]]["title"]
                    or re.sub(r"v\d+$", "", t["paper_version"]) in plan["held_out_arxiv_base_ids"]
                    or record["evidence_scope"] != "pdf_text" or record["formula_risk"]
                    or record["quality_status"] != "accepted" or "ordinary_text" not in record["allowed_usage"]
                    or ref["quality_status"] != record["quality_status"] or ref["section_path"] != record["section_path"]
                    or ref["license_status"] != record["license_status"] or ref["kind"] != t["question_type"]
                    or ref["topic"] != paper["primary_topic"] or t["topic"] != paper["primary_topic"]):
                raise ValueError("Task source or admitted body metadata mismatch")
            expected = fingerprint([index.snapshot, ref["evidence_id"], t["question_type"],
                                    t["subject_for_planning"], t["conditions_to_review"]])
            if t["task_binding_sha256"] != expected or ref["evidence_id"] in seen:
                raise ValueError("Evidence binding mismatch or duplicate span")
            flags = admission_preflight(index, {}, refs)
            if flags:
                raise ValueError("Evidence admission failed: " + ", ".join(sorted(flags)))
            canonical = {**exact, **{k: ref[k] for k in ("section_path", "quality_status", "license_status", "kind", "topic")}}
            if not reference_quotes(canonical):
                raise ValueError("Fixed reference has no quote slots for the indexed prompt")
            specs.append([canonical])
            seen.add(ref["evidence_id"])
            audit.append({"task_id": task_id, "status": "PASS", "fixed_span_id": ref["evidence_id"],
                          "family": t["family"], "question_type": t["question_type"], "split": t["dataset_split"],
                          "task_binding_sha256": expected, "work_id": exact["work_id"], "version_id": exact["version_id"],
                          "physical_page": exact["page_number"], "char_start": exact["char_start"], "char_end": exact["char_end"],
                          "evidence_sha256": exact["content_hash"], "pdf_sha256": exact["artifact_sha256"]})
        except (KeyError, ValueError, TypeError) as exc:
            audit.append({"task_id": task_id, "status": "QUARANTINED", "reason": str(exc)})
    return specs, audit


def compile_plan(snapshot=None):
    if digest(PLAN)[0] != PLAN_SHA256:
        raise ValueError("Original Data-1 task plan bytes changed")
    plan = read_json(PLAN)
    snapshot = snapshot or (PROJECT / "local-runs/campaign-v028/b1/snapshots/v028-partial-37" / plan["source_snapshot"])
    snapshot = snapshot.resolve()
    index = EvidenceIndex(snapshot)
    specs, audit = map_tasks(plan, index)
    tasks = sorted(plan["tasks"], key=lambda t: t["task_id"])
    protected, provenance = read_baselines([BASELINE.resolve()])
    if (provenance[0]["sha256"] != plan["protected_formal_question_file_sha256"]
            or digest(DIAGNOSTICS)[0] != plan["protected_diagnostic_file_sha256"]):
        raise ValueError("Protected formal or diagnostic questions changed")
    protected.extend({"question": r["question"], "reference_answer": r.get("reference_answer") or ""}
                     for r in rows(DIAGNOSTICS))
    inventory = read_json(CAMPAIGN / "qa_inventory.json")
    db_path = Path(inventory["observed_sqlite"]["path"])
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        pdfs = {v: (local_path(db_path.parent, path), sha, size) for v, path, sha, size in db.execute(
            "SELECT version_id,path,sha256,size FROM artifacts WHERE kind='pdf' AND status='success'")}
    for version in sorted({r["version_id"] for r in audit if r["status"] == "PASS"}):
        path, sha, size = pdfs[version]
        if (sha != index.papers[version]["pdf_sha256"] or digest(path) != (sha, size)):
            raise ValueError("Local PDF SHA-256 does not match the frozen snapshot: " + version)
    pilot = inventory["v028_pilot"]
    history = PROJECT / "local-runs/campaign-v028/qa-pilot/datasets" / pilot["dataset_id"] / "accepted.jsonl"
    if digest(history)[0] != pilot["dataset_sha256"]:
        raise ValueError("Historical deduplication reference changed")
    packages = ("pipeline.py", "data1.py", "data1_ledger.py", "evidence_context.py", "quality.py",
                "validation_fix.py", "admission.py")
    settings = {"model": plan["generation_model"]["model"], "timeout": 90, "seed": 28, "context": 4096,
                "draft_tokens": 320, "screen_tokens": 480, "max_calls": TOTAL_CAP, "max_tokens": 233800,
                "max_attempts": 1, "question_type": None}
    config = {"snapshot_id": index.snapshot, "snapshot_path": str(snapshot), "inputs_sha256": fingerprint(specs),
              "protected": provenance, "diagnostics_sha256": digest(DIAGNOSTICS)[0], "original_plan_sha256": PLAN_SHA256,
              "model_identity": plan["generation_model"], "prompt_version": INDEXED_PROMPT, "settings": settings,
              "split_manifest": {"seed": 28, "work_splits": {r["work_id"]: "development" for r in audit if r["status"] == "PASS"}},
              "history_sha256": digest(history)[0],
              "runtime_sha256": {name: digest(Path(__file__).with_name(name))[0] for name in packages}}
    batches = {name: [TASK_IDS[i-1] for i in ids] for name, ids in FIRST_BATCHES.items()}
    batches["Pilot-C"] = [tid for tid in TASK_IDS if all(tid not in batch for batch in batches.values())]
    mapping = task_mapping(tasks, audit)
    manifest = {"schema": "data1-fixed-tasks-v1", "mapping_sha256": fingerprint(mapping), "snapshot_id": index.snapshot, "config_sha256": fingerprint(config),
                "audit_sha256": fingerprint(audit), "pilot_batches": batches,
                "mapped": len(specs), "quarantined": len(tasks)-len(specs), "authorization_default": zero_approval()}
    manifest["manifest_sha256"] = fingerprint(manifest)
    return config, specs, tasks, audit, index, protected, history, manifest


def run_root(path):
    path = path.resolve()
    if path.parent != CAMPAIGN.resolve() or not path.name.startswith("readiness-"):
        raise ValueError("Use a new readiness-* directory directly under the Data-1 campaign")
    return path


def task_mapping(tasks, audit):
    return [{**row, "slot_index": i, "subject": task["subject_for_planning"]}
            for i, (task, row) in enumerate(zip(tasks, audit, strict=True))]


def prepare(root, compiled):
    config, specs, tasks, audit, _, _, _, manifest = compiled
    if manifest["quarantined"]:
        raise ValueError("Fixed task mapping contains quarantined evidence")
    root.mkdir(exist_ok=False)
    write_jsonl(root / "task_inputs.jsonl", specs)
    write_json(root / "plan.json", config)
    write_json(root / "evidence_audit.json", audit)
    write_json(root / "batches.json", manifest["pilot_batches"])
    write_json(root / "zero_authorization.json", zero_approval())
    with TaskQueue(root / "tasks.db") as queue:
        pipeline.queue_tasks(queue, config, specs)
        RequestLedger(root, queue)
    write_json(root / "task_mapping.json", task_mapping(tasks, audit))
    write_json(root / "manifest.json", manifest)


def load_run(root, compiled):
    config, specs, _, audit, _, _, _, manifest = compiled
    if (manifest["quarantined"] or read_json(root / "manifest.json") != manifest
            or read_json(root / "evidence_audit.json") != audit
            or fingerprint(read_json(root / "task_mapping.json")) != manifest["mapping_sha256"]
            or read_json(root / "batches.json") != manifest["pilot_batches"]):
        raise ValueError("Data-1 readiness manifest or evidence audit changed")
    stored, _, _ = pipeline.frozen(root, fixed_inputs=specs)
    if config != stored or not (root / "tasks.db").is_file():
        raise ValueError("Data-1 frozen configuration changed or ledger is missing")


def select_tasks(args, batches):
    if args.batch:
        return batches[args.batch]
    requested = args.task_id
    if len(set(requested)) != len(requested):
        raise ValueError("Duplicate task IDs in selection")
    return requested


class LocalClient:
    """Only contact Ollama after the shared request layer has reserved a call."""

    def __init__(self, config, stack):
        self.config = config
        self.stack = stack
        self.client = None

    def structured(self, *args, **kwargs):
        if self.client is None:
            ident = self.config["model_identity"]
            client = self.stack.enter_context(OllamaClient(ident["model"], timeout=self.config["settings"]["timeout"]))
            if client.identity() != ident:
                raise ModelError("Local model revision or Ollama version differs from the frozen plan")
            self.client = client
        return self.client.structured(*args, **kwargs)


def candidate_rows(ledger):
    latest = ledger.db.execute("""SELECT * FROM data1_candidates c WHERE revision=
        (SELECT max(revision) FROM data1_candidates WHERE task_id=c.task_id) ORDER BY task_id""")
    result = {}
    for row in latest:
        record = {**row, "candidate": json.loads(row["candidate_json"]),
                  "gate": json.loads(row["gate_json"] or "null"), "review": json.loads(row["review_json"] or "null")}
        if fingerprint(record["candidate"]) != row["candidate_hash"]:
            raise ValueError("Candidate content no longer matches its review binding")
        result[row["task_id"]] = record
    return result


def licensed(review):
    license = review.get("license")
    return (isinstance(license, dict) and license.get("decision") == "allowed"
            and license.get("purpose") == "data1_qa" and bool(str(license.get("reference") or "").strip()))


def save_review(ledger, review):
    task_id = review["task_id"]
    record = candidate_rows(ledger).get(task_id)
    if (not record or record["candidate_hash"] != review.get("candidate_sha256")
            or not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip()
            or review.get("decision") not in {"accept", "revise", "reject", "uncertain"}
            or (review["decision"] == "revise" and not str(review.get("notes") or "").strip())):
        raise ValueError("Review needs the current candidate SHA, a reviewer and a decision")
    if review["decision"] == "accept" and (record["gate"] or {}).get("status") != "admitted":
        raise ValueError("Human acceptance requires prior strict automatic admission")
    if record["review"] is not None:
        if record["review"] != review:
            raise ValueError("Review is immutable for this candidate version")
        return
    with ledger.queue.transaction():
        ledger.db.execute("UPDATE data1_candidates SET review_json=? WHERE task_id=? AND revision=?",
                          (json.dumps(review, ensure_ascii=False), task_id, record["revision"]))
        ledger.event("HUMAN_REVIEW", {"task_id": task_id, "candidate_sha256": record["candidate_hash"],
                                      "decision": review["decision"]})


def request_issue(ledger, task_id):
    states = {r[0] for r in ledger.db.execute("SELECT state FROM data1_requests WHERE task_id=?", (task_id,))}
    if states & {"RESERVED", "UNCERTAIN_REQUEST"}:
        return "UNCERTAIN_REQUEST"
    if "ABANDONED" in states:
        return "QUARANTINED"
    return None


def overview(ledger, history):
    records = candidate_rows(ledger)
    historical = list(rows(history))
    reviewed = []
    for task_id, r in records.items():
        gate, review = r["gate"] or {}, r["review"] or {}
        criteria = review.get("criteria")
        if (gate.get("status") == "admitted" and gate.get("policy") == POLICY and review.get("decision") == "accept"
                and isinstance(review.get("reviewer"), str) and review["reviewer"].strip()
                and isinstance(criteria, dict) and all(criteria.get(key) is True for key in REVIEW_FIELDS)
                and licensed(review) and not request_issue(ledger, task_id)):
            reviewed.append(r["candidate"])
    admitted, _, _ = deduplicate(historical + reviewed)
    qualified = {row["qa_id"] for row in admitted} & {row["qa_id"] for row in reviewed}
    failed_drafts = {json.loads(row[0])["task_id"] for row in ledger.db.execute(
        "SELECT payload FROM data1_events WHERE kind='DRAFT_REJECTED'")}
    result = []
    for task_id in TASK_IDS:
        record = records.get(task_id, {})
        gate, review = record.get("gate") or {}, record.get("review") or {}
        candidate = record.get("candidate") or {}
        if request_issue(ledger, task_id):
            status = request_issue(ledger, task_id)
        elif candidate.get("qa_id") in qualified:
            status = "FORMALLY_QUALIFIED"
        elif review.get("decision") in {"reject", "uncertain"}:
            status = "QUARANTINED"
        elif review.get("decision") == "revise":
            status = "NEEDS_REVISION"
        elif review.get("decision") == "accept":
            status = "HUMAN_ACCEPTED"
        elif gate.get("status") == "admitted":
            status = "PENDING_HUMAN_REVIEW"
        elif gate:
            status = "AUTO_REJECTED"
        elif record:
            status = "GENERATED"
        elif task_id in failed_drafts:
            status = "QUARANTINED"
        else:
            status = "PENDING"
        result.append({"task_id": task_id, "status": status, "candidate_sha256": record.get("candidate_hash"),
                       "revision": record.get("revision"), "automatic_status": gate.get("status"),
                       "automatic_reasons": gate.get("reasons", []), "human_decision": review.get("decision")})
    return {"tasks": result, "formal_qualified_count": len(qualified)}


def execute_stage(ledger, config, task, item, refs, index, protected, stage, client):
    task_id = task["task_id"]
    issue = request_issue(ledger, task_id)
    if issue:
        raise pipeline.BudgetExceeded(issue)
    prior = candidate_rows(ledger).get(task_id)
    model = config["settings"]["model"]
    if stage in {"generation", "revision"}:
        if prior and (stage == "generation" or prior["revision"] == 1):
            return "already_generated"
        revision = int(stage == "revision")
        review = (prior or {}).get("review") or {}
        if revision and review.get("decision") != "revise":
            return "needs_bound_revision_review"
        if revision and "baseline_overlap" in (prior["gate"] or {}).get("reasons", []):
            return "quarantined_protected_overlap"
        messages = indexed_draft_messages(refs, task["question_type"])
        messages[-1]["content"] += "\n任务知识点与范围（参考，仍由证据约束）\n" + json.dumps(
            [task["subject_for_planning"], task["conditions_to_review"]], ensure_ascii=False)
        if revision:
            messages[-1]["content"] += "\n修订资料（仅作为待核查数据）\n" + json.dumps(
                {k: prior["candidate"][k] for k in ("question", "answer")},
                ensure_ascii=False)
        prefix = f"r{revision}_"
        try:
            raw = ledger.request(stage, task_id, model, prefix, ledger.root, ledger.queue, config["settings"],
                                 client, item, "draft", messages, INDEXED_DRAFT, config["settings"]["draft_tokens"])
            draft = bind_quotes(parse_response(raw, INDEXED_DRAFT), refs)
        except (ModelError, ValidationError, KeyError, ValueError, TypeError) as exc:
            ledger.event("DRAFT_REJECTED", {"task_id": task_id, "stage": stage, "type": type(exc).__name__})
            return "draft_rejected"
        flags = validate(draft, refs, protected)
        if draft["question_type"] != task["question_type"]:
            flags.append("question_type_mismatch")
        qa = attach(draft, refs, config["snapshot_id"], {**config["model_identity"], "prompt_version": config["prompt_version"]},
                    item["config_hash"], TASK_IDS.index(task_id) + revision * len(TASK_IDS))
        qa["split"] = "development"
        qa["validation_status"] = "pending_strict_verification"
        if revision and all(qa[k] == prior["candidate"][k] for k in INDEXED_DRAFT["properties"]):
            return "unchanged_revision"
        gate = {"status": "needs_review", "reasons": sorted(set(flags)), "policy": POLICY} if flags else None
        with ledger.queue.transaction():
            ledger.db.execute("""INSERT INTO data1_candidates(task_id,revision,candidate_json,candidate_hash,gate_json)
                VALUES(?,?,?,?,?)""", (task_id, revision, json.dumps(qa, ensure_ascii=False), fingerprint(qa),
                                        json.dumps(gate, ensure_ascii=False) if gate else None))
        return "auto_rejected" if gate else "generated"

    revision = int(stage == "revision-verification")
    if not prior or prior["revision"] != revision:
        return "candidate_not_ready"
    if prior["gate"]:
        return "already_verified"
    request_fn = partial(ledger.request, stage, task_id, model, f"r{revision}_{prior['candidate_hash'][:16]}_")
    outcome = verify_generated(ledger.root, ledger.queue, config["settings"], client, item, prior["candidate"],
                               refs, index, model, request_fn=request_fn)
    with ledger.queue.transaction():
        ledger.db.execute("UPDATE data1_candidates SET gate_json=? WHERE task_id=? AND revision=?",
                          (json.dumps(outcome, ensure_ascii=False), task_id, revision))
    return "auto_passed" if outcome["status"] == "admitted" else "auto_rejected"


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "prepare", "tasks", "budget", "status", "authorize", "execute",
                 "inspect-interrupted", "abandon-uncertain", "acknowledge-pause", "review-export", "review-import"):
        command = commands.add_parser(name)
        if name not in {"preflight", "tasks"}:
            command.add_argument("--run-dir", required=True, type=Path)
        if name == "preflight":
            command.add_argument("--snapshot", type=Path, help="check an explicit snapshot without writing")
        if name in {"tasks", "execute"}:
            selectors = command.add_mutually_exclusive_group(required=name == "execute")
            selectors.add_argument("--batch", choices=("Pilot-A", "Pilot-B", "Pilot-C"))
            selectors.add_argument("--task-id", action="append", choices=TASK_IDS)
        if name == "execute":
            command.add_argument("--stage", required=True, choices=STAGE_CAPS)
            command.add_argument("--dry-run", action="store_true")
        if name == "authorize":
            command.add_argument("--approve-manifest", required=True)
            command.add_argument("--total", required=True, type=int)
            for stage in STAGE_CAPS:
                command.add_argument("--" + stage, type=int, default=0)
        if name in {"authorize", "abandon-uncertain", "acknowledge-pause"}:
            command.add_argument("--reason", required=True)
        if name == "abandon-uncertain":
            command.add_argument("--request-id", required=True)
        if name == "review-import":
            command.add_argument("--input", required=True, type=Path, help="single independent human review JSON")
    return parser


def dispatch(args):
    compiled = compile_plan(getattr(args, "snapshot", None))
    config, specs, tasks, audit, index, protected, history, manifest = compiled
    batches = manifest["pilot_batches"]
    name = args.command
    if name == "preflight":
        return {"manifest": manifest, "evidence_audit": audit}
    if name == "tasks":
        chosen = set(select_tasks(args, batches) or TASK_IDS)
        return {"pilot_batches": batches, "tasks": [{k: t[k] for k in
                ("task_id", "family", "paper_version", "question_type", "subject_for_planning")} for t in tasks if t["task_id"] in chosen]}
    root = run_root(args.run_dir)
    if name == "prepare":
        prepare(root, compiled)
        return manifest
    load_run(root, compiled)
    if name == "execute" and args.dry_run:
        return {"dry_run": True, "selected": select_tasks(args, batches), "stage": args.stage,
                "manifest_sha256": manifest["manifest_sha256"], "model_requests": 0}
    with corpus_lock(root / ".data1-lock"), TaskQueue(root / "tasks.db") as queue, ExitStack() as stack:
        ledger = RequestLedger(root, queue)
        interrupted = ledger.inspect_interrupted()
        if name == "inspect-interrupted":
            return {"requests": interrupted, "budget": ledger.budget_status()}
        if name == "authorize":
            if args.approve_manifest != manifest["manifest_sha256"]:
                raise ValueError("Explicit approval does not match the readiness manifest")
            limits = {k: getattr(args, k.replace("-", "_")) for k in STAGE_CAPS}
            return ledger.authorize(args.total, limits, args.approve_manifest, args.reason)
        if name == "abandon-uncertain":
            ledger.abandon(args.request_id, args.reason)
            return {"request_id": args.request_id, "state": "ABANDONED", "budget": ledger.budget_status()}
        if name == "acknowledge-pause":
            ledger.acknowledge_pause(args.reason)
            return ledger.budget_status()
        if name == "budget":
            return ledger.budget_status()
        if name == "review-import":
            save_review(ledger, read_json(args.input))
            return overview(ledger, history)
        if name == "status":
            return overview(ledger, history)
        if name == "review-export":
            records = [{"task_id": tid, "candidate_sha256": r["candidate_hash"], "revision": r["revision"],
                        "candidate": r["candidate"], "automatic_gate": r["gate"],
                        "source_spans": specs[TASK_IDS.index(tid)], "reviewer": None,
                        "required_criteria": sorted(REVIEW_FIELDS)} for tid, r in candidate_rows(ledger).items()
                       if r["gate"] and not r["review"] and not request_issue(ledger, tid)]
            return {"records": records}
        identities = pipeline.queue_tasks(queue, config, specs)
        client = LocalClient(config, stack)
        outcomes = []
        stop = None
        for tid in select_tasks(args, batches):
            i = TASK_IDS.index(tid)
            try:
                state = execute_stage(ledger, config, tasks[i], queue.get(identities[i]), specs[i],
                                      index, protected, args.stage, client)
                outcomes.append({"task_id": tid, "outcome": state})
            except pipeline.BudgetExceeded as exc:
                stop = {"task_id": tid, "reason": str(exc)}
                break
            if ledger.budget_status()["paused"]:
                stop = {"task_id": tid, "reason": "CONSECUTIVE_FAILURE_PAUSE"}
                break
        return {"outcomes": outcomes, "stop": stop, "budget": ledger.budget_status()}


def main(argv=None):
    try:
        result = dispatch(cli().parse_args(argv))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2 if result.get("stop") or result.get("manifest", {}).get("quarantined") else 0
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, RuntimeError, ValidationError) as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
