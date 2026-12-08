"""Durable Data-1 authorization and request accounting on the existing QA queue."""

from functools import partial
import json
from pathlib import Path

from jsonschema import ValidationError

from ingestion.parser_runner import read_json
from ingestion.parsers.schema import fingerprint
from llm_client import ModelError
from . import pipeline
from .quality import parse_response

STAGE_CAPS = {"generation": 20, "verification": 24, "revision": 3, "revision-verification": 3}
TOTAL_CAP = 50
SCHEMA = """
CREATE TABLE IF NOT EXISTS data1_control (
    id INTEGER PRIMARY KEY CHECK(id=1), approval_json TEXT NOT NULL, failures INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS data1_requests (
    request_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, stage TEXT NOT NULL, receipt TEXT NOT NULL,
    schema_json TEXT NOT NULL, model TEXT NOT NULL, reserved_tokens INTEGER NOT NULL,
    state TEXT NOT NULL, reserved_at REAL NOT NULL, resolved_at REAL,
    response_hash TEXT, outcome TEXT, UNIQUE(task_id, receipt)
);
CREATE TABLE IF NOT EXISTS data1_events (
    event_id INTEGER PRIMARY KEY, happened_at REAL NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS data1_candidates (
    task_id TEXT NOT NULL, revision INTEGER NOT NULL, candidate_json TEXT NOT NULL, candidate_hash TEXT NOT NULL,
    gate_json TEXT, review_json TEXT, PRIMARY KEY(task_id,revision), UNIQUE(task_id,candidate_hash)
);
"""


def zero_approval():
    return {"total": 0, "stages": dict.fromkeys(STAGE_CAPS, 0), "reason": None}


class RequestLedger:
    def __init__(self, root, queue):
        self.root = root
        self.queue = queue
        self.db = queue.db
        self.db.executescript(SCHEMA)
        self.db.execute("INSERT OR IGNORE INTO data1_control(id,approval_json) VALUES(1,?)",
                        (json.dumps(zero_approval()),))

    def event(self, kind, payload):
        self.db.execute("INSERT INTO data1_events(happened_at,kind,payload) VALUES(?,?,?)",
                        (self.queue.now(), kind, json.dumps(payload, ensure_ascii=False)))

    def budget_status(self):
        control = self.db.execute("SELECT approval_json,failures FROM data1_control").fetchone()
        approval = json.loads(control["approval_json"])
        usage = dict(self.db.execute("SELECT stage,count(*) FROM data1_requests GROUP BY stage"))
        by_stage = dict.fromkeys(STAGE_CAPS, 0) | usage
        counts = dict(self.db.execute("SELECT state,count(*) FROM data1_requests GROUP BY state"))
        return {"approval": approval, "attempted": sum(by_stage.values()), "by_stage": by_stage,
                "remaining": approval["total"] - sum(by_stage.values()),
                "stage_remaining": {k: approval["stages"][k] - by_stage[k] for k in STAGE_CAPS},
                "reserved_tokens": self.queue.used("qa_token_ceiling_reserved"),
                "request_states": counts, "consecutive_failures": control["failures"],
                "paused": control["failures"] >= 2,
                "cache_hits": self.db.execute("SELECT count(*) FROM data1_events WHERE kind='CACHE_HIT'").fetchone()[0]}

    def authorize(self, total, stages, manifest_hash, reason):
        if (type(total) is not int or not 0 <= total <= TOTAL_CAP or set(stages) != set(STAGE_CAPS)
                or any(type(n) is not int or not 0 <= n <= STAGE_CAPS[s] for s, n in stages.items())
                or (not total and any(stages.values())) or not reason.strip()):
            raise ValueError("Invalid total/stage limits or authorization rationale")
        with self.queue.transaction():
            current = self.budget_status()
            if total < current["attempted"] or any(stages[s] < n for s, n in current["by_stage"].items()):
                raise ValueError("Approval cannot erase reserved attempts")
            approval = {"total": total, "stages": stages, "reason": reason, "manifest_sha256": manifest_hash}
            self.db.execute("UPDATE data1_control SET approval_json=? WHERE id=1", (json.dumps(approval),))
            self.event("APPROVAL", approval)
        return self.budget_status()

    def check_available(self, stage):
        status = self.budget_status()
        if status["paused"]:
            raise pipeline.BudgetExceeded("CONSECUTIVE_FAILURE_PAUSE")
        if any(status["request_states"].get(s) for s in ("RESERVED", "UNCERTAIN_REQUEST")):
            raise pipeline.BudgetExceeded("UNRESOLVED_REQUEST")
        if not status["approval"]["total"]:
            raise pipeline.BudgetExceeded("NO_PRODUCTION_AUTHORIZATION")
        if status["remaining"] <= 0:
            raise pipeline.BudgetExceeded("TOTAL_LIMIT")
        if status["stage_remaining"][stage] <= 0:
            raise pipeline.BudgetExceeded("STAGE_LIMIT:" + stage)

    def reserve(self, key, task_id, stage, receipt, schema, model, tokens):
        # Invoked by pipeline.budget inside the same BEGIN IMMEDIATE transaction.
        self.check_available(stage)
        if receipt.endswith("_repair.json"):
            repairs = self.db.execute("SELECT count(*) FROM data1_requests WHERE receipt GLOB '*_repair.json'").fetchone()[0]
            if repairs >= 4:
                raise pipeline.BudgetExceeded("FORMAT_REPAIR_LIMIT")
        elif stage == "verification":
            primary = self.db.execute(
                "SELECT count(*) FROM data1_requests WHERE stage=? AND receipt NOT GLOB '*_repair.json'",
                (stage,)).fetchone()[0]
            if primary >= 20:
                raise pipeline.BudgetExceeded("PRIMARY_VERIFICATION_LIMIT")
        if (self.root / receipt).exists() or self.db.execute(
                "SELECT 1 FROM data1_requests WHERE request_id=? OR (task_id=? AND receipt=?)",
                (key, task_id, receipt)).fetchone():
            raise pipeline.BudgetExceeded("DUPLICATE_OR_UNBOUND_REQUEST")
        self.db.execute("""INSERT INTO data1_requests(request_id,task_id,stage,receipt,schema_json,model,
                        reserved_tokens,state,reserved_at) VALUES(?,?,?,?,?,?,?,'RESERVED',?)""",
                        (key, task_id, stage, receipt, json.dumps(schema), model, tokens, self.queue.now()))

    def finish(self, key, state, *, raw=None, outcome=None):
        with self.queue.transaction():
            if self.db.execute("""UPDATE data1_requests SET state=?,resolved_at=?,response_hash=?,outcome=?
                WHERE request_id=? AND state='RESERVED'""",
                (state, self.queue.now(), fingerprint(raw) if raw is not None else None, outcome, key)).rowcount != 1:
                raise RuntimeError("Request reservation is no longer active")
            if state == "DELIVERED":
                self.db.execute("UPDATE data1_control SET failures=0 WHERE id=1")
            elif state == "FAILED":
                self.db.execute("UPDATE data1_control SET failures=failures+1 WHERE id=1")
            self.event(state, {"request_id": key, "outcome": outcome})

    @staticmethod
    def check_response(raw, schema, model):
        if raw["model"] != model:
            raise ValueError("Model identity does not match the frozen plan")
        parse_response(raw, schema)

    def request(self, stage, task_id, model, prefix, root, queue, settings, client, item, name, messages, schema, tokens):
        name = prefix + name
        key = pipeline.request_binding(item, name, messages, schema, tokens)
        receipt = (Path("raw") / item["task_id"][:24] / (name + ".json")).as_posix()
        previous = self.db.execute("SELECT * FROM data1_requests WHERE request_id=?", (key,)).fetchone()
        if previous:
            if (previous["task_id"], previous["stage"], previous["model"], previous["receipt"]) != (
                    task_id, stage, model, receipt):
                raise pipeline.BudgetExceeded("REQUEST_IDENTITY_MISMATCH")
            if previous["state"] == "FAILED":
                # Let the existing verifier use its separately budgeted format retry.
                if previous["outcome"] == "transport_error":
                    raise ModelError("This exact request already failed and was charged")
                raise ValueError("Cached response failed structured validation")
            if previous["state"] != "DELIVERED":
                raise pipeline.BudgetExceeded(previous["state"])
            if not (root / receipt).is_file():
                raise pipeline.BudgetExceeded("MISSING_RECEIPT")
            try:
                raw = pipeline.request(root, queue, settings, None, item, name, messages, schema, tokens)
                self.check_response(raw, schema, model)
                if previous["response_hash"] != fingerprint(raw):
                    raise ValueError("Response does not match the request ledger")
            except (OSError, ValueError, KeyError, TypeError, ValidationError) as exc:
                raise pipeline.BudgetExceeded("CACHE_INTEGRITY_ERROR") from exc
            self.event("CACHE_HIT", {"request_id": key})
            return raw
        if (root / receipt).exists():
            raise pipeline.BudgetExceeded("UNBOUND_OR_CHANGED_CACHE")
        reserve = partial(self.reserve, key, task_id, stage, receipt, schema, model, settings["context"] + tokens)
        try:
            raw = pipeline.request(root, queue, settings, client, item, name, messages, schema, tokens,
                                   reserve_extra=reserve)
        except ModelError:
            self.finish(key, "FAILED", outcome="transport_error")
            raise
        try:
            self.check_response(raw, schema, model)
        except (ValidationError, ValueError, KeyError, TypeError):
            self.finish(key, "FAILED", raw=raw, outcome="invalid_response")
            raise
        self.finish(key, "DELIVERED", raw=raw)
        return raw

    def inspect_interrupted(self):
        """Call with the campaign lock held, so a live sender cannot be classified as interrupted."""
        rows = self.db.execute("SELECT * FROM data1_requests WHERE state='RESERVED'").fetchall()
        for row in rows:
            key = row["request_id"]
            try:
                receipt = read_json(self.root / row["receipt"])
                raw = receipt["response"]
                if receipt["request_sha256"] != key or receipt["response_sha256"] != fingerprint(raw):
                    raise ValueError("Receipt integrity mismatch")
            except (OSError, ValueError, KeyError, TypeError):
                self.finish(key, "UNCERTAIN_REQUEST", outcome="no_verified_receipt")
                continue
            try:
                self.check_response(raw, json.loads(row["schema_json"]), row["model"])
            except (ValueError, KeyError, TypeError, ValidationError):
                self.finish(key, "FAILED", raw=raw, outcome="invalid_response")
            else:
                self.finish(key, "DELIVERED", raw=raw, outcome="recovered_verified_receipt")
        return [dict(row) for row in self.db.execute("""SELECT request_id,task_id,stage,receipt,reserved_at,state,outcome
                         FROM data1_requests WHERE state IN ('UNCERTAIN_REQUEST','ABANDONED') ORDER BY reserved_at""")]

    def abandon(self, key, reason):
        if not reason.strip():
            raise ValueError("An explicit resolution rationale is required")
        with self.queue.transaction():
            if self.db.execute("""UPDATE data1_requests SET state='ABANDONED',resolved_at=?,outcome=?
                WHERE request_id=? AND state='UNCERTAIN_REQUEST'""",
                (self.queue.now(), reason, key)).rowcount != 1:
                raise ValueError("Unknown uncertain request")
            self.event("ABANDONED", {"request_id": key, "reason": reason})

    def acknowledge_pause(self, reason):
        with self.queue.transaction():
            if not reason.strip() or self.db.execute("UPDATE data1_control SET failures=0 WHERE failures>=2").rowcount != 1:
                raise ValueError("A paused campaign and an explicit rationale are required")
            self.event("RESUME_AFTER_PAUSE", {"reason": reason})
