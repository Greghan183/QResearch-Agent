"""Replay frozen diagnosis receipts and run the preassigned protocol retests."""

import argparse
import json
from pathlib import Path

from ingestion.parser_runner import read_json, write_json
from ingestion.repository import corpus_lock
from ingestion.storage import digest, write_jsonl
from llm_client import OllamaClient, OllamaError
from qa_generation.evidence_context import EvidenceIndex
from qa_generation.review_feedback import AB_SNAPSHOT, read_jsonl
from .adaptation import QUESTION
from .answer import answer, context_documents
from .chunks import TokenCounter, load_chunks
from .claims import claim_units, normalize_markdown
from .diagnostic_suite import CAMPAIGN, LIMIT, REPORT_FILE, REVIEW_FILE, oracle_hits
from .diagnostics import last_record, replay_hits
from .evidence_repair import adapt_slots
from .verification import bindings_for, check, protocol_bindings, slot_text

DIAGNOSIS = CAMPAIGN / "rag-diagnostics"
OUTPUTS = CAMPAIGN / "rag-protocol-fix"
REPLAY = "rag_protocol_replay.jsonl"
LIVE = "rag_protocol_live_results.jsonl"
D02_RETEST = "rag_protocol_d02_oracle_retest.jsonl"
PLAN = [("D02", "oracle", False), ("D03", "dense", False), ("D01", "oracle", True)]
MAX_REQUESTS = 5
REVIEW_ARTIFACTS = {str(DIAGNOSIS / name) for name in (REPORT_FILE, REVIEW_FILE)}


class OfflineStop(Exception):
    """Reached the real verifier boundary without making a request."""


class OfflineClient:
    def __init__(self):
        self.calls = []

    def structured(self, prompt, schema, **kwargs):
        self.calls.append((json.loads(prompt[1]["content"]), schema))
        raise OfflineStop


def load_inputs():
    cases = {r["case_id"]: r for r in read_jsonl(DIAGNOSIS / "rag_diagnostic_cases.jsonl")}
    results = {(r["case_id"], r["route"]): r for r in read_jsonl(DIAGNOSIS / "rag_diagnostic_results.jsonl")}
    index = EvidenceIndex(AB_SNAPSHOT)
    _, catalog = load_chunks(CAMPAIGN, index)
    if any(case["snapshot_id"] != index.snapshot for case in cases.values()):
        raise ValueError("Recorded diagnostic cases belong to a different snapshot")
    return cases, results, index, catalog


def input_hits(case, key, record, index, catalog):
    if record["question"] != case["question"]:
        raise ValueError("Archived question differs from its assignment")
    if key[1] == "historical":
        stored = last_record(CAMPAIGN / "model_diagnostic_full.jsonl")
        if stored["question"] != case["question"] or case["question"] != QUESTION:
            raise ValueError("Historical source belongs to another question")
        return replay_hits(stored, catalog)
    hits = record["retrieval"]["hits"]
    if key[1] == "dense":
        return replay_hits({"hits": hits}, catalog)
    if key[1] != "oracle" or hits != oracle_hits(index, case):
        raise ValueError("Oracle context differs from its frozen source spans")
    return hits


def replay_all(cases, records, index, catalog, count):
    comparisons = []
    for key, record in records.items():
        case = cases[key[0]]
        question = case["question"]
        hits = input_hits(case, key, record, index, catalog)
        candidate = record["candidate"]
        docs = context_documents(question, hits, count)
        slots, repairs = adapt_slots(index, [group for doc in docs for group in doc.metadata["groups"]])
        normalized = normalize_markdown(candidate["answer"])
        units = claim_units(candidate["answer"], normalized)
        qa = {"question": question, "answer": normalized.text}
        old = record.get("model_verification", [])
        before = {}
        if old:
            bindings, missing = bindings_for(old[0], units, slots)
            if missing:
                raise ValueError("Unexpected missing unit in the frozen diagnostic receipts")
            verdict = check(index, qa, units, slots, repairs, bindings, old[0]["conditions"] == "complete")
            logged = record.get("prediction", {}).get("verification", record.get("verification"))
            if verdict["reasons"] != logged["reasons"] or verdict["supported_answer_units"] != logged["supported_units"]:
                raise ValueError("Old refusal no longer reproduces from its frozen inputs")
            # The old receipt did not contain condition proofs. Adapt the old votes
            # only to exercise the new gate without inventing new positive votes.
            carried = {"claims": []}
            for vote in old[0]["claims"]:
                used = vote["slots"]
                quote = slot_text(used[0], slots, repairs)[:120].strip() if vote["support"] == "s" else ""
                carried["claims"].append({
                    **vote, "quote": quote,
                    "condition": {"state": "uncertain", "text": "历史回执缺乏逐论断条件定位",
                                  "answer_excerpt": "", "slots": used},
                })
            migrated, _, conditions = protocol_bindings(carried, units, slots, repairs, qa, units)
            safety = check(index, qa, units, slots, repairs, migrated, all(c["ok"] for c in conditions))
            if safety["status"] == "admitted":
                raise ValueError("Historical ambiguous receipt passed the new condition guard")
            before = {"unit_votes": old[0]["claims"], "conditions": old[0]["conditions"],
                      "legacy_votes_no_promotion": {"status": safety["status"], "reasons": safety["reasons"]},
                      "replayed_gate_reasons": verdict["reasons"],
                      "claim_evidence": [{"unit": c["unit"], "status": c["support_status"],
                                          "refs": c["evidence_refs"], "reasons": c["reason_codes"]}
                                         for c in verdict["claims"]]}

        client = OfflineClient()
        try:
            outcome = answer(index, question, hits, count, client, draft=candidate, allow_supplement=False)
            projected = {"would_verify": False, "status": outcome["status"], "reason": outcome.get("reason"),
                         "evidence_reasons": outcome.get("evidence_reasons")}
        except OfflineStop:
            request, schema = client.calls[0]
            if set(request) != {"question", "answer", "candidate_limitations", "answer_units", "evidence_slots"}:
                raise ValueError("Unexpected input made it into independent verification")
            if request["question"] != question or request["answer"] != normalized.text:
                raise ValueError("Verifier did not receive the archived candidate")
            projected = {
                "would_verify": True, "status": "pending_new_verifier",
                "unit_ids": sorted(map(int, request["answer_units"])),
                "condition_states": schema["properties"]["claims"]["items"]["properties"]["condition"]
                                          ["properties"]["state"]["enum"],
            }
        comparisons.append({
            "case_id": key[0], "route": key[1], "question": question, "candidate": candidate,
            "historical_final_status": record["final_status"], "historical_reason": record.get("reason"),
            "before": before, "after_offline": projected, "retrieval_chunk_ids": [h["chunk_id"] for h in hits],
            "real_new_requests": 0, "independent_human_review": "pending",
        })
    return comparisons


def protocol_cap():
    prior = read_json(DIAGNOSIS / "request_budget.json")["events"]
    return max(0, min(MAX_REQUESTS, LIMIT - sum(e["status"] != "not_delivered" for e in prior)))


def charged_requests(events):
    return sum(e["kind"] == "request" and e["delivery"] != "not_delivered" for e in events)


def saved_events(path):
    events = read_jsonl(path) if path.is_file() else []
    if any(e["kind"] == "request" and e["status"] == "in_flight" for e in events):
        raise ValueError("A prior run has an incomplete request record; preserve it and stop")
    return events


class RunBudget:
    def __init__(self, client, events, path, limit):
        self.client, self.events, self.path, self.limit = client, events, path, limit
        self.model_name, self.http = client.model_name, client.http
        self.case = None

    @property
    def remaining(self):
        return self.limit - charged_requests(self.events)

    def log(self, event):
        self.events.append(event)
        write_jsonl(self.path, self.events)

    def structured(self, messages, schema, **kwargs):
        if self.remaining < 1:
            raise ValueError("Protocol request budget exhausted")
        props = schema["properties"]
        role = "generate" if "evidence_signal" in props else "verify" if "coverage" in props else "verify_supplement"
        if role == "verify_supplement" and any(
            e["kind"] == "request" and e["role"] == role and e["delivery"] != "not_delivered" for e in self.events
        ):
            raise ValueError("Protocol supplemental request budget exhausted")
        event = {"kind": "request", "case_id": self.case[0], "route": self.case[1], "role": role,
                 "delivery": "unknown", "status": "in_flight"}
        self.log(event)
        try:
            output = self.client.structured(messages, schema, **kwargs)
        except OllamaError as exc:
            event.update(status="failed", http_status=exc.http_status)
            if exc.http_status is not None:
                event["delivery"] = "delivered"
            elif type(exc.__cause__).__name__ == "ConnectError":
                event["delivery"] = "not_delivered"
            raise
        else:
            event.update(status="completed", delivery="delivered", http_status=output.get("http_status"))
            return output
        finally:
            write_jsonl(self.path, self.events)


def live_plan(cases, records, index, catalog, count, path, debug):
    existing = saved_events(path)
    retest = saved_events(path.with_name(D02_RETEST))
    cap = protocol_cap() - charged_requests(retest)
    done = {(e["case_id"], e["route"]) for e in existing if e["kind"] == "result"}
    stopped = any(e["kind"] == "result" and e["prediction"]["status"] in {"refused", "error"}
                  for e in existing)
    with OllamaClient(timeout=180) as model:
        budget = RunBudget(model, existing, path, cap)
        pending = [item for item in PLAN if item[:2] not in done] if not stopped else []
        for ordinal, (case_id, route, generate) in enumerate(pending):
            key = case_id, route
            cost = 2 if generate else 1
            if budget.remaining < cost:
                break
            base_reserved = sum(2 if need_generation else 1 for _, _, need_generation in pending[ordinal:])
            supplement = budget.remaining > base_reserved and not any(
                e["kind"] == "request" and e["role"] == "verify_supplement" and e["delivery"] != "not_delivered"
                for e in existing
            )
            case, record = cases[case_id], records[key]
            hits = input_hits(case, key, record, index, catalog)
            budget.case = key
            offset = len(existing)
            result = answer(index, case["question"], hits, count, budget, debug=debug,
                            draft=None if generate else record["candidate"], allow_supplement=supplement)
            requests = [e for e in existing[offset:] if e["kind"] == "request"]
            blocked = bool(requests) and all(e["delivery"] == "not_delivered" for e in requests)
            budget.log({"kind": "blocked" if blocked else "result", "case_id": case_id, "route": route,
                        "reused_candidate": None if generate else record["candidate"],
                        "retained_inputs": [h["chunk_id"] for h in hits], "prediction": result})
            if blocked or result["status"] in {"refused", "error"}:
                break
        requests = [e for e in existing + retest if e["kind"] == "request"]
        final = [e for e in existing if e["kind"] == "result"]
        if not path.is_file():
            write_jsonl(path, existing)
        return {
            "attempted": len(requests), "delivered": sum(e["delivery"] == "delivered" for e in requests),
            "failed": sum(e["status"] == "failed" for e in requests),
            "supplemental_attempted": sum(e["role"] == "verify_supplement" for e in requests),
            "remaining": budget.remaining,
            "results": [{"case_id": e["case_id"], "route": e["route"],
                         "status": e["prediction"]["status"], "reason": e["prediction"].get("reason"),
                         "citation_count": len(e["prediction"]["citations"])} for e in final],
            "pending": [list(t[:2]) for t in PLAN if t[:2] not in {(e["case_id"], e["route"]) for e in final}],
        }


def retest_d02_oracle(cases, records, index, catalog, count, ledger, debug):
    """Verify the original D02 candidate once and charge the shared protocol budget."""
    path = ledger.with_name(D02_RETEST)
    history = saved_events(ledger)
    events = saved_events(path)
    key = ("D02", "oracle")
    original = next((e for e in reversed(history) if e["kind"] == "result"
                     and (e["case_id"], e["route"]) == key), None)
    if not original or original["prediction"].get("reason") != "citation_verification_failed":
        raise ValueError("The archived D02 Oracle citation failure is required for this retest")

    cap = protocol_cap() - charged_requests(history)
    already_recorded = bool(events)
    if not already_recorded:
        if cap < 1:
            raise ValueError("Protocol request budget exhausted")
        case, record = cases[key[0]], records[key]
        hits = input_hits(case, key, record, index, catalog)
        retained = [hit["chunk_id"] for hit in hits]
        candidate = record["candidate"]
        if retained != original["retained_inputs"] or candidate != original["reused_candidate"]:
            raise ValueError("D02 Oracle candidate or evidence differs from the archived request")
        with OllamaClient(timeout=180) as model:
            budget = RunBudget(model, events, path, 1)
            budget.case = key
            result = answer(index, case["question"], hits, count, budget, debug=debug,
                            draft=candidate, allow_supplement=False)
            budget.log({"kind": "result", "case_id": key[0], "route": key[1],
                        "retained_inputs": retained, "reused_candidate": candidate, "prediction": result,
                        "independent_human_review": "pending"})

    requests = [e for e in events if e["kind"] == "request"]
    outcome = next((e["prediction"] for e in reversed(events) if e["kind"] == "result"), {})
    return {
        "case_id": key[0], "route": key[1], "already_recorded": already_recorded,
        "attempted": len(requests), "delivered": sum(e["delivery"] == "delivered" for e in requests),
        "failed": sum(e["status"] == "failed" for e in requests),
        "remaining": cap - charged_requests(events), "status": outcome.get("status", "incomplete"),
        "reason": outcome.get("reason"), "citation_count": len(outcome.get("citations", [])),
        "output": str(path),
    }


def protected_inputs():
    files = [DIAGNOSIS / name for name in (
        "rag_failure_analysis.md", "rag_diagnostic_cases.jsonl", "rag_diagnostic_results.jsonl",
        "request_budget.json",
    )]
    files.extend(path for name in REVIEW_ARTIFACTS if (path := Path(name)).is_file())
    files += [CAMPAIGN / name for name in (
        "chunks.jsonl", "chunking_report.json", "index_manifest.json", "embedding_cache.sqlite3",
        "model_diagnostic_full.jsonl", "rag_smoke.jsonl", "rag-adaptation/rag_adaptation_smoke.jsonl",
    ) if (CAMPAIGN / name).is_file()]
    files.extend(p for p in sorted((CAMPAIGN / "qdrant").rglob("*")) if p.is_file() and p.name != ".lock")
    return {str(p): list(digest(p)) for p in files}


def check_protected_inputs(frozen, current):
    changed = {name for name in frozen.keys() | current.keys() if frozen.get(name) != current.get(name)}
    changed_inputs = sorted(changed - REVIEW_ARTIFACTS)
    if changed_inputs:
        names = ", ".join(Path(name).name for name in changed_inputs)
        raise ValueError(f"Frozen diagnostic inputs changed: {names}")
    return {Path(name).name for name in changed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("offline", "live"), required=True)
    parser.add_argument("--qwen-tokenizer", type=Path, required=True)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--retry-d02-oracle", action="store_true",
                        help="Verify the archived D02 Oracle candidate once using the remaining shared budget.")
    args = parser.parse_args()
    if args.retry_d02_oracle and args.phase != "live":
        parser.error("--retry-d02-oracle requires --phase live")
    OUTPUTS.mkdir(exist_ok=True)
    with corpus_lock(OUTPUTS):
        stamp = OUTPUTS / "protected_inputs.json"
        state = protected_inputs()
        review_changes = set()
        if stamp.is_file():
            review_changes = check_protected_inputs(read_json(stamp), state)
        else:
            write_json(stamp, state)
        count = TokenCounter(args.qwen_tokenizer)
        data = load_inputs()
        if args.phase == "offline":
            rows = replay_all(*data, count)
            write_jsonl(OUTPUTS / REPLAY, rows)
            if not (OUTPUTS / LIVE).is_file():
                write_jsonl(OUTPUTS / LIVE, [{"kind": "plan", "status": "pending", "planned_routes": PLAN}])
            summary = {"offline_rows": len(rows), "real_requests": 0}
        else:
            if not (OUTPUTS / REPLAY).is_file():
                raise ValueError("Run offline replay before live")
            run = retest_d02_oracle if args.retry_d02_oracle else live_plan
            summary = run(*data, count, OUTPUTS / LIVE, args.debug)
        review_changes.update(check_protected_inputs(state, protected_inputs()))
        if review_changes:
            summary["review_files_changed"] = sorted(review_changes)
        print(json.dumps(summary, ensure_ascii=False))
        if args.retry_d02_oracle:
            return 1 if summary["status"] in {"error", "incomplete"} else 0
        return 1 if args.phase == "live" and summary["failed"] and not summary["results"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
