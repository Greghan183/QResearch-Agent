"""Audit new citation contexts against frozen diagnostic retrievals without model calls."""

import argparse
from collections import Counter
import json
from pathlib import Path

from ingestion.parser_runner import write_json
from ingestion.repository import corpus_lock
from ingestion.storage import write_jsonl
from .answer import tokens
from .chunks import TokenCounter
from .diagnostic_suite import coverage
from .evidence_first import evidence_registry, generation_prompt, public_evidence
from .protocol_check import CAMPAIGN, D02_RETEST, LIVE, OUTPUTS, charged_requests, input_hits, load_inputs, protocol_cap, saved_events


def audit(count):
    cases, records, index, catalog = load_inputs()
    rows = []
    for key, record in records.items():
        case = cases[key[0]]
        hits = input_hits(case, key, record, index, catalog)
        registry, skipped = evidence_registry(index, case["question"], hits, count)
        # The gold spans are used only after all prompt inputs have been built.
        gold = case["gold_evidence"]
        retrieved = [ref for hit in hits for ref in hit["refs"]]
        exposed = [ref for item in registry for ref in item["refs"]]
        rows.append({
            "case_id": key[0], "route": key[1], "snapshot_id": index.snapshot,
            "retrieval_chunk_ids": [hit["chunk_id"] for hit in hits],
            "registry": [public_evidence(item) for item in registry],
            "skipped": skipped, "generation_input_tokens": tokens(count, generation_prompt(case["question"], registry)),
            "coverage": {"registered_gold_spans": len(gold), "retrieved": coverage(gold, retrieved)["covered"],
                         "prompt": coverage(gold, exposed)["covered"]},
            "historical_candidate": record["candidate"], "historical_status": record["final_status"],
            "historical_reason": record.get("reason"),
            "new_model_results": {"A": "pending", "B": "pending", "C": "pending"},
            "independent_human_review": "pending",
        })
    supply = saved_events(OUTPUTS / LIVE) + saved_events(OUTPUTS / D02_RETEST)
    return rows, {
        "mode": "offline_context_audit", "routes": len(rows), "new_model_requests": 0,
        "existing_protocol_remaining": protocol_cap() - charged_requests(supply),
        "registry_units_by_route": {f'{row["case_id"]}/{row["route"]}': len(row["registry"]) for row in rows},
        "prompt_gold_coverage_by_route": {f'{row["case_id"]}/{row["route"]}': row["coverage"] for row in rows},
        "registry_skipped": dict(sum((Counter(row["skipped"]) for row in rows), Counter())),
        "real_model_metrics": "pending", "independent_human_metrics": "pending",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-tokenizer", required=True, type=Path)
    args = parser.parse_args()
    destination = CAMPAIGN / "evidence-first"
    with corpus_lock(destination):
        rows, report = audit(TokenCounter(args.qwen_tokenizer))
        write_jsonl(destination / "rag_evidence_first_context_audit.jsonl", rows)
        write_json(destination / "rag_evidence_first_context_report.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()

