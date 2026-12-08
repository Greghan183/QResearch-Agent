"""Offline comparison and bounded live acceptance using one existing RAG archive."""

from collections import Counter
import json
import re
from pathlib import Path

import pymupdf

from ingestion.parser_runner import read_json, write_json
from ingestion.storage import digest, write_jsonl
from llm_client import OllamaClient
from qa_generation.admission import answer_units, evaluate, visible
from qa_generation.evidence_context import EvidenceIndex
from qa_generation.review_feedback import read_jsonl
from qa_generation.validation_fix import compact_bindings
from .answer import answer, context_documents
from .chunks import TokenCounter, load_chunks
from .claims import claim_units, classify_fragment, normalize_markdown, normalized_span
from .diagnostics import last_record, replay_hits, saved_draft
from .evidence_repair import adapt_slots
from .verification import NUMERIC, bindings_for, check, scientific_numbers

ARTIFACTS = "rag-adaptation"
QUESTION = "重复测量怎样识别表面码的综合征？"
COUNT_WORDS = {"零": (0, "zero"), "一": (1, "one"), "二": (2, "two"), "两": (2, "two"),
               "三": (3, "three"), "四": (4, "four"), "五": (5, "five"), "六": (6, "six"),
               "七": (7, "seven"), "八": (8, "eight"), "九": (9, "nine"), "十": (10, "ten")}
COUNT = re.compile(r"(?<![零一二两三四五六七八九十百千万])[零一二两三四五六七八九十](?=个|轮|次|维|量子比特|比特)")



def archived_case(args, root):
    archive = root / "model_diagnostic_full.jsonl"
    data = last_record(archive)
    if data["question"] != QUESTION:
        raise ValueError("The adaptation archive is limited to the original surface-code question")
    index = EvidenceIndex(args.snapshot)
    _, catalog = load_chunks(root, index)
    hits = replay_hits(data, catalog)
    if len(hits) != 5:
        raise ValueError("Expected the same five archived chunks")
    count = TokenCounter(args.qwen_tokenizer)
    return data, index, hits, count, saved_draft(data)


def protected_status(outdir):
    path = outdir / "protected_inputs.json"
    if not path.is_file():
        return {"status": "manifest_unavailable"}
    entries = read_json(path)
    changed = sum(not Path(name).is_file() or list(digest(Path(name))) != expected
                  for name, expected in entries.items())
    return {"files": len(entries), "changed_or_missing": changed}


def inspect_pdf(pdf, repairs):
    """Independently corroborate expanded wording against the frozen original PDF."""
    if not pdf:
        return {"status": "pdf_not_supplied"}
    actual_hash, size = digest(pdf)
    matching = {number: r for number, r in repairs.items() if r["refs"][0]["artifact_sha256"] == actual_hash}
    if not matching:
        raise ValueError("Original PDF checksum does not match any repaired evidence")
    checks, pages = [], {}
    with pymupdf.open(pdf) as doc:
        for number, repair in matching.items():
            target = sorted({r["page_number"] for r in repair["refs"]})
            for number_page in {n for p in target for n in (p, p + 1) if n <= doc.page_count}:
                pages[number_page] = doc[number_page - 1].get_text()
            raw = "".join(pages[p] for p in target)
            checks.append({"slot": number, "pages": target, "exact_normalized_sentence_in_pdf":
                           visible(repair["display"]) in visible(raw)})
    if not all(row["exact_normalized_sentence_in_pdf"] for row in checks):
        raise ValueError("Repaired evidence did not match the original PDF extraction")
    return {"status": "verified", "sha256": actual_hash, "bytes": size,
            "pages_inspected": sorted(pages), "repairs": checks}


def verdict_summary(verdict):
    return {
        "status": verdict["status"], "reasons": verdict["reasons"],
        "reviewed_units": verdict["answer_units"], "covered_units": verdict["covered_answer_units"],
        "supported_units": verdict["supported_answer_units"],
        "unsupported_units": sum(c["support_status"] == "unsupported" for c in verdict["claims"]),
        "uncertain_units": sum(c["support_status"] == "uncertain" for c in verdict["claims"]),
        "missing_units": [c["unit"] for c in verdict["claims"] if "UNCOVERED_ANSWER_FACT" in c["reason_codes"]],
    }


def raw_verifier(data):
    raw = next(c for c in data["prediction"]["calls"] if c["role"] == "verify" and c["status"] == "parsed")
    return json.loads(raw["raw_output"])


def audit_offline(args, outdir, data, index, hits, count, draft):
    docs = context_documents(data["question"], hits, count)
    qa = {"question": data["question"], "answer": draft["answer"]}
    normalized = normalize_markdown(qa["answer"])
    units = answer_units(qa["answer"])
    original = [group for doc in docs for group in doc.metadata["groups"]]
    parsed = raw_verifier(data)
    complete = parsed["conditions"] == "complete"
    old_bindings = compact_bindings(parsed, units, original)
    before = evaluate(index, qa, [r for group in original for r in group], old_bindings,
                      validation_method="archived_rag_replay", conditions_complete=complete)
    expected = data["prediction"]["verification"]
    if sorted(expected["reasons"]) != before["reasons"] or expected["supported_units"] != before["supported_answer_units"]:
        raise ValueError("The original verdict did not reproduce")

    slots, repairs = adapt_slots(index, original)
    pdf_check = inspect_pdf(args.pdf, repairs)
    rows, after_units = [], []
    live_units = claim_units(qa["answer"], normalized)
    for unit, previous in zip(units, before["claims"], strict=True):
        start, end = unit["answer_char_start"], unit["answer_char_end"]
        norm = normalized_span(normalized, start, end)
        kind = classify_fragment(norm)
        if kind != "structure_transition":
            after_units.append({**unit, "answer_span": norm, "type": kind})
        origins = [pos for pos in normalized.offsets if start <= pos < end]
        numeric_sources = [
            {"literal": m[0], "value": scientific_numbers(m[0])[0],
             "source_offsets": [origins[m.start()], origins[m.end() - 1] + 1]}
            for m in NUMERIC.finditer(norm)
        ]
        for m in COUNT.finditer(norm):
            value, word = COUNT_WORDS[m[0]]
            numeric_sources.append({"literal": m[0], "value": str(value), "english_count_word": word,
                                    "source_offsets": [origins[m.start()], origins[m.end() - 1] + 1]})
        numeric_sources.sort(key=lambda n: n["source_offsets"])
        rows.append({
            "unit": unit["unit"], "original_text": unit["answer_span"], "normalized_text": norm,
            "original_range": [start, end],
            "normalized_character_origins": origins,
            "unit_type": kind, "original_gate_status": previous["support_status"],
            "overlapping_live_unit_ids": [u["unit"] for u in live_units
                                          if u["answer_char_start"] < end and start < u["answer_char_end"]],
            "original_gate_errors": previous["reason_codes"] if previous["support_status"] != "supported" else [],
            "scientific_numbers": numeric_sources,
        })

    original_by_id = {c["unit"]: c for c in parsed["claims"]}
    bindings, _ = bindings_for(parsed, units, slots)
    after_ids = {u["unit"] for u in after_units}
    after_qa = {**qa, "answer": normalized.text}
    after = check(index, after_qa, after_units, slots, repairs,
                  [b for b in bindings if b["unit"] in after_ids], complete)
    after_by_id = {a["unit"]: a for a in after["claims"]}
    for row in rows:
        bind = original_by_id.get(row["unit"])
        row["model_verification"] = bind if bind else {"status": "omitted"}
        cited_slots = bind["slots"] if bind else []
        row["original_bound_spans"] = [r["evidence_id"] for n in cited_slots for r in original[n - 1]]
        cited_refs = [r for n in cited_slots for r in slots[n - 1]]
        row["adapted_bound_spans"] = [r["evidence_id"] for r in cited_refs]
        row["evidence_ids"] = list(dict.fromkeys(r.get("parent_evidence_id", r["evidence_id"]) for r in cited_refs))
        for number in row["scientific_numbers"]:
            word = number.get("english_count_word")
            number["matching_evidence_ids"] = [
                r["evidence_id"] for r in cited_refs
                if number["value"] in scientific_numbers(visible(r["text"]))
                or (word and re.search(r"\b" + word + r"\b", r["text"], re.I))
            ]
        updated = after_by_id.get(row["unit"])
        row["adapted_gate_status"] = updated["support_status"] if updated else "structure_only"
        row["adapted_gate_errors"] = (updated["reason_codes"]
                                      if updated and updated["support_status"] != "supported" else [])
        corrections = sorted(set(row["original_gate_errors"]) - set(row["adapted_gate_errors"]))
        row["repaired_software_flags"] = corrections if row["original_gate_status"] != "supported" else []
        row["requires_new_review"] = bool(updated and
                                           (updated["support_status"] != "supported" or corrections))
        row["disposition"] = (
            "layout_or_structure_only" if not updated else
            "no_verifier_binding" if not bind else
            "deterministic_correction_pending_semantic_review" if corrections else
            "archived_model_binding_pending_manual_review"
        )
    report = {
        "mode": "offline_legacy_fragment_comparison", "model_requests": 0, "publishable": False,
        "original": verdict_summary(before), "adapted_same_archived_bindings": verdict_summary(after),
        "structure_units": [r["unit"] for r in rows if r["unit_type"] == "structure_transition"],
        "corrected_flags": dict(Counter(f for row in rows for f in row["repaired_software_flags"])),
        "new_gate_errors": sorted(set(after["reasons"]) - set(before["reasons"])),
        "newly_supported_requires_live_review": [
            row["unit"] for row in rows if row["original_gate_status"] != "supported"
            and row["adapted_gate_status"] == "supported"
        ],
        "live_claim_units": live_units,
        "original_pdf_check": pdf_check, "repaired_slots": repairs,
        "protected_inputs": protected_status(outdir),
        "scientific_correctness": "pending_manual",
    }
    write_jsonl(outdir / "claim_replay_comparison.jsonl", rows)
    path = outdir / "rag_adaptation_report.json"
    if path.is_file():
        existing = read_json(path)
        if "live" in existing:
            report["live"] = existing["live"]
            if "citations" in report["live"]:
                report["live"]["citation_count"] = report["live"].pop("citations")
    write_json(path, report)
    return {k: v for k, v in report.items() if k not in {"repaired_slots", "live_claim_units"}}


class RequestBudget:
    def __init__(self, client, remaining=5):
        self.client = client
        self.model_name, self.http = client.model_name, client.http
        self.remaining = remaining

    def structured(self, *args, **kwargs):
        if self.remaining == 0:
            raise ValueError("Adaptation run has no model requests remaining")
        self.remaining -= 1
        return self.client.structured(*args, **kwargs)


def live(args, outdir, data, index, hits, count, draft):
    path = outdir / "rag_adaptation_smoke.jsonl"
    history = read_jsonl(path) if path.is_file() else []
    if any(r["live_model_requests_upper_bound"] for r in history):
        raise ValueError("The archived adaptation case has already run against Ollama")
    records = []
    with OllamaClient(timeout=180) as client:
        budget = RequestBudget(client)
        screened = answer(index, data["question"], hits, count, budget, debug=args.debug, draft=draft)
        records.append({"phase": "archived_draft_verification", "prediction": screened})
        if screened["status"] == "refused":
            fresh = answer(index, data["question"], hits, count, budget, debug=args.debug)
            records.append({"phase": "fresh_generation_and_verification", "prediction": fresh})
        selected = records[-1]["prediction"]
        failed_to_connect = (
            selected.get("error", {}).get("original_type") == "ConnectError"
            and all(c.get("http_status") is None for r in records for c in r["prediction"]["calls"])
        )
        summary = {
            "case": data["question"], "snapshot": index.snapshot, "status": selected["status"],
            "reason": selected.get("reason"), "model_request_attempts": 5 - budget.remaining,
            "live_model_requests_upper_bound": 0 if failed_to_connect else 5 - budget.remaining,
            "scientific_correctness": "pending_manual", "attempts": records,
        }
        write_jsonl(path, [*history, summary])
    report_file = outdir / "rag_adaptation_report.json"
    report = read_json(report_file)
    report["live"] = {k: v for k, v in summary.items() if k != "attempts"}
    report["live"]["citation_count"] = len(selected["citations"])
    write_json(report_file, report)
    return {**{k: v for k, v in selected.items() if k != "calls"}, **report["live"]}


def adaptation(args, root):
    if not args.qwen_tokenizer:
        raise ValueError("--qwen-tokenizer is required")
    outdir = root / ARTIFACTS
    data, index, hits, count, draft = archived_case(args, root)
    if args.phase == "offline":
        return audit_offline(args, outdir, data, index, hits, count, draft)
    if not (outdir / "rag_adaptation_report.json").is_file():
        raise ValueError("Run adaptation --phase offline first")
    return live(args, outdir, data, index, hits, count, draft)
