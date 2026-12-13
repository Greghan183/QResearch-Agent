"""Trace three frozen reference gaps and export any safe manual review samples."""

import argparse
from pathlib import Path
import re
import unicodedata
from unittest.mock import patch

from ingestion.parser_runner import read_json, write_json
from ingestion.storage import digest
from qa_generation.admission import non_body_spans, reference_reasons, span_ref
from qa_generation.evidence_context import EvidenceIndex
from qa_generation import evidence_context
from qa_generation.review_feedback import read_jsonl
from .research_agent import CAMPAIGN, SCALE, active_assets
from .retrieval_experiment import fingerprints

TARGETS = {("2604.27824v1", 4), ("2109.14928v3", 2), ("2109.14928v3", 9)}


def compact(value):
    text = unicodedata.normalize("NFKC", value)
    text = re.sub(r"(?<=[A-Za-z])-\s+(?=[a-z])", "", text)
    return re.sub(r"\s+", "", text).casefold()


def overlaps(entry, target):
    return entry["page_number"] == target["page_number"] and entry["version_id"] == target["version_id"] and (
        entry["char_start"] < target["char_end"] and target["char_start"] < entry["char_end"])


def matched_chunks(rows, target):
    matches = []
    for chunk in rows:
        if chunk["version_id"] != target["version_id"]:
            continue
        refs = [[ref["char_start"], ref["char_end"]] for ref in chunk["refs"] if overlaps(ref, target)]
        if refs:
            matches.append({"chunk_id": chunk["chunk_id"], "matching_ranges": refs,
                            "math_status": chunk["math_status"]})
    return matches


def main():
    import fitz

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    snapshot, index_dir = active_assets()
    index = EvidenceIndex(snapshot)
    cases_path = CAMPAIGN / "frozen_cases.json"
    catalog_path = index_dir / "chunks.jsonl"
    quarantine_path = index_dir / "quarantined_math_chunks.jsonl"
    catalog, quarantine = list(read_jsonl(catalog_path)), list(read_jsonl(quarantine_path))
    paths = [cases_path, catalog_path, quarantine_path, snapshot / "manifest.json", index_dir / "index_manifest.json"]
    before = fingerprints(paths)
    audit, samples = [], []
    for case in read_json(cases_path):
        for reference in case["reference_evidence"]:
            source = reference["source"]
            version, physical_page = source["version_id"], source["page_number"]
            if (version, physical_page) not in TARGETS:
                continue
            parent = index.evidence[source["evidence_id"]]
            lo, hi = source["char_start"], source["char_end"]
            original = parent["text"][lo:hi]
            assert compact(original) == compact(reference["text"])
            pdf = SCALE / "corpus/raw/pdf" / f"{version}.pdf"
            assert digest(pdf)[0] == source["pdf_sha256"]
            before.update(fingerprints([pdf]))
            with fitz.open(pdf) as document:
                direct = document[physical_page - 1].get_text()
            parser_root = SCALE / "corpus/processed/parsers/pymupdf" / version
            candidates = sorted(parser_root.glob("*/*/paper.json"))
            parsed = []
            for artifact in candidates:
                paper = read_json(artifact)
                if paper["pdf_sha256"] != source["pdf_sha256"]:
                    continue
                page = next((item for item in paper["pages"] if item["page_number"] == physical_page), None)
                if page:
                    before.update(fingerprints([artifact]))
                    parsed.append({"artifact": str(artifact), "pdf_identity_matches": paper["pdf_sha256"] == source["pdf_sha256"],
                                   "text_present": compact(original) in compact("\n".join(block.get("text", "") for block in page["blocks"])),
                                   "block_count": len(page["blocks"]), "quality_flags": page["quality_flags"]})
            flagged = [[start, end, reason] for start, end, reason in
                       (*non_body_spans(parent["text"]), *index.risks[version, physical_page])
                       if reason and start < hi and lo < end]
            ref = span_ref(index.make_ref(parent, lo, hi))
            reasons = sorted(reference_reasons(index, ref))
            frozen, held = matched_chunks(catalog, source), matched_chunks(quarantine, source)
            if any(start <= lo and end >= hi for row in held for start, end in row["matching_ranges"]):
                loss = "math_chunk_quarantine"
            elif flagged or reasons:
                loss = "source_region_admission"
            else:
                loss = "needs_chunk_stage_review"
            sample_flags = flagged
            corrected = False
            if flagged and not reasons and all(reason == "TABLE_STRUCTURE_LOSS" and
                                               re.search(r"\bGHZ\b", parent["text"][start:end])
                                               for start, end, reason in flagged):
                case_sensitive_units = re.compile(r"^\s*(?:(?i:table\s+[IVX\d]+[.:])|\S.{0,22}\s+(?:MHz|GHz|kHz|mK|μs|µs|ns)\b)")
                with patch.object(evidence_context, "TABLE", case_sensitive_units):
                    proposed, _ = evidence_context.regions(parent["text"])
                sample_flags = [[start, end, reason] for start, end, reason in (*proposed, *non_body_spans(parent["text"]))
                                if reason and start < hi and lo < end]
                corrected = not sample_flags
            audit.append({"source": source, "raw_pdf_hash_verified": True,
                          "raw_pdf_extract_contains_span": compact(original) in compact(direct),
                          "parsed_artifacts": parsed, "frozen_page_has_exact_span": True,
                          "page_quality": parent["quality_status"], "page_formula_risk": parent["formula_risk"],
                          "region_flags": flagged, "reference_reasons": reasons, "indexed_chunks": frozen,
                          "quarantined_chunks": held, "first_recorded_loss": loss,
                          "case_sensitive_table_probe_cleared": corrected})
            if not sample_flags and not reasons:
                samples.append({"source": ref, "status": "pending_manual", "permitted_use": "ordinary_text",
                                "math_status": "unverified_math_risk" if parent["formula_risk"] else "ordinary_text",
                                "path": "case_sensitive_table_probe" if corrected else "independent_reference_sample"})
    assert len(audit) == 3
    args.output.mkdir(parents=True, exist_ok=False)
    unchanged = before == fingerprints(Path(name) for name in before)
    write_json(args.output / "coverage.json", {"cases": audit, "protected_hashes_unchanged": unchanged})
    write_json(args.output / "repair_samples.json", samples)
    if not unchanged:
        raise RuntimeError("An index audit input changed")


if __name__ == "__main__":
    main()
