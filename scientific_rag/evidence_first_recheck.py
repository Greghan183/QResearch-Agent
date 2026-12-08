"""Run one C-layer verification on a saved candidate and its original evidence."""

import argparse
import json
from pathlib import Path

from ingestion.parser_runner import read_json, write_json
from ingestion.repository import corpus_lock
from ingestion.storage import digest
from llm_client import ModelError, OllamaClient
from qa_generation.evidence_context import EvidenceIndex
from qa_generation.review_feedback import AB_SNAPSHOT, read_jsonl
from .chunks import TokenCounter, load_chunks
from .diagnostic_suite import CAMPAIGN
from .evidence_first import candidate_claims, evidence_registry, initial_result, public_evidence, verify_candidate


def archive_inputs(archive, index, catalog, count):
    [saved] = read_jsonl(archive)
    old = saved["prediction"]
    ids = saved["hits"]
    if (saved["snapshot_id"] != index.snapshot or old["layer"] != "C"
            or not ids or len(ids) != len(set(ids))):
        raise ValueError("Expected an archived C-layer candidate for the current frozen snapshot")
    hits = [{**catalog[chunk], "rank": rank} for rank, chunk in enumerate(ids, 1)]
    registry, skipped = evidence_registry(index, saved["question"], hits, count)
    if [public_evidence(item) for item in registry] != old["evidence_registry"] or skipped != old["registry_skipped"]:
        raise ValueError("Reconstructed evidence registry differs from the archived input")
    candidate = old["candidate"]
    claims = candidate_claims(candidate, registry)
    if not claims or claims != candidate["claims"] or candidate["verification_status"] != "unverified":
        raise ValueError("Archived candidate failed the C-layer input checks")
    used = dict.fromkeys(citation_id for claim in claims for citation_id in claim["evidence"])
    indexed = {item["citation_id"]: item for item in registry}
    selected = [indexed[citation_id] for citation_id in used]
    cited = [{"citation_id": item["citation_id"], "sources": item["sources"]} for item in selected]
    if cited != candidate["citations"]:
        raise ValueError("Archived candidate's citations differ from reconstructed evidence")
    return saved, selected


def recheck(archive, output, index, catalog, count, *, debug=False):
    """Persist a separate, single-use request record for each original archive."""
    sha256, size = digest(archive)
    identity = {"name": archive.name, "sha256": sha256, "size": size}
    if output.exists():
        recorded = read_json(output)
        if recorded["source"] != identity:
            raise ValueError("Original archive differs from the existing recheck")
        if recorded["status"] == "in_flight":
            raise ValueError("An incomplete verification attempt is already recorded")
        return recorded, True

    saved, selected = archive_inputs(archive, index, catalog, count)
    if digest(archive) != (sha256, size):
        raise ValueError("Original archive changed while preparing verification")
    result = initial_result("C")
    result.update(candidate=saved["prediction"]["candidate"],
                  evidence_registry=[public_evidence(item) for item in selected])
    with OllamaClient(timeout=180) as model:
        actual = model.identity()
        if any(saved["model"][key] != actual.get(key) for key in ("model", "model_revision")):
            raise ValueError("Installed Ollama model differs from the original run")
        record = {"status": "in_flight", "source": identity, "snapshot_id": index.snapshot,
                  "question": saved["question"], "model": actual, "prediction": result}
        write_json(output, record)
        result = verify_candidate(index, saved["question"], selected, count, model, result, debug=debug)
        record.update(status="completed", prediction=result)
        write_json(output, record)
    return record, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True, help="Original ask_C_*.jsonl in the evidence-first directory")
    parser.add_argument("--qwen-tokenizer", type=Path, required=True)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    base = (CAMPAIGN / "evidence-first").resolve()
    archive = args.artifact.resolve()
    if archive.parent != base or not archive.name.startswith("ask_C_") or archive.suffix != ".jsonl":
        parser.error("--artifact must be an ask_C_*.jsonl directly under local-runs/campaign-v030/evidence-first")
    output = base / "rechecks" / f"{archive.stem}_relation.json"
    try:
        with corpus_lock(output.parent):
            index = EvidenceIndex(AB_SNAPSHOT)
            _, catalog = load_chunks(CAMPAIGN, index)
            record, already_recorded = recheck(archive, output, index, catalog, TokenCounter(args.qwen_tokenizer),
                                               debug=args.debug)
    except (ModelError, OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(1, f"{type(exc).__name__}: {exc}\n")

    result = record["prediction"]
    calls = result["calls"]
    print(json.dumps({
        "status": result["status"], "reason": result.get("reason"), "already_recorded": already_recorded,
        "attempted": sum(call["requested"] for call in calls),
        "verification": result.get("verification"), "citation_count": len(result["citations"]),
        "output": str(output),
    }, ensure_ascii=False))
    return int(result["status"] == "error")


if __name__ == "__main__":
    raise SystemExit(main())

