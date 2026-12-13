"""Recheck frozen V0.3.0 receipts offline. The new coverage vote here is synthetic."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import subprocess

from qa_generation.review_feedback import AB_SNAPSHOT
from qa_generation.evidence_context import EvidenceIndex
from scientific_rag.answer import CONTEXT, REFUSAL, RESERVE, tokens, verification_budget
from scientific_rag.chunks import TokenCounter, load_chunks
from scientific_rag.evidence_first import (
    apply_verdict, evidence_registry, generation_prompt, generation_schema, semantic_request, semantic_verdict,
)
from scientific_rag.evidence_packing import PackingBudget
from scientific_rag.question_contract import build_contract, describe_refusal
from scientific_rag.research_agent import DEFAULT_TOKENIZER, release_result

CASES = {"Q02", "Q04", "Q06", "Q07", "Q09", "Q10", "Q12", "Q16", "Q17", "Q18", "Q19", "Q20"}
DRIFTED = ["answer.py", "dense.py", "evidence_first.py", "verification.py"]
FORMAL = Path("local-runs/campaign-v030/formal-evaluation")
D02 = Path("local-runs/campaign-v030/evidence-first/final-acceptance/d02_first_success.json")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checksum(content):
    return sha256(content).hexdigest()


def integrity(root, search, repositories):
    manifest = load(root / FORMAL / "evaluation_archive_sha256.json")
    mismatches = {}
    for kind in ("formal_files", "protected_frozen_files"):
        mismatches[kind] = []
        for name, expected in manifest[kind].items():
            file = root / name
            if not file.is_file() or checksum(file.read_bytes()) != expected:
                mismatches[kind].append(name)
    refs, matches, candidates = {}, {}, {name: 0 for name in DRIFTED}
    expected_sources = {manifest["protected_frozen_files"]["scientific_rag/" + name]: name for name in DRIFTED}
    blobs = {name: [] for name in DRIFTED}
    scanned = {}
    for repo in repositories:
        git = ["git", "--git-dir", str(repo / ".git")]
        objects = subprocess.check_output([*git, "cat-file", "--batch-all-objects", "--batch-check"]).decode()
        scanned[str(repo)] = 0
        for row in objects.splitlines():
            oid, kind, size = row.split()
            if kind != "blob" or not 1000 <= int(size) <= 200000:
                continue
            scanned[str(repo)] += 1
            data = subprocess.check_output([*git, "cat-file", "blob", oid])
            crlf = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            for mode, content in (("blob", data), ("CRLF checkout", crlf)):
                name = expected_sources.get(checksum(content))
                if name:
                    blobs[name].append(f"{repo}:{oid} [{mode}]")
    for name in DRIFTED:
        key = "scientific_rag/" + name
        expected = manifest["protected_frozen_files"][key]
        matches[name] = []
        for folder in search:
            for file in folder.rglob(name):
                if file.is_file():
                    candidates[name] += 1
                    if checksum(file.read_bytes()) == expected:
                        matches[name].append(str(file))
        for repo in repositories:
            git = ["git", "--git-dir", str(repo / ".git")]
            if str(repo) not in refs:
                log = subprocess.run([*git, "log", "--all", "--reflog", "--format=%H"], capture_output=True, check=True)
                refs[str(repo)] = sorted(set(log.stdout.decode().splitlines()))
            for commit in refs[str(repo)]:
                blob = subprocess.run([*git, "show", commit + ":" + key], capture_output=True)
                if blob.returncode == 0:
                    candidates[name] += 1
                    if checksum(blob.stdout) == expected:
                        matches[name].append(f"{repo}@{commit}:{key} [blob]")
                    elif checksum(blob.stdout.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")) == expected:
                        matches[name].append(f"{repo}@{commit}:{key} [CRLF checkout]")
    return {"manifest_counts": {key: len(manifest[key]) for key in mismatches}, "mismatches": mismatches,
            "source_sha256_matches": matches, "candidate_counts": candidates, "local_git_commits": refs,
            "source_matching_git_blobs": blobs, "git_blobs_scanned": scanned}


def replay(artifact, index, count, locate, key, chunks):
    envelope = load(artifact)
    question, raw = envelope["question"], envelope["prediction"]
    claims = (raw.get("candidate") or {}).get("claims", [])
    contract = build_contract(question)
    if not claims:
        return {"id": key, "archive_reason": raw.get("reason"), "archive_status": raw["status"],
                "candidate": False, "refusal": refusal_explanation(raw, contract)}
    registry = raw["evidence_registry"]
    selected_ids = {cid for claim in claims for cid in claim["evidence"]}
    selected = [{**entry, "refs": [locate(source, index) for source in entry["sources"]], "repair": None}
                for entry in registry if entry["citation_id"] in selected_ids]
    assert not any(entry.get("display_origins") for entry in selected)
    votes = json.loads(next(call["raw_output"] for call in raw["calls"] if call["role"] == "verify"))
    legacy = semantic_verdict(index, question, claims, selected, votes)
    legacy_missing_relation = any("relation" not in vote for vote in votes["claims"])
    simulated = {**votes, "question_coverage": "complete"}
    if key == "D02" and legacy_missing_relation:
        assert all(vote["support"] == "direct" for vote in votes["claims"])
        simulated["claims"] = [{**vote, "relation": "entailed"} for vote in votes["claims"]]
    opt_in = semantic_verdict(index, question, claims, selected, simulated, contract=contract)
    state = {**raw, "status": "refused", "citations": [], "verification_status": "unverified",
             "review_status": "unreviewed", "reason": None}
    state["answer"] = REFUSAL
    versions = sorted({source["version_id"] for item in selected for source in item["sources"]})
    published = release_result(describe_refusal(apply_verdict(state, opt_in), contract), versions, require_all_papers=False)
    generation = generation_prompt(question, registry, contract=contract)
    verifier, schema = semantic_request(question, claims, selected, contract=contract)
    spend = {"generate_prompt": tokens(count, generation), "generate_schema": count(json.dumps(
        generation_schema(registry, contract=contract), ensure_ascii=False, separators=(",", ":"))),
        "verify_prompt": tokens(count, verifier),
        "verify_schema": count(json.dumps(schema, ensure_ascii=False, separators=(",", ":"))),
        "verify_output": verification_budget(len(claims))}
    spend["verify_fits"] = (spend["verify_prompt"] + RESERVE + spend["verify_output"] <= CONTEXT
                            and spend["verify_prompt"] + spend["verify_schema"] + 128 + spend["verify_output"] <= CONTEXT)
    hits = [{**chunks[cid], "rank": rank} for rank, cid in enumerate(envelope["hits"], 1)]
    repacked, skipped = evidence_registry(index, question, hits, count, contract=contract)
    pack_prompt, pack_schema, fits = PackingBudget().check(question, repacked, count, contract=contract)
    assert fits
    retained = {(item["chunk_id"], item["text"]) for item in repacked}
    linked = {"prompt": pack_prompt, "schema": pack_schema, "registry": len(repacked), "skipped": skipped,
              "archived_citations_retained": sorted(item["citation_id"] for item in selected
                                                  if (item["chunk_id"], item["text"]) in retained)}
    return {"id": key, "question": question, "artifact": str(artifact), "archive_status": raw["status"],
            "archived_missing_relation": legacy_missing_relation, "repacked_budget": linked,
            "legacy_identical": legacy == raw["verification"], "legacy_reasons": legacy["reasons"],
            "synthetic_question_coverage": "complete", "new_reasons": opt_in["reasons"],
            "issue_claims": opt_in["claims"], "new_state": published["status"], "new_reason": published["reason"],
            "citations": published["citations"], "budget_historical_registry": spend,
            "refusal": published.get("refusal_explanation"), "followup": published.get("question_followup")}


def refusal_explanation(raw, contract):
    return describe_refusal(raw.copy(), contract).get("refusal_explanation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--search", type=Path, action="append", default=[])
    parser.add_argument("--repo", type=Path, action="append", default=[])
    args = parser.parse_args()
    root = args.root
    spec = importlib.util.spec_from_file_location("import_review", root / "local-runs/v030-ai-assisted-review/import_review.py")
    importer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(importer)
    archive = integrity(root, args.search, args.repo)
    index = EvidenceIndex(root / AB_SNAPSHOT)
    count = TokenCounter(DEFAULT_TOKENIZER)
    report, chunks = load_chunks(root / FORMAL.parent, index)
    assert report["chunks_sha256"] == load(root / FORMAL / "evaluation_manifest.json")["index_manifest"]["chunks_sha256"]
    rows = []
    for line in (root / FORMAL / "evaluation_predictions.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["arm"] == "C" and row["question_id"] in CASES:
            rows.append(replay(root / row["artifact"], index, count, importer.locate, row["question_id"], chunks))
    d02 = load(root / D02)
    artifact = root / d02["artifact"]
    assert checksum(artifact.read_bytes()) == d02["archive_sha256"]
    rows.append(replay(artifact, index, count, importer.locate, "D02", chunks))
    args.output.write_text(json.dumps({"archive": archive, "replays": rows, "model_requests": 0,
                                       "vector_encodings": 0}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
