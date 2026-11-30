"""Build and verify the local, provenance-preserving V0.2.6 corpus."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory

from .corpus_quality import (
    FORMULA, PROFILES, associate_equations, classify_page, formula_sequence_agreement, usable_box,
)
from .models import json_text, split_version
from .parser_audit import cautious_candidate
from .parser_benchmark import find_results
from .parser_runner import DEFAULT_CORPUS, PAPERS, read_json, read_paper, write_json
from .parsers.schema import SCHEMA_VERSION as PARSER_SCHEMA, fingerprint
from .repository import corpus_lock
from .storage import digest, local_path, write_jsonl

SCHEMA_VERSION = "2.0"
POLICY_VERSION = "1.0"
DATA_FILES = ("documents.jsonl", "equations.jsonl", "review_queue.jsonl", "rejected_records.jsonl")


def read_approvals(path):
    records = {}
    if path is None:
        return records
    with path.open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                candidate_id = item["candidate_id"]
                decision = item["decision"]
                if not isinstance(candidate_id, str) or not candidate_id.strip():
                    raise ValueError("missing candidate_id")
                if candidate_id in records:
                    raise ValueError("duplicate candidate_id")
                if decision not in ("approved", "rejected") or not present(item.get("reviewer")):
                    raise ValueError("valid decision and reviewer required")
                if not present(item.get("reason")):
                    raise ValueError("reason is required")
                if decision == "approved" and not present(item.get("verified_latex")):
                    raise ValueError("approved formula needs verified_latex")
                records[candidate_id] = item
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError(f"Invalid review line {number}: {exc}") from exc
    return records


def present(value):
    return isinstance(value, str) and bool(value.strip())


def provenance(parsed, run, paper):
    key = run["key"]
    if (
        parsed["parser_name"] != run["backend"] or parsed["version_id"] != run["version_id"]
        or parsed["version_id"] != paper["version_id"] or parsed["paper_id"] != paper["arxiv_id"]
        or parsed["pdf_sha256"] != run["pdf_sha256"]
        or key["pdf_sha256"] != run["pdf_sha256"] or key["backend"] != run["backend"]
        or key["version_id"] != run["version_id"] or key["schema_version"] != PARSER_SCHEMA
        or parsed["parser_version"] != key["version"]
        or parsed["parser_config_hash"] != fingerprint(key)
        or parsed["schema_version"] != PARSER_SCHEMA
        or parsed["processed_pages"] != run["processed_pages"]
        or parsed["requested_pages"] != key["requested_pages"]
        or parsed["parse_status"] != run["status"]
    ):
        raise ValueError(f"Inconsistent parser provenance for {run['version_id']} and {run['backend']}")
    page_numbers = [page["page_number"] for page in parsed["pages"]]
    if (
        page_numbers != parsed["processed_pages"] or len(set(page_numbers)) != len(page_numbers)
        or any(type(n) is not int or not 1 <= n <= parsed["page_count"] for n in page_numbers)
    ):
        raise ValueError("Inconsistent physical page coverage")
    return {
        "source_type": "pdf", "source_url": paper["source_url"], "pdf_sha256": parsed["pdf_sha256"],
        "parser_name": parsed["parser_name"], "parser_version": parsed["parser_version"],
        "model_identity": key.get("models"), "parser_config_hash": parsed["parser_config_hash"],
        "parser_artifact_sha256": run["files"]["paper.json"][0], "parser_run_path": run["cache_path"],
        "coordinate_system": parsed["coordinate_system"],
    }


def page_documents(paper, parsed, source, profile, specialized_pages):
    for page in parsed["pages"]:
        number = page["page_number"]
        blocks = []
        unknown = False
        for block in sorted(page["blocks"], key=lambda row: row["reading_order"]):
            if not present(block.get("text")):
                continue
            box = block.get("bbox")
            if block["page_number"] != number:
                raise ValueError(f"Wrong page on source block: {block['block_id']}")
            if not usable_box(box, page["width_pt"], page["height_pt"]):
                unknown = True
                box = None
            blocks.append({
                "block_id": block["block_id"], "block_type": block["block_type"], "bbox": box,
                "reading_order": block["reading_order"], "section_path": block["section_path"],
                "source_reference": block["source_reference"], "text": block["text"],
            })
        text = "\n\n".join(block["text"] for block in blocks)
        status, flags = classify_page(text, page["quality_flags"], unknown, profile)
        lookup = {name: number in pages for name, pages in specialized_pages.items()}
        yield {
            "doc_id": f"{paper['document_id']}:p{number}", "paper_id": paper["arxiv_id"],
            "version_id": paper["version_id"], "title": paper["title"], "authors": paper.get("authors", []),
            "published": paper.get("published"), "license": paper.get("license", "unknown"),
            "source": source, "page_number": number,
            "page_size_pt": [page["width_pt"], page["height_pt"]], "rotation": page["rotation"],
            "quality_status": status, "quality_flags": flags, "text": text, "blocks": blocks,
            "parser_coverage": lookup, "evidence_scope": "ordinary_text",
        }


def formula_candidates(paper, parsed, source):
    pages = {page["page_number"]: page for page in parsed["pages"]}
    for item in parsed["equations"]:
        number = item["page_number"]
        page = pages.get(number) if type(number) is int else None
        box = item["bbox"]
        valid = page is not None and usable_box(box, page["width_pt"], page["height_pt"])
        candidate = {
            "paper_id": paper["arxiv_id"], "version_id": paper["version_id"],
            "page_number": item["page_number"] if page else None, "bbox": box if valid else None,
            "block_id": item["block_id"], "source": source,
            "source_reference": item["source_reference"],
            "latex": item["latex"] if present(item.get("latex")) else None,
            "latex_source": item.get("latex_source"),
        }
        # The path is a locator. Moving the verified run must not invalidate a human decision.
        binding = {**candidate, "source": {
            k: v for k, v in source.items() if k not in {"parser_run_path", "parser_run_root"}
        }}
        candidate["candidate_id"] = "eqc-" + fingerprint(binding)
        yield candidate


def evidence_stub(record):
    return {key: record[key] for key in (
        "doc_id", "paper_id", "version_id", "page_number", "source", "quality_status", "quality_flags",
    )}


def benchmark_hints(parser_root, documents):
    """Use an optional frozen benchmark only for prioritizing reviews."""
    path = local_path(parser_root, "reports/parser_benchmark/frozen_samples.json")
    if not path.is_file():
        return {}, None
    index = read_json(path)
    key = index.pop("selection_sha256")
    if fingerprint(index) != key:
        raise ValueError("Frozen benchmark index hash mismatch")
    hints = defaultdict(set)
    for sample in index["equations"]:
        version = sample["version_id"]
        for name in ("mineru", "docling"):
            document = documents.get((name, version))
            if not document or document["pdf_sha256"] != sample["pdf_sha256"]:
                continue
            match = cautious_candidate(document, sample)
            if match and match["candidate_count"] == 1:
                hints[name, version, match["block_id"]].add(sample["sample_id"])
    return hints, key


def categorize_formulas(candidates, approvals):
    by_id = {row["candidate_id"]: row for row in candidates}
    if len(by_id) != len(candidates):
        raise ValueError("Duplicate formula candidate IDs")
    unknown = approvals.keys() - by_id.keys()
    if unknown:
        raise ValueError(f"Review points to absent or superseded parser evidence: {sorted(unknown)[0]}")
    pairs = associate_equations(candidates)
    approved, queue, rejected = [], [], []
    for candidate_id, candidate in sorted(by_id.items()):
        review = approvals.get(candidate_id)
        match = pairs.get(candidate_id)
        partner = by_id[match[0]] if match else None
        comparison = {
            "other_candidate_id": match[0], "bbox_iou": match[1],
            "same_token_sequence": formula_sequence_agreement(candidate, partner),
        } if match else None
        if review and review["decision"] == "approved":
            if candidate["bbox"] is None:
                raise ValueError(f"Cannot approve a formula without verified page geometry: {candidate_id}")
            if partner and approvals.get(match[0], {}).get("decision") == "approved":
                raise ValueError("Approve only one candidate from each associated formula region")
            approved.append({
                **candidate, "equation_id": "eq-" + candidate_id.removeprefix("eqc-"),
                "latex": review["verified_latex"], "latex_source": "human_checked_against_pdf",
                "quality_status": "accepted", "reviewer": review["reviewer"], "review_reason": review["reason"],
                "comparison": comparison, "evidence_scope": "human_reviewed_equation",
            })
        elif review:
            rejected.append({
                **candidate, "record_type": "equation", "quality_status": "rejected",
                "quality_flags": ["explicit_review_rejection"],
                "reviewer": review["reviewer"], "review_reason": review["reason"],
            })
        else:
            flags = ["human_review_needed"]
            if candidate["bbox"] is None:
                flags.append("unverified_formula_location")
            if candidate["latex"] is None:
                flags.append("missing_recognized_latex")
            queue.append({
                **candidate, "record_type": "equation", "quality_status": "needs_review",
                "quality_flags": flags, "comparison": comparison,
            })
    return approved, queue, rejected, len(pairs) // 2


def build_records(corpus, parser_root, versions, profile, approvals):
    manifests, parsed = find_results(corpus, parser_root, versions)
    hints, benchmark_hash = benchmark_hints(parser_root, parsed)
    runs = {(run["backend"], run["version_id"]): run for run in manifests}
    documents, queue, rejected, candidates, inputs, missing = [], [], [], [], [], []
    licenses, coverage = Counter(), Counter()
    for version in sorted(versions):
        primary = parsed.get(("pymupdf", version))
        if not primary:
            missing.append(version)
            continue
        paper, _, pdf_sha = read_paper(corpus, version)
        sources, specialized = {}, {}
        for backend in ("pymupdf", "mineru", "docling"):
            result = parsed.get((backend, version))
            if result is None:
                continue
            if result["pdf_sha256"] != pdf_sha:
                raise ValueError(f"Different source PDF hash for {version} and {backend}")
            source = provenance(result, runs[backend, version], paper)
            sources[backend] = source
            coverage[backend] += len(result["processed_pages"])
            if backend != "pymupdf":
                specialized[backend] = set(result["processed_pages"])
                candidates.extend(formula_candidates(paper, result, source))
        licenses[paper.get("license") or "unknown"] += 1
        inputs.append({
            "paper_id": paper["arxiv_id"], "version_id": version, "pdf_sha256": pdf_sha,
            "expected_pages": primary["page_count"], "processed_pages": primary["processed_pages"],
            "missing_primary_pages": sorted(set(range(1, primary["page_count"] + 1)) - set(primary["processed_pages"])),
            "backend_sources": sources,
        })
        for page in page_documents(paper, primary, sources["pymupdf"], profile, specialized):
            stub = evidence_stub(page)
            if page["quality_status"] == "rejected":
                rejected.append({**stub, "record_type": "page"})
                continue
            if page["quality_status"] == "needs_review":
                queue.append({**stub, "record_type": "page", "review_reason": "text_quality"})
            else:
                documents.append(page)
            if set(page["quality_flags"]) & FORMULA and not page["parser_coverage"].get("mineru"):
                queue.append({
                    **stub, "record_type": "page_formula_routing",
                    "quality_status": "needs_review", "review_reason": "mineru_missing_for_flagged_page",
                })
    if not inputs:
        raise ValueError("No verified PyMuPDF artifacts for the selected corpus")
    if len({p["doc_id"] for p in documents}) != len(documents):
        raise ValueError("Duplicate page document IDs")
    formulas, formula_queue, declined, matches = categorize_formulas(candidates, approvals)
    for row in formula_queue:
        key = row["source"]["parser_name"], row["version_id"], row["block_id"]
        row["benchmark_sample_hints"] = sorted(hints.get(key, ()))
    formula_queue.sort(key=lambda row: (not row["benchmark_sample_hints"], row["candidate_id"]))
    page_statuses = Counter(p["quality_status"] for p in documents + rejected)
    page_statuses["needs_review"] = sum(p["record_type"] == "page" for p in queue)
    manifest = {
        "schema_version": SCHEMA_VERSION, "policy_version": POLICY_VERSION, "profile": profile,
        "scope": "local_pdf_based_corpus", "requested_versions": sorted(versions), "sources": inputs,
        "benchmark_selection_sha256": benchmark_hash,
        "missing_primary_versions": missing, "license_counts": dict(licenses),
        "counts": {
            "papers": len({item["paper_id"] for item in inputs}), "versions": len(inputs),
            "pdf_pages": sum(item["expected_pages"] for item in inputs), "backend_page_counts": dict(coverage),
            "documents": len(documents), "formula_candidates": len(candidates), "equations": len(formulas),
            "withheld_formula_candidates": len(formula_queue),
            "cross_parser_region_pairs": matches, "latex_archive_records": 0,
            "candidates_with_benchmark_hints": sum(bool(row["benchmark_sample_hints"]) for row in formula_queue),
            "page_quality": dict(page_statuses), "review_items": len(queue) + len(formula_queue),
            "rejected_records": len(rejected) + len(declined),
        },
    }
    return (documents, formulas, queue + formula_queue, rejected + declined), manifest


def write_bundle(target, datasets, manifest):
    with corpus_lock(target.parent):
        if target.is_symlink():
            raise ValueError("Corpus target must not be a symbolic link")
        target = local_path(target.parent, target.name)
        paths = {name: bundle_file(target, name) for name in (*DATA_FILES, "manifest.json")}
        with TemporaryDirectory(prefix=".corpus-v2-", dir=target.parent) as staging:
            root = Path(staging)
            files = {}
            for name, records in zip(DATA_FILES, datasets, strict=True):
                write_jsonl(root / name, records)
                sha, size = digest(root / name)
                files[name] = {"sha256": sha, "bytes": size, "records": len(records)}
            body = {**manifest, "files": files}
            body["snapshot_id"] = fingerprint(body)
            write_json(root / "manifest.json", body)
            target.mkdir(exist_ok=True)
            for name, destination in paths.items():
                (root / name).replace(destination)
    return body


def bundle_file(target, name):
    if (target / name).is_symlink():
        raise ValueError(f"Unexpected symbolic link in corpus: {name}")
    return local_path(target, name)


def verify_bundle(target):
    body = read_json(bundle_file(target, "manifest.json"))
    if (
        body.get("schema_version") != SCHEMA_VERSION or set(body["files"]) != set(DATA_FILES)
        or fingerprint({key: value for key, value in body.items() if key != "snapshot_id"}) != body.get("snapshot_id")
    ):
        raise ValueError("Invalid or stale corpus manifest")
    for name, item in body["files"].items():
        path = bundle_file(target, name)
        if digest(path) != (item["sha256"], item["bytes"]):
            raise ValueError(f"Corpus hash or size mismatch: {name}")
    return body


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="read existing verified PDF parser outputs")
    build.add_argument("--data-dir", type=Path, default=DEFAULT_CORPUS)
    build.add_argument("--parser-dir", type=Path, help="root containing processed/parsers")
    build.add_argument("--workspace", type=Path, help="write under this root's exports/v2")
    build.add_argument("--profile", choices=PROFILES, default="standard")
    build.add_argument("--paper", action="append", help="exact arXiv version, repeatable")
    build.add_argument("--approvals", type=Path, help="optional human-reviewed JSONL")
    verify = sub.add_parser("verify", help="verify an exported snapshot offline")
    verify.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            data = verify_bundle(args.directory.resolve())
        else:
            versions = tuple(sorted(set(args.paper or PAPERS)))
            for version in versions:
                split_version(version)
            corpus = args.data_dir.resolve()
            output = (args.workspace or corpus).resolve()
            source = (args.parser_dir or corpus).resolve()
            datasets, manifest = build_records(corpus, source, versions, args.profile, read_approvals(args.approvals))
            exports = local_path(output, "exports")
            data = write_bundle(exports / "v2", datasets, manifest)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError, sqlite3.Error) as exc:
        print(f"Corpus V2: {exc}", file=sys.stderr)
        return 1
    print(json_text({key: data[key] for key in ("profile", "snapshot_id", "counts", "missing_primary_versions")}))
    missing_pages = any(item["missing_primary_pages"] for item in data["sources"])
    return 3 if data["missing_primary_versions"] or missing_pages else 0


if __name__ == "__main__":
    sys.exit(main())
