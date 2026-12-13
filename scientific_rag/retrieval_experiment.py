"""Small, read-only retrieval experiments on explicitly selected cases."""

import argparse
from dataclasses import replace
import hashlib
from pathlib import Path
from time import perf_counter

from ingestion.parser_runner import read_json, write_json
from qa_generation.review_feedback import read_jsonl

from .hybrid import BM25, RetrievalConfig, RetrievalPipeline
from .research_agent import CAMPAIGN, DATA, ROOT, active_assets, local_tools
from .dense import encode_cached

FORMAL = DATA / "campaign-v030/formal-evaluation"
AUDIT_FILES = ("evaluation_manifest.json", "evaluation_manual_review.jsonl", "evaluation_blind_review.jsonl",
               "evaluation_predictions.jsonl", "evaluation_retrieval.jsonl", "evaluation_metrics.json",
               "V0.3.0_BLIND_REVIEW.html")


def fingerprints(paths):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def covers(wanted, candidates):
    return any(c["version_id"] == wanted["version_id"] and c["page_number"] == wanted["page_number"]
               and c["pdf_sha256"] == wanted["pdf_sha256"] and c["char_start"] <= wanted["char_start"]
               and c["char_end"] >= wanted["char_end"] for c in candidates)


def manual_status():
    reviews = list(read_jsonl(FORMAL / "evaluation_manual_review.jsonl"))
    blind = list(read_jsonl(FORMAL / "evaluation_blind_review.jsonl"))
    pending = sum(row["rating"] == "pending_manual" for row in blind)
    return {"questions": len(reviews), "blind_responses": len(blind), "pending_blind_ratings": pending,
            "question_review_states": sorted({str(row.get("independent_human_review")) for row in reviews})}


def measure(tools, case):
    question = case["question"]
    paper = case.get("versions", [None])[0] if len(case.get("versions", ())) == 1 else None
    start = perf_counter()
    hits = tools.retrieve_hits(question, paper, 5)
    retrieved = perf_counter()
    from .evidence_first import evidence_registry

    registry, skips = evidence_registry(tools.index, question, hits, tools.count)
    assembled = tools.assembled(question, hits, registry, skips)
    elapsed = perf_counter()
    references = [row["source"] for row in case.get("reference_evidence", ())]
    candidate_refs = [{"version_id": ref["version_id"], "page_number": ref["page_number"],
                       "pdf_sha256": ref["artifact_sha256"], "char_start": ref["char_start"], "char_end": ref["char_end"]}
                      for hit in hits for ref in hit["refs"]]
    evidence_refs = [ref for entry in registry for ref in entry["sources"]]
    reached = sum(covers(ref, candidate_refs) for ref in references)
    admitted = sum(covers(ref, evidence_refs) for ref in references)
    return {"hits": len(hits), "paper_count": len({row["version_id"] for row in hits}),
            "registry": len(registry), "input_tokens": assembled["input_tokens"], "schema_tokens": assembled["schema_tokens"],
            "dev_reference_spans": len(references), "candidate_span_hits": reached if references else None,
            "registry_span_hits": admitted if references else None,
            "candidate_chunks_in_registry": len({entry["chunk_id"] for entry in registry}),
            "retrieval_seconds": retrieved - start, "assembly_seconds": elapsed - retrieved}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/retrieval_v04.json")
    parser.add_argument("--cases", type=Path, default=CAMPAIGN / "frozen_cases.json")
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reranker", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    cases = {case["id"]: case for case in read_json(args.cases)}
    selected = [cases[case_id] for case_id in args.ids]
    if any(len(case.get("versions", ())) > 1 for case in selected):
        parser.error("Use single-paper or corpus-wide retrieval cases for this control experiment")
    snapshot, index_root = active_assets()
    files = [FORMAL / name for name in AUDIT_FILES] + [snapshot / "manifest.json", index_root / "index_manifest.json", args.cases]
    before = fingerprints(files)
    args.output.mkdir(parents=True, exist_ok=False)
    base = RetrievalConfig.load(args.config)
    hybrid = replace(base, mode="hybrid", reranker=None, context_optimization=False, feedback=False, rewrites=0)
    arms = {"R0": None, "Dense20": RetrievalConfig(mode="dense"), "R1": hybrid, "R2": replace(hybrid, rewrites=2)}
    arms["R2-context"] = replace(arms["R2"], context_optimization=True)
    if args.reranker and args.reranker.is_dir():
        arms["R3"] = replace(arms["R2"], reranker=str(args.reranker), context_optimization=True)
    data = {"snapshot": snapshot.name, "collection": read_json(index_root / "index_manifest.json")["collection"],
            "manual_status": manual_status(), "human_gold": None, "recall_mrr_ndcg": None, "llm_requests": 0,
            "R3": "enabled" if "R3" in arms else "missing_local_model",
            "R4": "requires_verified_live_feedback", "cases": {}}
    with local_tools(snapshot, index_root, args.output, needs_dense=True, device=args.device) as tools:
        start = perf_counter()
        sparse = BM25(tools.catalog, tools.index)
        data["bm25_build_seconds"] = perf_counter() - start
        data["bm25_chunks"] = len(sparse.rows)
        pipelines = {name: (RetrievalPipeline(config, tools.dense, tools.catalog, tools.index, cache=tools.query_cache,
                                            sparse=sparse if config.mode == "hybrid" else None) if config else None)
                     for name, config in arms.items()}
        queries = list(dict.fromkeys(query for case in selected
                                     for query in pipelines["R2"].rewriter.queries(case["question"], 2)))
        start = perf_counter()
        for query in queries:
            encode_cached(tools.query_cache, tools.dense.encoder, [query])
        data["query_warmup_seconds"] = perf_counter() - start
        data["query_warmup_count"] = len(queries)
        for case in selected:
            data["cases"][case["id"]] = {}
            for name, pipeline in pipelines.items():
                tools.retrieval = pipeline
                data["cases"][case["id"]][name] = measure(tools, case)
            write_json(args.output / "retrieval.json", data)
    data["frozen_files_unchanged"] = fingerprints(files) == before
    write_json(args.output / "retrieval.json", data)
    if not data["frozen_files_unchanged"]:
        raise RuntimeError("An input archive changed during the experiment")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
