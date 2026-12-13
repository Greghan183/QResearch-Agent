"""Replay the three V0.4 development cases using only cached query embeddings."""

import argparse
from dataclasses import asdict
from pathlib import Path
from shutil import copy2
from time import perf_counter

from ingestion.parser_runner import read_json, write_json
from scientific_rag.answer import INPUT
from scientific_rag.evidence_first import evidence_registry
from scientific_rag.hybrid import BM25, RetrievalConfig, reciprocal_rank, WORD
from scientific_rag.query_rewrite import QueryRewriter
from scientific_rag.rerank import prepare
from scientific_rag.research_agent import CAMPAIGN, active_assets, local_tools
from scientific_rag.retrieval_experiment import AUDIT_FILES, FORMAL, fingerprints

IDS = ("QEC-01", "QSV-01", "QSV-02")


def interval(wanted, source):
    if all(wanted[key] == source[key] for key in ("version_id", "page_number")) and (
            wanted["pdf_sha256"] == source.get("artifact_sha256", source.get("pdf_sha256"))):
        start, end = max(wanted["char_start"], source["char_start"]), min(wanted["char_end"], source["char_end"])
        if start < end:
            return [start, end]
    return None


def complete(wanted, refs):
    return any(interval(wanted, row) == [wanted["char_start"], wanted["char_end"]] for row in refs)


def ranking(rows, wanted):
    return [{"rank": rank, "chunk_id": row["chunk_id"]} for rank, row in enumerate(rows, 1)
            if complete(wanted, row["refs"])]


def describe(row):
    return {"chunk_id": row["chunk_id"], "section": row["section"], "pages": row["page_numbers"],
            "text_excerpt": row["text"][:360]}


def evaluate(tools, question, rows, references):
    events = []

    def observe(hit, group, decision, **detail):
        components = detail.pop("components", group)
        for number, wanted in enumerate(references, 1):
            overlap = [segment for ref in components if (segment := interval(wanted, ref))]
            if overlap:
                events.append({"reference": number, "chunk": hit["chunk_id"], "candidate_rank": hit["rank"],
                               "decision": decision, "overlap": overlap, "complete": complete(wanted, components), **detail})

    rows = [{**row, "rank": rank} for rank, row in enumerate(rows, 1)]
    start = perf_counter()
    registry, skipped = evidence_registry(tools.index, question, rows, tools.count, audit=observe)
    packed = tools.assembled(question, rows, registry, skipped)
    entries = []
    for number, wanted in enumerate(references, 1):
        admitted = [entry["citation_id"] for entry in registry if complete(wanted, entry["sources"])]
        entries.append({"reference": number, "ranks": ranking(rows, wanted), "registered": admitted,
                        "decisions": [event for event in events if event["reference"] == number]})
    return {"candidate_count": len(rows), "candidate_order": [row["chunk_id"] for row in rows],
            "registry_size": len(registry), "registry_chunks": [entry["chunk_id"] for entry in registry],
            "input_tokens": packed["input_tokens"], "schema_tokens": packed["schema_tokens"], "skips": skipped,
            "assembly_seconds_including_audit": perf_counter() - start, "references": entries}


def trace_case(tools, case, config, sparse, rewriter, variants):
    question = case["question"]
    filters = {"version_id": case["versions"][0]}
    references = [row["source"] for row in case["reference_evidence"]]
    start = perf_counter()
    d5 = tools.dense.retrieve(question, top_k=5, filters=filters, query_cache=tools.query_cache)
    t5 = perf_counter() - start
    queries = rewriter.queries(question, 2)
    lists, query_rows = [], []
    for query in queries:
        start = perf_counter()
        dense = tools.dense.retrieve(query, top_k=20, filters=filters, query_cache=tools.query_cache)
        dense_seconds = perf_counter() - start
        start = perf_counter()
        bm25 = sparse.search(query, 20, filters)
        sparse_seconds = perf_counter() - start
        lists.extend((dense, bm25))
        query_rows.append({"text": query, "length": len(query), "sparse_terms": sorted(set(WORD.findall(query.casefold()))),
                           "dense": [describe(row) for row in dense], "bm25": [describe(row) for row in bm25],
                           "dense_seconds": dense_seconds, "bm25_seconds": sparse_seconds})
    d20, bm25 = lists[:2]
    start = perf_counter()
    c_all = reciprocal_rank(lists[:2], config.rrf_k, 40)
    c = c_all[:20]
    c_seconds = perf_counter() - start
    start = perf_counter()
    r2_all = reciprocal_rank(lists, config.rrf_k, sum(map(len, lists)))
    r2 = r2_all[:20]
    r2_seconds = perf_counter() - start
    context = [{**row, "context_priority": rank <= 5}
               for rank, row in enumerate(prepare(question, r2, diversify=True), 1)]
    arms = {"A": (d5, t5), "B": (d20, query_rows[0]["dense_seconds"]),
            "C": (c, query_rows[0]["dense_seconds"] + query_rows[0]["bm25_seconds"] + c_seconds),
            "R2": (r2, sum(x["dense_seconds"] + x["bm25_seconds"] for x in query_rows) + r2_seconds),
            "R2-context": (context, None)}
    if variants:
        from scientific_rag.hybrid import RetrievalPipeline

        for name, settings in variants.items():
            pipeline = RetrievalPipeline(settings, tools.dense, tools.catalog, tools.index, cache=tools.query_cache, sparse=sparse)
            start = perf_counter()
            rows = pipeline.retrieve(question, filters=filters)
            arms[name] = (rows, perf_counter() - start)
    catalog = [row for row in tools.catalog.values() if row["version_id"] == filters["version_id"]]
    spans = []
    for wanted in references:
        spans.append({
            "source": wanted, "snapshot_source_matches": wanted["evidence_id"] in tools.index.evidence,
            "index_chunks": [{"chunk_id": row["chunk_id"], "complete": complete(wanted, row["refs"]),
                              "overlap": [segment for ref in row["refs"] if (segment := interval(wanted, ref))]}
                             for row in catalog if any(interval(wanted, ref) for ref in row["refs"])],
            "dense5": ranking(d5, wanted), "bm25_original": ranking(bm25, wanted),
            "rrf_before_cut": ranking(c_all, wanted), "rewrite_rrf_before_cut": ranking(r2_all, wanted),
            "query_ranks": [{"dense": ranking(dense, wanted), "bm25": ranking(sparse_rows, wanted)}
                            for dense, sparse_rows in zip(lists[::2], lists[1::2], strict=True)],
        })
    results = {}
    for name, (rows, seconds) in arms.items():
        results[name] = {**evaluate(tools, question, rows, references), "retrieval_seconds": seconds}
    return {"question": question, "filters": filters, "queries": query_rows, "spans": spans,
            "arms": results, "candidate_samples": {name: [describe(row) for row in rows[:6]]
                                                   for name, (rows, _) in arms.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", action="store_true")
    args = parser.parse_args()
    input_file = CAMPAIGN / "frozen_cases.json"
    cases = {case["id"]: case for case in read_json(input_file)}
    snapshot, index = active_assets()
    config = RetrievalConfig()
    variants = {}
    if args.variants:
        from dataclasses import replace

        variants = {"D": replace(config, dense_weight=0.7, sparse_weight=0.3),
                    "E": replace(config, dense_anchor_count=5)}
    files = [FORMAL / name for name in AUDIT_FILES]
    files.extend((input_file, snapshot / "manifest.json", index / "index_manifest.json", args.cache))
    baseline = CAMPAIGN.parent / "v04-enhance"
    files.extend(sorted(baseline.glob("*.json")))
    before = fingerprints(files)
    args.output.mkdir(parents=True, exist_ok=False)
    copy2(args.cache, args.output / "embedding_cache.sqlite3")
    result = {"snapshot": snapshot.name, "context_tokens": 4096, "generation_prompt_limit": INPUT - 768,
              "llm_requests": 0, "configs": {name: asdict(settings) for name, settings in variants.items()}, "cases": {}}
    with local_tools(snapshot, index, args.output, needs_dense=True) as tools:
        def require_cache(texts):
            raise RuntimeError(f"{len(texts)} query embeddings absent from the existing cache")

        tools.dense.encoder.encode = require_cache
        sparse = BM25(tools.catalog, tools.index)
        rewriter = QueryRewriter()
        for case_id in IDS:
            result["cases"][case_id] = trace_case(tools, cases[case_id], config, sparse, rewriter, variants)
            write_json(args.output / "lifecycles.json", result)
        result["embedding_stats"] = tools.dense.encoder.stats
    result["protected_hashes_unchanged"] = fingerprints(files) == before
    assert result["protected_hashes_unchanged"]
    write_json(args.output / "lifecycles.json", result)


if __name__ == "__main__":
    main()
