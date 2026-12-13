"""Offline packing experiments with archived candidates and frozen evidence."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from ingestion.parser_runner import read_json, write_json
from .answer import OUTPUT, RESERVE, tokens, verification_budget
from .chunks import TokenCounter
from .evidence_first import generation_prompt, generation_schema, evidence_registry, semantic_request
from .evidence_packing import PackingBudget
from .research_agent import DATA, CAMPAIGN, DEFAULT_TOKENIZER, active_assets, local_tools
from .retrieval_experiment import AUDIT_FILES, FORMAL, covers, fingerprints, manual_status


def schema_size(count, schema):
    return count(json.dumps(schema, ensure_ascii=False, separators=(",", ":")))


def token_ledger(question, registry, count):
    prompt = generation_prompt(question, registry)
    compact = any(item.get("_compact_prompt") for item in registry)
    fixed = generation_prompt("", [], compact=compact)
    empty = generation_prompt(question, [], compact=compact)
    keys = [{**item, "text": "", "sources": [{**item["sources"][0], "title": ""}], "math_status": ""}
            for item in registry]
    metadata = [{**item, "text": ""} for item in registry]
    empty_count = tokens(count, empty)
    key_count = tokens(count, generation_prompt(question, keys))
    metadata_count = tokens(count, generation_prompt(question, metadata))
    total = tokens(count, prompt)
    base_schema = schema_size(count, generation_schema([]))
    return {"fixed_system": count(fixed[0]["content"]), "fixed_json": count(fixed[1]["content"]),
            "question_marginal": empty_count - tokens(count, fixed),
            "citation_ids_and_evidence_json_marginal": key_count - empty_count,
            "titles_and_math_flags_marginal": metadata_count - key_count,
            "evidence_text_marginal": total - metadata_count,
            "total_prompt": total, "fixed_schema": base_schema,
            "citation_enum_schema_marginal": schema_size(count, generation_schema(registry)) - base_schema,
            "schema": schema_size(count, generation_schema(registry))}


def verify_probe(question, registry, count, budget):
    if not registry:
        return None
    selected = sorted(registry, key=lambda entry: -count(entry["text"]))[:12]
    # Capacity probe, not a scientific claim or a mathematical upper bound on arbitrary text.
    claims = [{"unit": i + 1, "text": "量子" * 160, "evidence": [entry["citation_id"] for entry in selected[i*3:i*3+3]]}
              for i in range(min(4, (len(selected) + 2) // 3))]
    prompt, schema = semantic_request(question, claims, selected)
    prompt_size, format_size = tokens(count, prompt), schema_size(count, schema)
    output = verification_budget(len(claims))
    total = prompt_size + max(RESERVE, format_size + 128) + output
    return {"prompt": prompt_size, "schema": format_size, "output": output,
            "total_with_reserve": total, "fits": total <= budget.context, "selected": len(selected)}


def run_arm(index, question, hits, count, strategy, context, references, dense_ids):
    audit = []

    def observe(hit, group, decision, **details):
        components = details.pop("components", group)
        audit.append({"chunk_id": hit["chunk_id"], "decision": decision, "rank": hit["rank"],
                      "unit": [ref["evidence_id"] for ref in group],
                      "spans": [{"evidence_id": ref.get("parent_evidence_id", ref["evidence_id"]),
                                 "version_id": ref["version_id"], "page_number": ref["page_number"],
                                 "char_start": ref["char_start"], "char_end": ref["char_end"]} for ref in components],
                      **details})

    budget = PackingBudget(context)
    start = perf_counter()
    registry, skipped = evidence_registry(index, question, hits, count, strategy=strategy, budget=budget, audit=observe)
    elapsed = perf_counter() - start
    sources = [source for entry in registry for source in entry["sources"]]
    for source in sources:
        ref = index.make_ref(index.evidence[source["evidence_id"]], source["char_start"], source["char_end"])
        assert ref["artifact_sha256"] == source["pdf_sha256"] and ref["page_number"] == source["page_number"]
    new = [entry for entry in registry if entry["chunk_id"] not in dense_ids]
    retained = [entry for entry in registry if entry["chunk_id"] in dense_ids]
    compact = any(entry.get("_compact_prompt") for entry in registry)
    cost = tokens(count, generation_prompt(question, registry)) - tokens(count, generation_prompt(question, retained, compact=compact))
    return {"context": context, "prompt_limit": budget.prompt_limit, "tokens": token_ledger(question, registry, count),
            "verification_probe": verify_probe(question, registry, count, budget), "registry_size": len(registry),
            "references": [covers(ref, sources) for ref in references], "source_spans_verified": len(sources),
            "new_hybrid_entries": len(new), "new_hybrid_chunks": len({entry["chunk_id"] for entry in new}),
            "new_hybrid_prompt_tokens": cost, "new_hybrid_schema_tokens": schema_size(count, generation_schema(registry))
            - schema_size(count, generation_schema(retained)),
            "distinct_texts": len({" ".join(entry["text"].casefold().split()) for entry in registry}),
            "multi_source_groups": sum(len(entry["sources"]) > 1 for entry in registry),
            "skipped": skipped, "assembly_seconds": elapsed, "unit_audit": audit, "registry": registry}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archived = DATA / "v04-retrieval-diagnosis" / "after.json"
    cases_file = CAMPAIGN / "frozen_cases.json"
    case_map = {case["id"]: case for case in read_json(cases_file)}
    raw = read_json(archived)
    snapshot, index_dir = active_assets()
    assert raw["snapshot"] == snapshot.name
    protected = [FORMAL / name for name in AUDIT_FILES] + [archived, cases_file, snapshot / "manifest.json",
                index_dir / "index_manifest.json", index_dir / "chunks.jsonl"]
    protected.extend((DATA / "v04-enhance").glob("*.json"))
    before = fingerprints(protected)
    args.output.mkdir(parents=True, exist_ok=False)
    output = {"llm_requests": 0, "embeddings": 0, "snapshot": snapshot.name, "manual": manual_status(), "cases": {}}
    queue = []
    with local_tools(snapshot, index_dir, args.output, needs_catalog=True) as tools:
        count = TokenCounter(DEFAULT_TOKENIZER)
        for key, history in raw["cases"].items():
            case = case_map[key]
            assert history["question"] == case["question"]
            question = case["question"]
            refs = [ref["source"] for ref in case["reference_evidence"]]
            dense_order = history["arms"]["B"]["candidate_order"]
            dense_ids = set(dense_order[:5])

            def candidates(name):
                return [{**tools.catalog[chunk], "rank": rank, "original_dense_rank": dense_order.index(chunk) + 1
                         if chunk in dense_order else None}
                        for rank, chunk in enumerate(history["arms"][name]["candidate_order"], 1)]

            rrf = candidates("C")
            arms = {"dense_p0": (candidates("A"), "p0", 4096), "rrf_p0": (rrf, "p0", 4096),
                    "rrf_p1": (rrf, "p1", 4096), "rrf_p2": (rrf, "p2", 4096),
                    "rrf_p2_8192": (rrf, "p2", 8192)}
            hit_counts = {name: sum(covers(ref, [{**source, "pdf_sha256": source["artifact_sha256"]}
                          for hit in hits for source in hit["refs"]]) for ref in refs)
                          for name, (hits, _, _) in arms.items()}
            measured = {name: {**run_arm(tools.index, question, hits, count, strategy, context, refs, dense_ids),
                               "candidate_reference_count": hit_counts[name]}
                        for name, (hits, strategy, context) in arms.items()}
            output["cases"][key] = measured
            for name in ("rrf_p1", "rrf_p2", "rrf_p2_8192"):
                base = measured["dense_p0" if name != "rrf_p2_8192" else "rrf_p2"]["registry"]
                signatures = {tuple(source["span_id"] for source in item["sources"]) for item in base}
                for entry in measured[name]["registry"]:
                    if tuple(source["span_id"] for source in entry["sources"]) not in signatures:
                        queue.append({"case": key, "question": question, "arm": name, "citation_id": entry["citation_id"],
                                      "text": entry["text"], "sources": entry["sources"], "direct_answer": None,
                                      "conditions_complete": None, "adds_information": None,
                                      "supports_claim": None, "refusal_reasonable": None})
            write_json(args.output / "ablation.json", output)
    output["protected_hashes_unchanged"] = before == fingerprints(protected)
    assert output["protected_hashes_unchanged"]
    write_json(args.output / "ablation.json", output)
    write_json(args.output / "manual_queue.json", queue)


if __name__ == "__main__":
    main()
