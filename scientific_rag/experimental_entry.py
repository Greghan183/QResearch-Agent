"""Launch existing QResearch-Agent CLI or Web in a dedicated Scientific RAG process."""
import argparse
from contextvars import ContextVar
from functools import wraps
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
PROFILE = CONFIGS / "scientific_rag_profile.json"
comparison_scope = ContextVar("comparison_scope", default=None)


def activate(profile):
    from qdrant_client.models import FieldCondition, Filter, MatchValue
    from scientific_rag import answer, comparison, dense, evidence_first, evidence_packing, hybrid, research_agent, research_tools, rerank

    context = profile["context"]
    normal_output = profile["ordinary_output"]
    comparison_output = profile["comparison_output"]
    initial_pool, final_pool = profile["initial_top_k"], profile["final_top_k"]
    if (initial_pool, final_pool, context, normal_output, comparison_output) != (30, 5, 8192, 400, 1024):
        raise ValueError("Unexpected Scientific RAG profile values")
    root = Path(os.getenv("QRESEARCH_RERANKER_PATH", profile["reranker"]["path"]))
    for name, expected in profile["reranker"]["files"].items():
        with (root / name).open("rb") as handle:
            if file_digest(handle,"sha256").hexdigest() != expected:
                raise ValueError(f"Reranker artifact identity mismatch: {name}")

    def scoped(function, scope):
        @wraps(function)
        def run(*args, **kwargs):
            state = comparison_scope.set(scope(*args, **kwargs))
            try:
                return function(*args, **kwargs)
            finally:
                comparison_scope.reset(state)
        return run

    class ScientificRetrieval(hybrid.RetrievalPipeline):
        def __init__(self, config, runner, catalog, index, *, cache=None, **kwargs):
            self.runner, self.cache = runner, cache
            self.scorer = rerank.LocalReranker(root, device=profile["reranker"]["device"])

        def retrieve(self, question, *, filters=None, feedback_query=None, broaden=False):
            if feedback_query or broaden or set(filters or {}) - hybrid.FILTERS:
                raise ValueError("Unexpected retrieval scope for Scientific RAG")
            runner = self.runner
            query = dense.encode_cached(self.cache or runner.root, runner.encoder, [question])[0]
            condition = Filter(must=[FieldCondition(key=key, match=MatchValue(value=value))
                                    for key,value in filters.items()]) if filters else None
            points = runner.client.query_points(runner.collection, query=query, query_filter=condition,
                                                limit=initial_pool, with_payload=True).points
            rows = []
            for rank, point in enumerate(points, 1):
                if not math.isfinite(point.score) or runner.expected.get(str(point.id)) != point.payload:
                    raise ValueError("Retrieved Qdrant payload differs from verified source")
                rows.append({**runner.rows[point.payload["chunk_id"]], "original_dense_rank":rank,"score":point.score})
            sorted_rows = rerank.prepare(question,rows,self.scorer)
            return [{**row,"rank":rank,"scientific_initial_candidates":len(rows)}
                    for rank,row in enumerate(sorted_rows[:final_pool],1)]

    def tokenizer_cost(count, messages, schema):
        body = answer.tokens(count, messages)
        framing = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        framing += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return body, count(framing), count(json.dumps(schema,ensure_ascii=False,separators=(",",":")))

    def call(client,count,messages,schema,calls,role,*,output_budget=normal_output):
        if role == "generate" and comparison_scope.get():
            output_budget = comparison_output
        _, wire, grammar = tokenizer_cost(count,messages,schema)
        if wire + grammar + output_budget + answer.RESERVE > context:
            raise answer.ResponseError("context_budget_error","Scientific RAG request exceeds the measured model budget")
        try:
            return original_call(client,count,messages,schema,calls,role,output_budget=output_budget)
        finally:
            if calls:
                calls[-1].update(chatml_tokens_counted=wire, profile="scientific_rag")

    class ScientificPacking(evidence_packing.PackingBudget):
        def __init__(self):
            super().__init__(context=context - (comparison_output-normal_output if comparison_scope.get() else 0))

        def check(self, question, entries, count, *, contract=None):
            scope = comparison_scope.get()
            if scope:
                versions, dimensions = scope
                body = [row for row in entries if row["sources"]]
                messages,schema = comparison.comparison_request(question,body,versions,dimensions)
                output = comparison_output
            else:
                messages = evidence_first.generation_prompt(question,entries,contract=contract)
                schema = evidence_first.generation_schema(entries,contract=contract)
                output = normal_output
            plain, wire, grammar = tokenizer_cost(count,messages,schema)
            return plain, grammar, plain <= self.prompt_limit and wire + grammar + output + answer.RESERVE <= context

    original_call = answer.call_model
    original_pack = research_tools.pack_one
    def pack_one(index, question, hits, count, allowance, dimensions):
        scope = comparison_scope.get()
        if scope:
            allowance -= (comparison_output - normal_output) // len(scope[0])
        return original_pack(index,question,hits,count,allowance,dimensions)

    hybrid.RetrievalPipeline = ScientificRetrieval
    answer.CONTEXT = context
    research_tools.INPUT = context - answer.RESERVE - normal_output
    evidence_packing.PackingBudget = ScientificPacking
    research_tools.pack_one = pack_one
    research_tools.LiteratureTools.dimension_evidence = scoped(research_tools.LiteratureTools.dimension_evidence,
        lambda self, question, versions, dimensions, **kw: (versions,dimensions) if len(versions)==2 else None)
    comparison.run_comparison = research_agent.run_comparison = scoped(comparison.run_comparison,
        lambda index, question, hits, count, client, versions, dimensions: (versions,dimensions))
    evidence_first.call_model = comparison.call_model = call
    original_summary = research_tools.hit_summary
    def hit_summary(row):
        summary = original_summary(row)
        return {**summary, **{key: row[key] for key in ("original_dense_rank","scientific_initial_candidates") if key in row}}
    research_tools.hit_summary = hit_summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interface", choices=("cli","web"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    parsed=parser.parse_args(argv)
    profile=json.loads(PROFILE.read_text(encoding="utf-8"))
    activate(profile)
    from scientific_rag import research_agent
    config = CONFIGS / "scientific_rag_retrieval.json"
    if parsed.interface=="cli":
        if "--retrieval-config" in parsed.args:
            parser.error("This dedicated launcher supplies the Scientific RAG retrieval config")
        return research_agent.main(["--retrieval-config",str(config),*parsed.args])
    os.environ["QRESEARCH_RETRIEVAL_CONFIG"] = str(config)
    from streamlit.web import cli
    sys.argv=["streamlit","run",str(ROOT/"web_demo/app.py"),"--global.developmentMode","false",*parsed.args]
    return cli.main()


if __name__=="__main__":
    raise SystemExit(main())
