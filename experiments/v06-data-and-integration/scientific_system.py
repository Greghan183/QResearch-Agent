"""Opt-in CLI and Streamlit launcher for the verified QuantumCorpus-500 snapshot."""
import argparse
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

PROJECT = Path(__file__).resolve().parents[2]
OUT = PROJECT / "local-runs" / "v06-data-and-integration"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0,str(PROJECT))
from ingestion.parser_runner import read_json,write_json
from llm_client import ModelError,OllamaClient
from qdrant_client.models import FieldCondition,Filter,MatchValue
from scientific_rag import dense,experimental_entry,hybrid,research_agent,research_tools,rerank

PROFILE=PROJECT/"configs/scientific_rag_profile.json"
DENSE_PROFILE=PROJECT/"configs/scientific_rag_retrieval.json"
WEB_OPTIONS=ContextVar("v06_web_options",default=None)
RETRIEVAL_LOCK=Lock()

class ExecutionLimits:
    def __init__(self,path):
        self.path=path
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS reservations (id INTEGER PRIMARY KEY, kind TEXT NOT NULL, state TEXT NOT NULL)")

    def reserve(self,kind,limit,count=1):
        with sqlite3.connect(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            used=db.execute("SELECT COUNT(*) FROM reservations WHERE kind=?",(kind,)).fetchone()[0]
            if used+count>limit:
                raise ModelError(f"Scientific RAG acceptance budget exhausted ({kind})")
            ids=[db.execute("INSERT INTO reservations(kind,state) VALUES (?, 'reserved')",(kind,)).lastrowid for _ in range(count)]
        return ids

    def finish(self,ids,state):
        with sqlite3.connect(self.path) as db:
            db.executemany("UPDATE reservations SET state=? WHERE id=?",((state,i) for i in ids))

def install_limits():
    limits=ExecutionLimits(OUT/"scientific_acceptance.sqlite3")
    structured=OllamaClient.structured
    encode=dense.DenseEncoder.encode
    def bounded(call,kind,cap,count):
        ids=limits.reserve(kind,cap,count)
        try:
            data=call()
        except Exception:
            limits.finish(ids,"failed")
            raise
        limits.finish(ids,"returned")
        return data
    def ask(client,messages,schema,**opts):
        return bounded(lambda:structured(client,messages,schema,**opts),"llm",6,1)
    def embed(encoder,texts):
        return bounded(lambda:encode(encoder,texts),"query_embedding",6,len(texts))
    OllamaClient.structured=ask
    dense.DenseEncoder.encode=embed

def assets(corpus):
    if corpus=="data2.2":
        return research_agent.active_assets()
    m=read_json(OUT/"corpus_manifest.json")
    path=OUT/"snapshots"/"quantumcorpus_500_open"/m["snapshot_id"]
    root=OUT/"index"
    if read_json(root/"index_manifest.json")["snapshot_id"]!=path.name or path.name!=m["snapshot_id"]:
        raise ValueError("Unified index manifest does not match the selected snapshot")
    return path,root

@lru_cache(maxsize=1)
def cross_encoder():
    cfg=read_json(PROFILE)["reranker"]
    return rerank.LocalReranker(Path(os.getenv("QRESEARCH_RERANKER_PATH", cfg["path"])),device=cfg["device"])

def activate(options):
    experimental_entry.activate(read_json(PROFILE))
    base_summary=research_tools.hit_summary

    class UnifiedRetrieval:
        def __init__(self,config,runner,catalog,index,*,cache=None,**kwargs):
            self.config=config
            self.runner=runner
            self.catalog,self.index=catalog,index
            self.bm25=None

        def retrieve(self,question,*,filters=None,feedback_query=None,broaden=False):
            with RETRIEVAL_LOCK:
                return self._retrieve(question,filters,feedback_query,broaden)

        def _retrieve(self,question,filters,feedback_query,broaden):
            if feedback_query or broaden or set(filters or {})-hybrid.FILTERS:
                raise ValueError("Unexpected retrieval filters or feedback")
            start=perf_counter()
            settings=WEB_OPTIONS.get() or vars(options)
            pool,final=settings["pool"],settings["final"]
            mode,reranker=settings["retrieval"],settings["reranker"]
            if mode=="hybrid" and self.bm25 is None:
                self.bm25=hybrid.BM25(self.catalog,self.index)
            filters=filters or {}
            runner=self.runner
            cache=OUT/"query-cache"
            cache.mkdir(exist_ok=True)
            vector=dense.encode_cached(cache,runner.encoder,[question])[0]
            where=Filter(must=[FieldCondition(key=key,match=MatchValue(value=value)) for key,value in filters.items()]) if filters else None
            points=runner.client.query_points(runner.collection,query=vector,query_filter=where,limit=pool).points
            primary=[]
            for i,p in enumerate(points,1):
                if not math.isfinite(p.score) or runner.expected.get(str(p.id)) != p.payload:
                    raise ValueError("Qdrant point failed source validation")
                primary.append({**runner.rows[p.payload["chunk_id"]],"original_dense_rank":i,"score":p.score})
            sparse=self.bm25.search(question,pool,filters) if mode=="hybrid" else []
            rows=hybrid.reciprocal_rank([primary,sparse],60,pool) if sparse else primary
            before=[{"chunk_id":r["chunk_id"],"version_id":r["version_id"],"rank":i,"score":r["score"]}
                    for i,r in enumerate(rows,1)]
            scores={}
            def score(query,candidates):
                found=cross_encoder()(query,candidates)
                scores.update((row["chunk_id"],value) for row,value in zip(candidates,found,strict=True))
                return found
            sorted_rows=rerank.prepare(question,rows,score) if reranker else rows
            after=[{"chunk_id":r["chunk_id"],"version_id":r["version_id"],"rank":i,
                    "rerank_score":scores.get(r["chunk_id"])} for i,r in enumerate(sorted_rows,1)]
            trace={"collection":runner.collection,"question":question,"filters":filters,"initial":before,"reranked":after,
                   "mode":mode,"reranker":reranker,"context":8192,
                   "elapsed_seconds":perf_counter()-start,"final_count":min(len(rows),final)}
            from uuid import uuid4
            target=OUT/"retrieval-traces"/f"{uuid4().hex}.json"
            write_json(target,trace)
            return [{**row,"rank":i,"scientific_initial_candidates":len(rows),
                     "scientific_retrieval_trace":str(target),"scientific_query_seconds":trace["elapsed_seconds"]}
                    for i,row in enumerate(sorted_rows[:final],1)]

    def hit_summary(row):
        return {**base_summary(row), **{k:row[k] for k in ("scientific_retrieval_trace","scientific_query_seconds") if k in row}}

    hybrid.RetrievalPipeline=UnifiedRetrieval
    research_tools.hit_summary=hit_summary

def launch_web(options):
    scope,index=assets(options.corpus)
    configuration=hybrid.RetrievalConfig.load(DENSE_PROFILE)
    os.environ["QRESEARCH_V06_CORPUS"]=options.corpus
    os.environ["QRESEARCH_V06_SETTINGS"]=json.dumps({"mode":options.mode,"retrieval":options.retrieval,
        "reranker":options.reranker,"pool":options.pool,"final":options.final,"context":8192 if options.mode=="scientific" else 4096})
    from web_demo import backend
    @contextmanager
    def open_workspace(corpus=None):
        selected_scope,selected_index=assets(corpus) if corpus else (scope,index)
        with TemporaryDirectory(prefix="qresearch-v06-") as temp:
            with research_agent.local_tools(selected_scope,selected_index,Path(temp),needs_dense=True,
                retrieval_config=configuration if options.mode=="scientific" else None) as tools:
                yield backend.ResearchWorkspace(tools,OUT/"web-receipts")
    backend.open_workspace=open_workspace
    sys.modules["qresearch_v06_runtime"]=sys.modules[__name__]
    if options.mode=="scientific":
        from ingestion.scheduler import rows
        attribution={r["version_id"]:r for r in rows(OUT/"corpus_attributions.jsonl") if r["counted_open"]}
        original_view=backend.source_view
        open_id=assets("open500")[0].name
        def source_view(source_index,source):
            result=original_view(source_index,source)
            version=attribution.get(source["version_id"])
            if (source_index.snapshot==open_id and version and version["pdf_sha256"]==source.get("pdf_sha256")):
                result.update(display_allowed=True,license=version["effective_license_for_count"],
                              license_url=version["license_reference"])
            return result
        backend.source_view=source_view
    backend.SNAPSHOT=scope.name
    backend.COLLECTION=read_json(index/"index_manifest.json")["collection"]
    from streamlit.web import cli
    sys.argv=["streamlit","run",str(Path(__file__).with_name("scientific_web.py")),"--server.address","127.0.0.1",
        "--server.port",str(options.port),"--server.headless","true","--global.developmentMode","false"]
    return cli.main()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("baseline","scientific"),default="scientific")
    parser.add_argument("--corpus",choices=("data2.2","open500"))
    parser.add_argument("--retrieval",choices=("dense","hybrid"),default="dense")
    parser.add_argument("--reranker",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--pool",type=int,choices=range(5,51),default=30,metavar="5–50")
    parser.add_argument("--final",type=int,choices=range(1,11),default=5,metavar="1–10")
    parser.add_argument("--acceptance",action="store_true",help="Use the one-time shared 6/6 request and embedding ceilings")
    parser.add_argument("--port",type=int,default=8516)
    parser.add_argument("interface",choices=("web","cli"))
    parser.add_argument("args",nargs=argparse.REMAINDER)
    options=parser.parse_args()
    options.corpus=options.corpus or ("open500" if options.mode=="scientific" else "data2.2")
    if options.final>options.pool:
        parser.error("Final Top-K cannot exceed the starting pool")
    if options.mode=="baseline" and options.corpus!="data2.2":
        parser.error("Baseline uses frozen Data-2.2")
    temp=OUT/"runtime-temp"
    temp.mkdir(exist_ok=True)
    tempfile.tempdir=str(temp)
    if options.acceptance:
        install_limits()
    if options.mode=="scientific":
        activate(options)
    if options.interface=="web":
        return launch_web(options)
    if {"--output","--snapshot","--index-root","--retrieval-config"} & set(options.args):
        parser.error("Use this launcher to select the corpus and output directory.")
    snapshot,index=assets(options.corpus)
    if options.args[:1]==["ask-corpus"]:
        from web_demo.backend import ResearchWorkspace
        ask=argparse.ArgumentParser(prog="scientific_system.py cli ask-corpus")
        ask.add_argument("question")
        ask.add_argument("--live",action="store_true")
        selection=ask.parse_args(options.args[1:])
        config=hybrid.RetrievalConfig.load(DENSE_PROFILE) if options.mode=="scientific" else None
        with TemporaryDirectory(prefix="v06-cli-") as private:
            with research_agent.local_tools(snapshot,index,Path(private),needs_dense=True,retrieval_config=config) as tools:
                result=ResearchWorkspace(tools,OUT/"cli-receipts").ask(selection.question,live=selection.live)
        print(json.dumps(result,ensure_ascii=False))
        return int("error" in result)
    argv=["--snapshot",str(snapshot),"--index-root",str(index),"--output",str(OUT/"cli-receipts")]
    if options.mode=="scientific":
        argv.extend(("--retrieval-config",str(DENSE_PROFILE)))
    return research_agent.main(argv+options.args)

if __name__=="__main__":
    raise SystemExit(main())
