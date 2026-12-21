"""Research Agent MVP. Run offline evidence tools or explicitly request local inference."""

import argparse
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
from shutil import copy2, copytree
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

from ingestion.parser_runner import read_json, write_json
from ingestion.repository import corpus_lock
from ingestion.scheduler import rows
from ingestion.storage import digest
from llm_client import ModelError, OllamaClient
from qa_generation.evidence_context import EvidenceIndex
from . import dense
from .chunks import TokenCounter, load_chunks
from .comparison import published_comparison, run_comparison
from .evidence_first import initial_result, run_evidence_first
from .question_contract import describe_refusal, from_assembly
from .research_tools import DIMENSIONS, LiteratureTools, normalized

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "local-runs"
DATA1 = DATA / "campaign-data-1"
CAMPAIGN = DATA / "campaign-data-2-2"
SCALE = DATA1 / "data2-1-scale"
BASE = DATA1 / "data1-8-20261205-123205-f2802"
GOLD = DATA1 / "gold" / "qa_gold.jsonl"
DEFAULT_BGE = Path(os.getenv("QRESEARCH_BGE_PATH", "D:/AI/models/bge-m3-5617a9f"))
DEFAULT_TOKENIZER = Path(os.getenv("QRESEARCH_QWEN_TOKENIZER", "D:/AI/models/qwen3.5-9b-tokenizer/tokenizer.json"))


def active_assets():
    current = CAMPAIGN / "index_quality.json"
    if current.is_file():
        quality = read_json(current)
        if quality.get("status") == "INDEX_VERIFIED":
            return Path(quality["union_snapshot"]["path"]), CAMPAIGN / "index"
    quality = read_json(SCALE / "index_quality_wave_02.json")
    return Path(quality["union_snapshot"]["path"]), SCALE / "corpus" / "index-wave-02"


@contextmanager
def local_tools(snapshot, index_dir, work, *, needs_dense=False, needs_catalog=False, load_review=False,
                bge_root=DEFAULT_BGE, tokenizer=DEFAULT_TOKENIZER, device="cuda", pdf_roots=(), gold=GOLD,
                retrieval_config=None):
    index = EvidenceIndex(snapshot)
    catalog, runner, count = None, None, None
    with ExitStack() as stack:
        if needs_catalog or needs_dense:
            report, catalog = load_chunks(index_dir, index)
        if needs_dense:
            # Qdrant local requires a write lock; confine it and the query cache to our work area.
            if (index_dir / "index_pending.json").exists():
                raise ValueError("The selected vector index has an unfinished build")
            tmp = Path(stack.enter_context(TemporaryDirectory(dir=work, prefix="readonly-index-")))
            copy2(index_dir / "index_manifest.json", tmp / "index_manifest.json")
            copytree(index_dir / "qdrant", tmp / "qdrant")
            client = stack.enter_context(dense.open_qdrant(tmp))
            manifest = read_json(tmp / "index_manifest.json")
            encoder = dense.DenseEncoder(bge_root, device=device, batch_size=8)
            runner = dense.DenseIndex(tmp, client, encoder, report, catalog, collection=manifest["collection"])
            count = TokenCounter(tokenizer)
        supplements, archived = [], {}
        if load_review:
            locations = (snapshot / "review_queue.jsonl", snapshot / "equation_candidates.jsonl",
                         index_dir / "quarantined_math_chunks.jsonl",
                         SCALE / "corpus" / "index" / "quarantined_math_chunks.jsonl",
                         SCALE / "corpus" / "index-wave-02" / "quarantined_math_chunks.jsonl",
                         BASE / "corpus" / "index" / "quarantined_math_chunks.jsonl")
            for path in dict.fromkeys(locations):
                if path.is_file():
                    supplements.extend(rows(path))
            record = BASE / "local_inputs.json"
            if record.is_file():
                for version, item in read_json(record).get("pdfs", {}).items():
                    if item.get("path"):
                        archived[version] = (Path(item["path"]),)
        retrieval = None
        if needs_dense and retrieval_config is not None:
            from .hybrid import RetrievalPipeline

            retrieval = RetrievalPipeline(retrieval_config, runner, catalog, index, cache=work)
        yield LiteratureTools(index, catalog=catalog, dense=runner, count=count, query_cache=work, retrieval=retrieval,
                              gold=gold, pdf_roots=(*pdf_roots, SCALE / "corpus", BASE / "corpus"),
                              pdf_paths=archived, review_rows=supplements)


class RequestBudgetError(ModelError):
    kind = "request_budget_exhausted"


class RecordedModel:
    """Reserve at most one generation and verification per task before transmission."""

    def __init__(self, client, task, ledger, ledger_path, round_number=1):
        self.client = client
        self.model_name, self.http = client.model_name, client.http
        self.task, self.ledger, self.path = task, ledger, ledger_path
        self.round_number = round_number

    def next_round(self):
        if self.round_number != 1 or self.ledger["maximum"] != 4:
            raise ModelError("Feedback round not available")
        return RecordedModel(self.client, self.task, self.ledger, self.path, round_number=2)

    def structured(self, messages, schema, **options):
        existing = [row for row in self.ledger["requests"]
                    if row["task"] == self.task and row.get("round", 1) == self.round_number]
        stages = ("general_generation",) if self.task == "general_knowledge" else ("generation", "verification")
        if len(existing) >= len(stages) or len(self.ledger["requests"]) >= self.ledger["maximum"]:
            raise RequestBudgetError("Research request budget exhausted")
        purpose = stages[len(existing)]
        num = len(self.ledger["requests"]) + 1
        prefix = f"{num:02d}-{self.task}-{purpose}"
        request = self.path.parent / f"{prefix}.request.json"
        write_json(request, {"messages": messages, "schema": schema, "options": options, "stage": purpose})
        row = {"task": self.task, "ordinal": num, "round": self.round_number, "stage": purpose, "state": "RESERVED",
               "request_sha256": digest(request)[0]}
        self.ledger["requests"].append(row)
        write_json(self.path, self.ledger)
        try:
            response = self.client.structured(messages, schema, **options)
        except ModelError as exc:
            row.update(state="FAILED", error_type=type(exc).__name__, detail=str(exc),
                       http_status=getattr(exc,"http_status",None))
            write_json(self.path, self.ledger)
            raise
        path = self.path.parent / f"{prefix}.response.json"
        write_json(path,response)
        row.update({key:response.get(key) for key in ("http_status","elapsed_seconds","input_tokens","output_tokens","done_reason")})
        row.update(state="DELIVERED", response_sha256=digest(path)[0])
        write_json(self.path,self.ledger)
        return response


@contextmanager
def recorded_model(work, task, *, feedback=False):
    ledger_path = work / "ledger.json"
    with corpus_lock(work / "live-lock"), OllamaClient(timeout=180) as client:
        maximum = 1 if task == "general_knowledge" else 4 if feedback else 2
        ledger = {"maximum": maximum, "requests": [],
                  "model": client.identity(), "qa_requests": 0}
        write_json(ledger_path, ledger)
        yield ledger, RecordedModel(client, task, ledger, ledger_path)


def release_result(result, versions, *, require_all_papers=True):
    from . import delivery_v059
    published = _release_result(result, versions, require_all_papers=require_all_papers)
    return delivery_v059.project(result, published) if delivery_v059.enabled() else published


def _release_result(result, versions, *, require_all_papers=True):
    """Bind the rendered answer to paper identity and flag unambiguous mismatches."""
    minimal = {key:result[key] for key in ("answer","status","citations","verification_status","review_status")}
    minimal["reason"] = result.get("reason")
    for key in ("refusal_explanation", "question_followup"):
        if key in result:
            minimal[key] = result[key]
    lookup = {entry["citation_id"]:entry for entry in result.get("evidence_registry", [])}
    titles = {source["version_id"]: normalized(source.get("title")) for entry in lookup.values()
              for source in entry["sources"]}
    title_prefixes = [(" ".join(title.split()[:4]), version)
                      for version, title in titles.items() if len(title.split()) >= 4]
    candidate = result.get("candidate") or {}
    grouped, flags = {}, []
    candidate_sources = set()
    for claim in candidate.get("claims", []):
        chosen = [lookup[identifier] for identifier in claim["evidence"]]
        origins = {source["version_id"] for item in chosen for source in item["sources"]}
        candidate_sources.update(origins)
        if len(origins) != 1 or not origins <= set(versions):
            flags.append({"unit":claim["unit"],"reason":"MIXED_OR_WRONG_PAPER_SCOPE"})
            continue
        version = next(iter(origins))
        text = claim["text"]
        body = " ".join(entry["text"] for entry in chosen)
        if "paper_version" in claim and claim["paper_version"] != version:
            flags.append({"unit": claim["unit"], "reason": "DECLARED_PAPER_CITATION_CONFLICT"})
            continue
        if "paper_version" in claim and re.search(r"两篇论文|另一篇|本论文与|前一篇|后一篇", text):
            flags.append({"unit": claim["unit"], "reason": "CROSS_PAPER_CLAIM_REQUIRES_LINK"})
        foreign = set(re.findall(r"\b\d{4}\.\d{4,5}v\d+\b",text))-origins
        if foreign:
            flags.append({"unit":claim["unit"],"reason":"EXPLICIT_PAPER_ID_CONFLICT"})
        if len(versions) > 1:
            claim_start = normalized(text)
            explicit = {source_version for prefix, source_version in title_prefixes
                        if claim_start.startswith(prefix + " ")}
            if len(explicit) == 1 and explicit != origins:
                flags.append({"unit":claim["unit"],"reason":"NAMED_PAPER_CITATION_CONFLICT"})
        if ("平移不变" in text and re.search(r"translation[- ]equivari",body,re.I)
                and not re.search(r"translation[- ]invarian",body,re.I)):
            flags.append({"unit":claim["unit"],"reason":"TRANSLATION_EQUIVARIANCE_MISMATCH"})
        if (re.search(r"无错|未发生错误",text) and re.search(r"qubits?\s+that\s+does\s+have\s+an?\s+error",body,re.I)):
            flags.append({"unit":claim["unit"],"reason":"ERROR_SUBJECT_POLARITY_CONFLICT"})
        if (re.search(r"分数解(?:也|仍)?(?:可|能)?保证.{0,14}(?:最优|最小权重)", text)
                and re.search(r"\bif\b.{0,50}\bintegral\b.{0,90}(?:minimum.weight|optimal)",body,re.I)):
            flags.append({"unit":claim["unit"],"reason":"FRACTIONAL_INTEGER_CONDITION_CONFLICT"})
        if (re.search(r"硬件实[验测]|真机实[验测]",text) and re.search(r"(?:numerical|Monte Carlo) simul",body,re.I)
                and not re.search(r"hardware|experimental demonstration|quantum (?:processor|device)",body,re.I)):
            flags.append({"unit":claim["unit"],"reason":"SIMULATION_HARDWARE_CONFLICT"})
        if (len(versions) > 1 and re.search(r"(?:两篇|两种方案|另一篇).{0,20}(?:优于|更优|更好|排名)",text)):
            flags.append({"unit":claim["unit"],"reason":"CROSS_PAPER_RANKING_WITHOUT_COMMON_BASIS"})
        grouped.setdefault(version,[]).append({"text":text,"evidence":claim["evidence"]})
    if candidate:
        minimal["candidate_source_versions"] = sorted(candidate_sources)
        minimal["sources_without_candidate_citation"] = [version for version in versions
                                                           if version not in minimal["candidate_source_versions"]]
    if result["status"] not in {"answer","partial"}:
        return {**minimal,"guard_flags":flags} if flags else minimal
    if flags:
        return {**minimal,"status":"needs_review","reason":"scientific_scope_review_required",
                "answer":"有科研论断需要复核。请查看原文证据和核验记录。","citations":[],
                "verification_status":"requires_review","review_status":"unreviewed","guard_flags":flags}
    missing = [version for version in versions if version not in grouped]
    if missing and require_all_papers:
        minimal.update(status="partial",reason="missing_paper_coverage")
    minimal.update(claims_by_version=grouped, sources_without_final_citation=missing)
    if "comparison" in result:
        minimal["comparison"] = published_comparison(result, versions)
        if minimal["status"] == "answer" and not minimal["comparison"]["links"]:
            minimal.update(status="partial", reason="comparison_evidence_incomplete")
    return minimal


def invoke(assembled, tools, model, versions, *, require_all_papers=True, structured_compare=False):
    inputs = (tools.index, assembled["question"], assembled["packed_hits"], tools.count, model)
    if structured_compare:
        result = run_comparison(*inputs, versions, assembled["dimensions"])
    else:
        result = run_evidence_first(*inputs, layer="C", contract=from_assembly(assembled))
    if result.get("evidence_registry",[]) != assembled["registry"]:
        raise ValueError("The generation registry differs from the recorded evidence assembly")
    return {"published":release_result(result,versions,require_all_papers=require_all_papers),"raw_gate":result,
            "independent_scientific_review":"pending"}


def empty_contract_result(assembled):
    if assembled.get("status") != "no_admissible_evidence" or assembled.get("registry"):
        return None
    contract = from_assembly(assembled)
    if contract is None:
        return None
    raw = describe_refusal({**initial_result("C"), "reason": "no_admissible_evidence",
                            "evidence_registry": [], "registry_skipped": assembled["registry_skipped"]}, contract)
    return {"published": release_result(raw, ()), "raw_gate": raw, "independent_scientific_review": "pending"}


def options(parser):
    parser.add_argument("--snapshot",type=Path,help="Use together with --index-root to select a frozen snapshot")
    parser.add_argument("--index-root",type=Path,help="Persisted Qdrant index matching --snapshot")
    parser.add_argument("--output",type=Path,default=CAMPAIGN/"demo",help="Local tool receipts directory")
    parser.add_argument("--bge-root",type=Path,default=DEFAULT_BGE)
    parser.add_argument("--qwen-tokenizer",type=Path,default=DEFAULT_TOKENIZER)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")


def resolve_assets(args):
    if bool(args.snapshot) != bool(args.index_root):
        raise ValueError("Supply --snapshot and --index-root together")
    return (args.snapshot.resolve(),args.index_root.resolve()) if args.snapshot else active_assets()


def arguments(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--pdf-root",type=Path,action="append",default=[])
    parser.add_argument("--retrieval-config", type=Path, help="Opt in to a retrieval configuration JSON")
    sub=parser.add_subparsers(dest="task",required=True)
    for name in ("find","search-papers","search-qa"):
        cmd=sub.add_parser(name)
        cmd.add_argument("query")
        cmd.add_argument("--limit",type=int,default=6)
    read=sub.add_parser("read-paper")
    read.add_argument("version")
    read.add_argument("--section")
    read.add_argument("--offset",type=int,default=0)
    read.add_argument("--limit",type=int,default=4)
    inspect=sub.add_parser("inspect-source")
    inspect.add_argument("version")
    inspect.add_argument("page",type=int)
    inspect.add_argument("--start",type=int)
    inspect.add_argument("--end",type=int)
    for name in ("retrieve-evidence","ask","analyze","compare"):
        cmd=sub.add_parser(name)
        cmd.add_argument("question")
        cmd.add_argument("--top-k",type=int,default=5,choices=range(1,21))
        if name in ("ask","analyze"):
            cmd.add_argument("--paper",required=True)
        elif name=="retrieve-evidence":
            cmd.add_argument("--paper")
        else:
            cmd.add_argument("--paper",action="append",required=True)
        if name in ("analyze","compare"):
            cmd.add_argument("--dimension",action="append",choices=list(DIMENSIONS))
        if name!="retrieve-evidence":
            cmd.add_argument("--live",action="store_true",help="Run generation and verification, up to four total with feedback")
    return parser.parse_args(argv)


def execute(args, tools):
    if args.task in ("find", "search-papers"):
        return tools.search_papers(args.query,args.limit), []
    if args.task=="search-qa":
        return tools.search_qa(args.query,args.limit), []
    if args.task=="read-paper":
        return tools.read_paper(args.version,args.section,args.offset,args.limit), []
    if args.task=="inspect-source":
        return tools.inspect_source(args.version,args.page,args.start,args.end), []
    if args.task=="compare":
        dimensions=args.dimension or tuple(DIMENSIONS)
        return tools.compare_papers(args.question,args.paper,dimensions,top_k=args.top_k),args.paper
    if args.task=="analyze":
        dimensions=args.dimension or ("method","assumptions","limitations")
        versions=[args.paper]
        return tools.dimension_evidence(args.question,versions,dimensions,top_k=args.top_k),versions
    return tools.retrieve_evidence(args.question,args.paper,top_k=args.top_k),[args.paper] if args.paper else []


def public_tool(result):
    return {key:value for key,value in result.items() if key!="packed_hits"}


def main(argv=None):
    import json
    args=arguments(argv)
    work=args.output.resolve()/f"{args.task}-{uuid4().hex[:12]}"
    work.mkdir(parents=True,exist_ok=False)
    record={"task":args.task,"inputs":{key:str(value) if isinstance(value,Path) else
                [str(item) if isinstance(item,Path) else item for item in value] if isinstance(value,list) else value
                for key,value in vars(args).items()},"artifact":str(work/"tool_call.json"),"new_qa_requests":0}
    ledger = None
    try:
        snapshot,index_dir=resolve_assets(args)
        needs_dense=args.task in {"ask","analyze","compare","retrieve-evidence"}
        retrieval_config = None
        if args.retrieval_config:
            from .hybrid import RetrievalConfig

            retrieval_config = RetrievalConfig.load(args.retrieval_config)
        with local_tools(snapshot,index_dir,work,needs_dense=needs_dense,needs_catalog=args.task=="read-paper",
                         load_review=args.task=="inspect-source",bge_root=args.bge_root,
                         tokenizer=args.qwen_tokenizer,device=args.device,pdf_roots=args.pdf_root,
                         retrieval_config=retrieval_config) as tools:
            record["snapshot"]=tools.index.snapshot
            assembled,versions=execute(args,tools)
            record["tool_output"]=assembled
            feedback = bool(retrieval_config and retrieval_config.feedback and args.task == "ask")
            if getattr(args,"live",False) and (assembled.get("status")=="evidence_ready" or feedback):
                from . import delivery_v059
                scoped = bool(versions)
                if delivery_v059.enabled() and not scoped and args.task == "ask":
                    versions = list(dict.fromkeys(h["version_id"] for h in assembled["hits"]))
                structured_compare = args.task == "compare" and len(versions) == 2
                with recorded_model(work, args.task, feedback=feedback) as (ledger, model):
                    research = invoke(assembled, tools, model, versions, structured_compare=structured_compare,
                                      require_all_papers=scoped or not delivery_v059.enabled())
                    if feedback:
                        from .retrieval_feedback import run_feedback

                        assembled, research, trace = run_feedback(tools, assembled, research, model, invoke, version=args.paper)
                        record.update(tool_output=assembled, retrieval_feedback=trace)
                    if structured_compare or delivery_v059.enabled():
                        from .partial_release import prepare_partial_release

                        research = prepare_partial_release(assembled, research, versions,
                                                           snapshot=tools.index.snapshot, run_id=work.name)
                    record["research_result"] = research
            elif getattr(args, "live", False):
                empty = empty_contract_result(assembled)
                if empty:
                    record["research_result"] = empty
    except (OSError,KeyError,ValueError,RuntimeError,ModelError) as exc:
        record["error"]={"type":type(exc).__name__,"reason":str(exc)}
    record["model_requests"] = len(ledger["requests"]) if ledger is not None else 0
    write_json(work/"tool_call.json",record)
    output={"artifact":record["artifact"],"snapshot":record.get("snapshot"),"model_requests":record.get("model_requests",0)}
    if "error" in record:
        print(json.dumps({**output,"error":record["error"]},ensure_ascii=False))
        return 1
    output["tool_output"]=public_tool(record["tool_output"])
    if "research_result" in record:
        output["answer"]=record["research_result"]["published"]
    print(json.dumps(output,ensure_ascii=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
