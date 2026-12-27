"""Connect the local demo to the frozen Data-2.2 research agent."""

import re
from contextlib import contextmanager
from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from uuid import uuid4

from ingestion.external_source import REUSABLE
from ingestion.parser_runner import read_json, write_json
from llm_client import ModelError, OllamaClient
from scientific_rag.general_knowledge import answer_general
from scientific_rag.hybrid import RetrievalConfig
from scientific_rag.partial_release import prepare_partial_release
from scientific_rag.research_agent import CAMPAIGN, GOLD, empty_contract_result, invoke, local_tools, public_tool, recorded_model
from scientific_rag.research_tools import formal_gold_rows
from scientific_rag.retrieval_feedback import run_feedback
from scientific_rag.router import (
    EXACT_ARXIV, AnswerMode, TaskIntent, TaskType, execute_route, indexed_papers, literature_followup, literature_required,
    recognize_route, resolve_scope, routing_request, unversioned_papers, validate_plan,
)

COLLECTION = "quantum_corpus_dense_data2_2"
SNAPSHOT = "1a32764edf5410fe590a44246b68ab9ea6b2dfc7776f17a3cb12fb7f2c33ca4e"
RECEIPTS = CAMPAIGN / "web-rc01"


class QueryError(ValueError):
    """A user-correctable query input error."""


def ollama_status():
    with OllamaClient(timeout=3) as client:
        try:
            identity = client.identity()
        except ModelError as exc:
            if str(exc).startswith("Locally installed model"):
                return client.model_name, f"未找到可用的本地模型（{exc}）"
            return client.model_name, f"Ollama 不可用。请检查本地服务（{exc}）"
    return identity["model"], f"已连接 · Ollama {identity['ollama_version']}"


def source_view(index, source):
    evidence = index.evidence[source["evidence_id"]]
    artifact = index.sources[evidence["artifact_id"]]
    return {**source, "authors": index.works[evidence["work_id"]].get("authors", []),
            "license": artifact["source_license"], "license_url": artifact["license_reference"],
            "display_allowed": artifact["license_status"] == "documented"
            and artifact["source_license"] in REUSABLE and bool(artifact["license_reference"])}


class ResearchWorkspace:
    def __init__(self, tools, receipt_root):
        self.tools = tools
        self.receipt_root = receipt_root
        self.lock = Lock()
        self.titles = {version: tools.index.works[row["work_id"]]["title"]
                       for version, row in tools.index.versions.items()}
        self.paper_options = sorted(tools.index.papers, key=lambda version: (self.titles[version].casefold(), version))
        self.stats = {
            "papers": len(tools.index.papers),
            "chunks": tools.dense.client.count(tools.dense.collection, exact=True).count,
            "gold": sum(1 for _ in formal_gold_rows(tools.gold)),
        }

    def embedding_status(self):
        encoder = self.tools.dense.encoder
        return encoder.identity["model"], (
            f"已完成查询向量编码 · {encoder.device}" if encoder.stats["embedded_texts"]
            else "本地文件已校验 · 首次检索时加载"
        )

    def search_papers(self, query):
        query = query.strip()
        if not 1 <= len(query) <= 400:
            raise QueryError("请输入 1 至 400 字的论文检索词。")
        return self._tool_receipt(TaskType.FIND.value, "search_papers", self.tools.search_papers(query, limit=6),
                                  {"search_query": query})

    def _tool_receipt(self, task, tool, output, inputs):
        work = self.receipt_root / f"tool-{uuid4().hex[:12]}"
        work.mkdir(parents=True, exist_ok=False)
        receipt = work / "tool_call.json"
        result = {"task": task, "tool": tool, "tool_output": output, "model_requests": 0,
                  "inputs": inputs, "artifact": str(receipt), "snapshot": self.tools.index.snapshot}
        write_json(receipt, result)
        return result

    def ask(self, question, version=None, *, live=False, paper_source="explicit"):
        question = question.strip()
        if not question:
            raise QueryError("请输入科研问题。")
        if version is not None:
            version = re.sub(r"^arxiv:\s*", "", version.strip(), flags=re.I)
            if not EXACT_ARXIV.fullmatch(version):
                raise QueryError("请输入带版本号的 arXiv ID，例如 2604.27824v1。")
            if version not in self.tools.index.versions:
                raise QueryError(f"当前知识库没有 arXiv:{version} 的记录。")
            if version not in self.tools.index.papers:
                raise QueryError(f"arXiv:{version} 只有元数据，全文尚未入库。")

        return self._run(question, version=version, live=live, paper_source=paper_source)

    def ask_dialogue(self, question, session, *, selected=None, require_paper=False, live=False):
        try:
            if unversioned_papers(question):
                versions, errors = indexed_papers(question, self.tools.index)
                if errors:
                    raise ValueError(" ".join(errors))
                origin = "explicit"
            else:
                versions, origin = resolve_scope(question, session, selected=(selected.strip(),) if selected and selected.strip() else ())
        except ValueError as exc:
            raise QueryError(str(exc)) from exc
        if not versions and literature_followup(question, session) and (session.paper or session.comparison_papers):
            versions, origin = session.comparison_papers or (session.paper,), "session"
        if len(versions) > 2:
            raise QueryError("本轮最多可指定两篇论文。")
        if len(versions) == 2:
            return self.compare(question, versions, live=live, paper_source=origin)
        if require_paper and not versions:
            raise QueryError("请输入带版本号的 arXiv ID，或明确指代本会话论文。")
        return self.ask(question, next(iter(versions), None), live=live, paper_source=origin)

    def answer_dialogue(self, question, session, *, mode=AnswerMode.AUTO, selected=None, require_paper=False, live=True):
        question = question.strip()
        mode = AnswerMode(mode)
        if mode == AnswerMode.GENERAL and (selected or require_paper or literature_required(question, session, index=self.tools.index)):
            raise QueryError("本轮涉及论文或实验结论，请使用文献研究并提供必要来源。")
        if mode == AnswerMode.LITERATURE or selected or require_paper:
            return self.ask_dialogue(question, session, selected=selected, require_paper=require_paper, live=live)

        outcome = self.identify_route(question, session=session)
        plan_data = outcome.get("plan")
        receipt = Path(outcome["artifact"]).parent.name
        if not plan_data:
            raise QueryError(f"自动识别未完成。可选择回答模式后重新提交。识别回执 {receipt}。")
        plan = validate_plan(question, TaskIntent.model_validate(outcome["intent"]), self.tools.index, session=session)
        if mode == AnswerMode.GENERAL and plan.task_type != TaskType.GENERAL_KNOWLEDGE:
            raise QueryError(f"识别到文献研究需求，请使用文献研究或重述为通用概念。识别回执 {receipt}。")
        if not plan.ready:
            missing = {"paper_ids": "请补全带版本号的 arXiv ID。", "page": "请补充 PDF 物理页码。",
                       "search_query": "请补充检索关键词。"}
            details = " ".join([*plan.errors, *(missing[key] for key in plan.missing_parameters)])
            raise QueryError(f"{details} 识别回执 {receipt}。")
        result = self.execute_routed(question, outcome["intent"], confirmed=True, live=live, session=session)
        return {**result, "routing_artifact": outcome["artifact"], "routing_model_requests": outcome["model_requests"]}

    def compare(self, question, papers, *, live=False, paper_source="explicit"):
        question = question.strip()
        if not question:
            raise QueryError("请输入论文比较问题。")
        if len(papers) != 2 or any(version not in self.tools.index.papers for version in papers):
            raise QueryError("请选择两篇已技术验收的论文。")
        if len({self.tools.index.versions[version]["work_id"] for version in papers}) != 2:
            raise QueryError("请选择两篇不同的论文。")
        return self._run(question, papers=tuple(papers), live=live, paper_source=paper_source)

    def identify_route(self, question, *, session=None):
        question = question.strip()
        try:
            routing_request(question)
        except ValueError as exc:
            raise QueryError(str(exc)) from exc
        work = self.receipt_root / "routing" / f"route-{uuid4().hex[:12]}"
        work.mkdir(parents=True, exist_ok=False)
        ledger_path = work / "routing_ledger.json"
        ledger = {"phase": "routing", "maximum": 1, "attempted": 0, "state": "AVAILABLE"}
        write_json(ledger_path, ledger)
        try:
            with OllamaClient(timeout=90) as client:
                ledger["model"] = client.identity()
                ledger["state"] = "RESERVED"
                write_json(ledger_path, ledger)
                result = recognize_route(question, self.tools.index, self.tools.count, client, session=session)
        except ModelError as exc:
            result = {"question": question, "status": "manual_required", "model_requests": 0,
                      "error": {"type": type(exc).__name__, "reason": str(exc)}}
        result.update(snapshot=self.tools.index.snapshot, artifact=str(work / "routing_result.json"),
                      session_token=session.token if session else None)
        write_json(work / "routing_result.json", result)
        ledger.update(attempted=result["model_requests"], state="DELIVERED" if "response" in result else "FAILED")
        write_json(ledger_path, ledger)
        return result

    def execute_routed(self, question, intent_data, *, confirmed=False, live=False, session=None):
        if confirmed is not True:
            raise QueryError("请先确认任务及必要参数。")
        intent = TaskIntent.model_validate(intent_data)
        plan = validate_plan(question, intent, self.tools.index, session=session)
        if not plan.ready:
            raise QueryError("任务参数尚未通过校验。")
        if plan.task_type == TaskType.GENERAL_KNOWLEDGE:
            if not live:
                raise QueryError("请确认使用本机模型生成基础知识回答。")
            result = self._run_general(question, session)
        elif plan.task_type in {TaskType.ASK_CORPUS, TaskType.ASK_PAPER, TaskType.EXPLORE}:
            result = self.ask(question, next(iter(plan.paper_ids), None), live=live, paper_source=plan.paper_source)
        elif plan.task_type == TaskType.ANALYZE:
            result = self._run(question, version=plan.paper_ids[0], task="analyze", live=live, paper_source=plan.paper_source)
        elif plan.task_type == TaskType.COMPARE:
            result = self.compare(question, plan.paper_ids, live=live, paper_source=plan.paper_source)
        else:
            output, _ = execute_route(question, intent, self.tools, confirmed=True, session=session)
            result = self._tool_receipt(plan.task_type.value, plan.tool, output, plan.model_dump(mode="json"))
        return {**result, "route_task": plan.task_type.value}

    def _run_general(self, question, session):
        start = perf_counter()
        task = TaskType.GENERAL_KNOWLEDGE.value
        work = self.receipt_root / f"knowledge-{uuid4().hex[:12]}"
        work.mkdir(parents=True, exist_ok=False)
        receipt = work / "tool_call.json"
        record = {"task": task, "tool": task, "inputs": {"question": question}, "artifact": str(receipt),
                  "new_qa_requests": 0}
        ledger = None
        try:
            with recorded_model(work, task) as (ledger, model):
                record["knowledge"] = answer_general(question, session.general_history() if session else [], self.tools.count, model)
        except (OSError, ModelError) as exc:
            record["knowledge"] = {"status": "error", "reason": str(exc)}
        finally:
            record["elapsed_seconds"] = perf_counter() - start
            record["model_requests"] = len(ledger["requests"]) if ledger is not None else 0
            write_json(receipt, record)
        return record

    def _run(self, question, *, version=None, papers=(), task="ask", live=False, paper_source="explicit"):
        task = "compare" if papers else task
        start = perf_counter()
        work = self.receipt_root / f"{task}-{uuid4().hex[:12]}"
        work.mkdir(parents=True, exist_ok=False)
        receipt = work / "tool_call.json"
        record = {"task": task, "snapshot": self.tools.index.snapshot, "artifact": str(receipt),
                  "tool": {"compare": "compare_papers", "analyze": "dimension_evidence", "ask": "retrieve_evidence"}[task],
                  "inputs": {"question": question, "paper": version, "live": live,
                             "paper_source": paper_source if (version or papers) else "none"}, "new_qa_requests": 0}
        if papers:
            record["inputs"]["papers"] = list(papers)
        ledger = None
        pipeline = getattr(self.tools, "retrieval", None)
        feedback = bool(task == "ask" and pipeline and pipeline.config.feedback)
        try:
            # Qdrant Local, the encoder and the SQLite query cache are process-wide resources.
            with self.lock:
                if papers:
                    assembled = self.tools.compare_papers(question, papers)
                elif task == "analyze":
                    assembled = self.tools.dimension_evidence(question, [version], ("method", "assumptions", "limitations"))
                else:
                    assembled = self.tools.retrieve_evidence(question, version)
                record["tool_output"] = assembled
            if live and (assembled["status"] == "evidence_ready" or feedback):
                versions = list(papers) or ([version] if version else list(dict.fromkeys(hit["version_id"] for hit in assembled["hits"])))
                budget = recorded_model(work, task, feedback=True) if feedback else recorded_model(work, task)
                with budget as (ledger, model):
                    if papers:
                        research = invoke(assembled, self.tools, model, versions, structured_compare=True)
                    else:
                        research = invoke(assembled, self.tools, model, versions, require_all_papers=version is not None)
                    if feedback:
                        assembled, research, trace = run_feedback(self.tools, assembled, research, model, invoke,
                                                                  version=version, retrieval_lock=self.lock)
                        record.update(tool_output=assembled, retrieval_feedback=trace)
                        if not version:
                            versions = list(dict.fromkeys(hit["version_id"] for hit in assembled["hits"]))
                    record["research_result"] = prepare_partial_release(assembled, research, versions,
                                                                        snapshot=self.tools.index.snapshot,
                                                                        run_id=work.name)
            elif live:
                empty = empty_contract_result(assembled)
                if empty:
                    record["research_result"] = empty
        except (OSError, KeyError, ValueError, RuntimeError, ModelError) as exc:
            record["error"] = {"type": type(exc).__name__, "reason": str(exc)}
        finally:
            record["elapsed_seconds"] = perf_counter() - start
            record["model_requests"] = len(ledger["requests"]) if ledger is not None else 0
            write_json(receipt, record)
        return self.view(record)

    def view(self, record):
        result = {key: value for key, value in record.items()
                  if key not in {"research_result", "tool_output", "retrieval_feedback"}}
        research = record.get("research_result", {})
        answer = research.get("published")
        result["answer"] = answer
        if "independent_scientific_review" in research:
            result["independent_scientific_review"] = research["independent_scientific_review"]
        if "subset_recheck" in research:
            recheck = research["subset_recheck"]
            result["subset_recheck"] = {key: recheck[key] for key in ("status", "required_model_requests", "units")}
        cited = {citation["citation_id"] for citation in answer["citations"]} if answer else set()
        if "tool_output" in record:
            assembled = public_tool(record["tool_output"])
            sections = {hit["chunk_id"]: hit["section"] for hit in assembled["hits"] if "section" in hit}
            registry = []
            for entry in assembled["registry"]:
                sources = [source_view(self.tools.index, source) for source in entry["sources"]]
                registry.append({"citation_id": entry["citation_id"], "sources": sources,
                                 "section": sections.get(entry.get("chunk_id")),
                                 "math_status": entry["math_status"], "cited": entry["citation_id"] in cited,
                                 "text": entry["text"] if sources and all(s["display_allowed"] for s in sources) else None})
            result["tool_output"] = {**assembled, "registry": registry,
                                     "hits": [{**hit, "title": self.titles[hit["version_id"]]} for hit in assembled["hits"]]}
        return result


@contextmanager
def open_workspace():
    quality_path = CAMPAIGN / "index_quality.json"
    index_dir = CAMPAIGN / "index"
    manifest_path = index_dir / "index_manifest.json"
    if not quality_path.is_file() or not manifest_path.is_file() or not (index_dir / "qdrant").is_dir():
        raise FileNotFoundError(f"Data-2.2 知识库文件缺失。请检查 {CAMPAIGN}")
    quality = read_json(quality_path)
    manifest = read_json(manifest_path)
    selected = quality.get("union_snapshot", {})
    if (quality.get("status") != "INDEX_VERIFIED" or selected.get("id") != SNAPSHOT
            or manifest.get("snapshot_id") != SNAPSHOT or manifest.get("collection") != COLLECTION):
        raise ValueError(f"索引身份不一致，RC-01 需要集合 {COLLECTION} 及快照 {SNAPSHOT}。")
    snapshot = Path(selected["path"])
    if not snapshot.is_dir():
        raise FileNotFoundError(f"Data-2.2 快照目录不存在。请检查 {snapshot}")
    # Keep a single private Qdrant copy open for the Web process. Never take a lock on the original.
    selected_config = environ.get("QRESEARCH_RETRIEVAL_CONFIG")
    retrieval = RetrievalConfig.load(Path(selected_config)) if selected_config else None
    with TemporaryDirectory(prefix="qresearch-rc01-") as temporary:
        with local_tools(snapshot, index_dir, Path(temporary), needs_dense=True, gold=GOLD, retrieval_config=retrieval) as tools:
            yield ResearchWorkspace(tools, RECEIPTS)
