"""Run the frozen V0.3.0 A/B/C experiment with a persistent, single-attempt ledger."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from evaluation.evaluate import load_questions
from ingestion.parser_runner import read_json, write_json
from ingestion.repository import corpus_lock
from ingestion.storage import digest, write_jsonl
from llm_client import ModelError, OllamaClient
from qa_generation.evidence_context import EvidenceIndex
from qa_generation.review_feedback import AB_SNAPSHOT, read_jsonl
from .answer import CONTEXT
from .chunks import TokenCounter, load_chunks
from .dense import DenseEncoder, DenseIndex, open_qdrant
from .evidence_first import initial_result, run_evidence_first
from .evidence_first_recheck import archive_inputs

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "local-runs" / "campaign-v030"
HISTORY = CAMPAIGN / "evidence-first"
PREP = HISTORY / "final-acceptance"
OUT = CAMPAIGN / "formal-evaluation"
LIMITS = {"Qwen":57, "Dense":19, "total":76}
STAGES = ("A_generate", "dense", "BC_generate", "C_verify")
TOP_K = 5


class RunStopped(RuntimeError):
    pass


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    from hashlib import sha256
    return sha256(canonical(value).encode("utf-8")).hexdigest()


def error_record(exc):
    return {"type":type(exc).__name__, "message":str(exc), "http_status":getattr(exc,"http_status",None),
            "kind":getattr(exc,"kind",None)}


class Ledger:
    """Write the reservation first and keep raw replies for safe pipeline replay."""
    def __init__(self, out, ids):
        self.path = out / "evaluation_budget.json"
        self.ids = set(ids) - {"Q16"}
        self.events = read_json(self.path)["events"] if self.path.exists() else {}
        for key, event in self.events.items():
            qid, phase = key.split(".", 1)
            if qid not in self.ids or phase not in STAGES:
                raise RunStopped(f"Unexpected operation in formal ledger: {key}")
            if event["state"] == "in_flight":
                event.update(state="interrupted", error={"kind":"delivery_unknown"})
        self.infrastructure_failed = False
        self.persist()

    def persist(self):
        counts = Counter("Dense" if key.endswith(".dense") else "Qwen" for key in self.events)
        counts["total"] = len(self.events)
        if any(counts[key] > cap for key, cap in LIMITS.items()):
            raise RunStopped("Formal evaluation budget exceeded")
        write_json(self.path, {"limits_new":LIMITS,"reserved":dict(counts),
            "remaining":{key:cap-counts[key] for key,cap in LIMITS.items()},
            "q16_reused":{"Qwen":3,"Dense":1},"events":self.events})

    def perform(self, qid, phase, request, operation):
        if qid not in self.ids or phase not in STAGES:
            raise RunStopped(f"Unplanned operation: {qid} {phase}")
        key = f"{qid}.{phase}"
        signature = fingerprint(request)
        if key in self.events:
            saved = self.events[key]
            if saved["request_sha256"] != signature:
                raise RunStopped(f"Frozen request changed: {key}")
            if saved["state"] != "completed":
                raise ModelError(f"Archived operation {key} ended as {saved['state']}")
            return saved["response"]
        event = {"state":"in_flight","request_sha256":signature}
        self.events[key] = event
        self.persist()
        start = perf_counter()
        try:
            response = operation()
        except Exception as exc:
            detail = error_record(exc)
            self.infrastructure_failed |= phase == "dense" or detail["kind"] != "structured_output_error"
            event.update(state="failed",error=detail,seconds=perf_counter()-start)
            self.persist()
            raise
        event.update(state="completed",response=response,seconds=perf_counter()-start)
        self.persist()
        return response


class MeteredModel:
    def __init__(self, model, ledger, qid, layer):
        self.model, self.ledger, self.qid, self.layer = model, ledger, qid, layer
        self.model_name, self.http = model.model_name, model.http
        self.used = set()

    def structured(self, messages, schema, **kwargs):
        verify = "coverage" in schema["properties"]
        phase = "C_verify" if verify else ("A_generate" if self.layer == "A" else "BC_generate")
        if phase in self.used or (verify and (self.layer != "C" or "BC_generate" not in self.used)):
            raise RunStopped(f"Unexpected second or out-of-order model request: {self.qid} {phase}")
        self.used.add(phase)
        return self.ledger.perform(self.qid,phase,[messages,schema,kwargs],
                                   lambda:self.model.structured(messages,schema,**kwargs))


def load_manifest(tokenizer):
    baseline = ROOT / "data" / "baseline_qa.json"
    questions = load_questions(baseline)
    plan = read_json(PREP / "evaluation_plan.json")
    assert len(questions) == 20 and digest(baseline)[0] == plan["baseline_sha256"]
    assert [(r["id"],r["question"]) for r in questions] == [(r["question_id"],r["question"]) for r in plan["items"]]
    integrity = read_json(PREP / "integrity_check.json")
    protected = {**read_json(HISTORY / "protected_inputs.json"), **integrity["frozen_core_files_sha256"],
                 **integrity["evidence_first_real_receipts_sha256"],
                 **read_json(PREP / "q16_live_review.json")["source_artifact_sha256"]}
    changed = [path for path,sha in protected.items() if digest(ROOT / path)[0] != sha]
    if changed:
        raise RunStopped(f"Protected artifacts drifted: {changed}")
    index = EvidenceIndex(ROOT / AB_SNAPSHOT)
    chunk_report, catalog = load_chunks(CAMPAIGN,index)
    assert index.snapshot == plan["snapshot_id"] and chunk_report["chunks_sha256"] == plan["index_chunks_sha256"]
    count = TokenCounter(tokenizer)
    review = read_jsonl(PREP / "manual_review.jsonl")
    q16 = next(row for row in review if row["question_id"] == "Q16")
    raw = {}
    for arm in ("A","C"):
        path = ROOT / q16["arms"][arm]["artifact"]
        [record] = read_jsonl(path)
        calls = record["prediction"]["calls"]
        assert record["question"] == q16["question"] and record["prediction"]["layer"] == arm
        assert [call["role"] for call in calls] == (["generate"] if arm=="A" else ["generate","verify"])
        assert all(call["http_status"]==200 and call["done_reason"]=="stop" for call in calls)
        raw[arm] = {**record,"artifact":str(path),"reused":True}
        if arm == "C":
            archive_inputs(path,index,catalog,count)
    assert raw["A"]["model"] == raw["C"]["model"]
    manifest = {"version":1,"question_ids":[r["id"] for r in questions],"baseline_sha256":plan["baseline_sha256"],
        "snapshot_id":index.snapshot,"index_manifest":read_json(CAMPAIGN / "index_manifest.json"),
        "tokenizer":count.identity,"model":raw["A"]["model"],"top_k":TOP_K,"context_tokens":CONTEXT,
        "runner_sha256":digest(Path(__file__))[0],"protected_hash_count":len(protected),"limits_new":LIMITS,
        "q16_artifacts":{arm:{"path":row["artifact"],"sha256":digest(Path(row["artifact"]))[0]} for arm,row in raw.items()}}
    return questions,plan,index,chunk_report,catalog,count,manifest,raw


def load_records(out, questions, q16):
    rows = {"Q16":q16}
    for question in questions:
        qid = question["id"]
        for arm in ("A","C"):
            path = out / "raw" / f"{qid}-{arm}.json"
            if not path.exists():
                continue
            if qid == "Q16":
                raise RunStopped("Q16 may only be loaded from its original artifacts")
            saved = read_json(path)
            if saved["question"] != question["question"] or saved["prediction"]["layer"] != arm:
                raise RunStopped(f"Invalid saved result: {path.name}")
            rows.setdefault(qid,{})[arm] = {**saved,"artifact":str(path)}
    return rows


def prediction_rows(qid, question, found):
    for arm in ("A","B","C"):
        archive = found.get("C" if arm == "B" else arm)
        row = {"question_id":qid,"question":question,"arm":arm,"status":"pending","artifact":None}
        if archive:
            prediction = archive["prediction"]
            row.update(artifact=archive["artifact"],status=prediction["status"])
            if arm == "B":
                candidate = prediction.get("candidate")
                row.update(status=("candidate" if candidate and candidate["claims"] else
                                   "no_candidate" if candidate is not None else prediction["status"]),
                           prediction=candidate,verification_status="unverified",reason=prediction.get("reason") if not candidate else None)
            else:
                row["prediction"] = prediction
        yield row


def export(out, questions, plan, records, ledger, catalog):
    predictions, retrieval, blind, totals = [], [], [], []
    review_path = out / "evaluation_manual_review.jsonl"
    review = {r["question_id"]:r for r in read_jsonl(review_path if review_path.exists() else PREP / "manual_review.jsonl")}
    for row in questions:
        qid = row["id"]
        saved = records.get(qid,{})
        batch = list(prediction_rows(qid,row["question"],saved))
        predictions.extend(batch)
        manual = review[qid]
        manual.setdefault("failure_review", {key:"pending_manual" for key in ("corpus","retrieval","context",
            "generation","semantic_verification","question_coverage","protocol_or_program")})
        if qid == "Q16":
            manual["assistant_precheck"] = read_json(PREP / "q16_live_review.json")["assistant_precheck"]
        for arm in batch:
            if arm["status"] == "pending":
                continue
            value = arm.get("prediction") or {}
            view = value if arm["arm"]=="B" else {k:value.get(k) for k in ("answer","citations","reason")}
            blind_id = fingerprint([plan["baseline_sha256"],qid,arm["arm"]])[:16]
            manual["arms"][arm["arm"]].update(artifact=arm["artifact"],model_outcome=arm["status"],
                prediction=view,blind_id=blind_id)
            blind.append({"id":blind_id,"question":row["question"],"status":
                "response" if arm["status"] in {"answer","partial","candidate"} else arm["status"],
                "response":{k:v for k,v in view.items() if k in {"answer","claims","citations"}},
                "rubric":manual["review_only"],"rating":"pending_manual"})
        event = ledger.events.get(qid+".dense",{})
        hits = event.get("response")
        c = saved.get("C")
        if qid == "Q16":
            hits = [dict(catalog[key],rank=rank) for rank,key in enumerate(c["hits"],1)]
        hits = [{"rank":h["rank"],"score":h.get("score"),"chunk_id":h["chunk_id"],
                 "version_id":h["version_id"],"page_numbers":h["page_numbers"]} for h in hits] if hits is not None else None
        registry = c["prediction"].get("evidence_registry") if c else None
        item = {"question_id":qid,"status":"reused" if qid=="Q16" else event.get("state","pending"),
            "hits":hits,"seconds":event.get("seconds"),"evidence_registry":registry,
            "registry_skipped":c["prediction"].get("registry_skipped") if c else None}
        retrieval.append(item)
        if hits is not None:
            manual["coverage"]["actual_retrieval"] = item
        for arm, archive in saved.items():
            for call in archive["prediction"]["calls"]:
                if call.get("requested"):
                    totals.append({"question_id":qid,"pipeline":arm,**{key:call.get(key) for key in
                        ("role","http_status","input_tokens","output_tokens","elapsed_seconds")},"reused":qid=="Q16"})
    write_jsonl(out / "evaluation_predictions.jsonl",predictions)
    write_jsonl(out / "evaluation_retrieval.jsonl",retrieval)
    write_jsonl(review_path,review.values())
    write_jsonl(out / "evaluation_blind_review.jsonl",sorted(blind,key=lambda item:item["id"]))
    costs = {"by_call":totals,"by_question":[{"question_id":qid,
        "dense_seconds":next(r["seconds"] for r in retrieval if r["question_id"]==qid),
        "pipeline_seconds":{arm:record.get("pipeline_seconds") for arm,record in rows.items()},
        "total_measured_seconds": sum(record["pipeline_seconds"] for record in rows.values()) if
            rows and all(record.get("pipeline_seconds") is not None for record in rows.values()) else None}
        for qid,rows in records.items()],
        "archived_model_calls":len(totals),"new_attempts_by_operation":{
            phase:sum(key.endswith("."+phase) for key in ledger.events) for phase in STAGES},
        "measured_totals":{key:sum(r[key] for r in totals if r[key] is not None)
            for key in ("input_tokens","output_tokens","elapsed_seconds")},
        "q16_dense_seconds":"not_recorded","currency_cost":"not_measured_local"}
    write_json(out / "evaluation_costs.json",costs)
    cohorts = {"all":[q["id"] for q in questions],
        "answerable":[q["id"] for q in questions if q["answerable"]],
        "answerable_source_matched":[p["question_id"] for p in plan["items"]
                                    if p["answerable"] and p["exact_source_versions"]],
        "human_confirmed_evidence":[qid for qid,r in review.items()
                                    if r["coverage"].get("supporting_passages") == "human_confirmed_sufficient"],
        "insufficient_information":[q["id"] for q in questions if not q["answerable"]]}
    human_metrics = {key:"pending_manual" for key in ("correct_answer_rate","question_relevance","condition_retention",
        "unsupported_claim_rate","citation_precision","citation_recall","citation_f1","correct_refusal_rate",
        "over_refusal_rate","false_admission_rate")}
    metrics = {}
    for cohort,ids in cohorts.items():
        metrics[cohort] = {}
        for arm in ("A","B","C"):
            counts = Counter(r["status"] for r in predictions if r["arm"]==arm and r["question_id"] in ids)
            available = sum(counts[label] for label in ("answer","partial","candidate"))
            metrics[cohort][arm] = {"denominator":len(ids),"outcomes":dict(counts),"valid_answer_count":available,
                                   "valid_answer_rate":available/len(ids) if ids else None, **human_metrics}
    write_json(out / "evaluation_metrics.json",metrics)
    return metrics


def execute(out, questions, index, catalog, count, manifest, q16, plan, ledger, model, dense):
    records = load_records(out,questions,q16)
    streak = Counter()
    for question in questions:
        qid, prompt = question["id"], question["question"]
        if qid == "Q16":
            continue
        saved = records.setdefault(qid,{})
        for arm in ("A","C"):
            if arm in saved:
                continue
            timer = perf_counter()
            hits = []
            try:
                if arm == "C":
                    hits = ledger.perform(qid,"dense",[prompt,TOP_K],
                                          lambda:dense.retrieve(prompt,top_k=TOP_K,query_cache=out))
            except Exception as exc:
                prediction = {**initial_result("C"), "status":"error", "reason":"retrieval_error",
                              "error":error_record(exc)}
            else:
                prediction = run_evidence_first(index,prompt,hits,count,MeteredModel(model,ledger,qid,arm),layer=arm)
            archive = out / "raw" / f"{qid}-{arm}.json"
            record = {"question":prompt,"snapshot_id":index.snapshot,"model":manifest["model"],
                      "hits":[row["chunk_id"] for row in hits],"prediction":prediction,"pipeline_seconds":perf_counter()-timer}
            write_json(archive,record)
            saved[arm] = {**record,"artifact":str(archive)}
            streak[arm] = streak[arm]+1 if prediction["status"]=="error" else 0
            print(f"{qid} {arm} {prediction['status']}",flush=True)
            if ledger.infrastructure_failed or streak[arm] >= 2:
                raise RunStopped(f"Stopped after infrastructure failure or repeated {arm} errors at {qid}")


def report(out, metrics, detail):
    rows = ["# V0.3.0 正式 A/B/C 评测","",
            f"运行状态为 {detail['state']}。{detail.get('reason','')}","",
            "Q16 复用原始回执。B 使用 C 中同一次生成的引用候选。人工质量指标在独立审核后填写。","",
            "| 范围 | 组 | 总数 | 有效输出 | 状态分布 |","|---|---|---:|---:|---|"]
    for cohort,arms in metrics.items():
        for arm, row in arms.items():
            statuses = "、".join(f"{key} {n}" for key,n in sorted(row["outcomes"].items()))
            rows.append(f"| {cohort} | {arm} | {row['denominator']} | {row['valid_answer_count']} | {statuses} |")
    rows.extend(["","有效输出统计 answer、partial 或 B 的 candidate，分母含未执行题目。",
        "正确性、引用支持、条件保留、拒答、误拒及错误放行仍按独立审核判定。零发布或零引用的相应质量指标保留空值。",
        "D04 的引用误放行和 Q16 的问题覆盖误判按真实原始档案保留。语料、检索、上下文、生成、语义核验、题意覆盖及程序问题参见统一审核表。",""])
    from ingestion.storage import atomic_output
    with atomic_output(out/"V0.3.0_EVALUATION_REPORT.md") as stream:
        stream.write("\n".join(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-tokenizer",required=True,type=Path)
    parser.add_argument("--bge-root",type=Path)
    parser.add_argument("--live",action="store_true",help="Run remaining formally budgeted questions")
    args = parser.parse_args()
    if args.live and args.bge_root is None:
        parser.error("--live requires --bge-root")
    with corpus_lock(OUT):
        questions,plan,index,chunk_report,catalog,count,manifest,q16 = load_manifest(args.qwen_tokenizer)
        path = OUT / "evaluation_manifest.json"
        if path.exists() and read_json(path) != manifest:
            raise RunStopped("Formal evaluation manifest differs")
        write_json(path,manifest)
        ledger = Ledger(OUT,manifest["question_ids"])
        detail = {"state":"prepared"}
        try:
            records = load_records(OUT,questions,q16)
            if all(len(records.get(q["id"],{}))==2 for q in questions):
                detail = {"state":"completed"}
            elif args.live:
                with OllamaClient(timeout=180) as model:
                    identity = model.identity()
                    if identity != manifest["model"]:
                        raise RunStopped("Ollama version or model revision differs from Q16")
                    encoder = DenseEncoder(args.bge_root,"cuda",8)
                    with corpus_lock(CAMPAIGN / "run-lock"), open_qdrant(CAMPAIGN) as client:
                        dense = DenseIndex(CAMPAIGN,client,encoder,chunk_report,catalog)
                        execute(OUT,questions,index,catalog,count,manifest,q16,plan,ledger,model,dense)
                detail = {"state":"completed"}
        except (RunStopped,ModelError,OSError,ValueError,RuntimeError) as exc:
            detail = {"state":"stopped","reason":str(exc)}
        except KeyboardInterrupt:
            detail = {"state":"interrupted","reason":"Explicit interrupt"}
        finally:
            metrics = export(OUT,questions,plan,load_records(OUT,questions,q16),ledger,catalog)
            write_json(OUT / "run_state.json",detail)
            report(OUT,metrics,detail)
        print(json.dumps(detail,ensure_ascii=False),flush=True)
        return int(detail["state"] in {"stopped","interrupted"})


if __name__ == "__main__":
    raise SystemExit(main())

