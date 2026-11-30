"""One bounded repair for arms whose verification response could not be parsed."""

from collections import Counter
from copy import deepcopy
import json

from jsonschema import ValidationError

from ingestion.parser_runner import read_json, write_json
from ingestion.parsers.schema import fingerprint
from ingestion.storage import digest, write_jsonl
from llm_client import ModelError
from .compare_feedback import call, comparison_gate
from .pipeline import BudgetExceeded
from .quality import SCREEN, concise_draft, screen_messages
from .quality_feedback import SCHEMA, bind_claims, review_prompts
from .review_feedback import read_jsonl


def repairable(candidate):
    return bool(candidate.get("question") and candidate.get("answer")
                and candidate.get("error","").startswith(("ValueError: Incomplete structured response",
                    "ValueError: Claim cites an unknown anchor","ValidationError:")))


def repair_arm(root, queue, client, task, arm, sample, candidate, index):
    qa={k:candidate[k] for k in ("question","answer")}
    ref, anchor=sample["legacy"],sample["anchor"]
    if arm=="A":
        messages=screen_messages(concise_draft(qa,ref),[ref],concise=True)
        schema=SCREEN
    else:
        anchors=[[anchor]]
        anchors.extend(group for group in index.anchors(anchor,False,legacy=True) if
                       group!=[anchor] and all(ref["char_start"]<=g["char_start"]<=g["char_end"]<=ref["char_end"] for g in group))
        messages=review_prompts(qa["question"],qa["answer"],anchors)
        schema=deepcopy(SCHEMA)
        schema["properties"]["claims"]["maxItems"]=3
        schema["properties"]["claims"]["items"]["properties"]["anchors"]["items"]["maximum"]=len(anchors)
    messages[0]["content"]+=" 此次修复只提交完整 JSON，理由每项不超过20字。编号必须在提供的范围内，不重复内容。"
    result={**candidate,"initial_validation_error":candidate["error"],"repair_attempted":True}
    try:
        screen=call(root,queue,client,task,arm+"_verify_repair",messages,schema,260 if arm=="A" else 720)
        if arm=="A":
            allowed=all(v for k,v in screen.items() if k!="reason")
        else:
            claims=bind_claims(screen,anchors)
            result["claim_evidence"]=claims
            allowed=all(screen[k] for k in ("answer_coverage","condition_completeness","information_gain","question_specific"))
            allowed=allowed and all(c["support"]=="supported" and "deterministic_numeric_risk" not in c for c in claims)
        result.update(screen=screen,status="admitted" if allowed else "not_admitted")
        result.pop("error",None)
    except (ValueError,ValidationError,ModelError,KeyError) as exc:
        result["error"]=f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
    return comparison_gate(index,sample,arm,result)


def repair(root, plan, queue, client, index):
    samples=root/"qa_comparison_samples.jsonl"
    metrics=root/"qa_comparison_metrics.json"
    before=root/"qa_comparison_first_pass.jsonl"
    before_metrics=root/"qa_comparison_first_pass_metrics.json"
    if not before.is_file():
        write_jsonl(before,read_jsonl(samples))
        write_json(before_metrics,read_json(metrics))
    initial=read_json(before_metrics)
    report_path=root/"comparison_repair_report.json"
    if report_path.is_file() and read_json(report_path)["final_comparison_sha256"] == digest(samples)[0]:
        return read_json(metrics)
    records=read_jsonl(before)
    by_id={r["group_id"]:r for r in plan["planned"]}
    repairs=Counter()
    for row in records:
        for arm,candidate in row["arms"].items():
            if not repairable(candidate):
                continue
            key=queue.add("V029_COMPARISON_REPAIR",fingerprint([row["group_id"],arm,candidate]),
                          fingerprint([plan["snapshot_id"],initial["model_identity"],"bounded_verification_repair_v1"]),
                          max_attempts=1)
            saved=queue.get(key)
            if saved["status"]=="SUCCEEDED":
                result=json.loads(saved["result_json"])
                if result["verified_artifact"]!=fingerprint(result["data"]):
                    raise ValueError("Saved verification repair checksum differs")
                row["arms"][arm]=result["data"]
                repairs[arm]+=1
                continue
            task=queue.claim("v029-ab-repair",task_id=key)
            if task is None:
                continue
            try:
                revised=repair_arm(root,queue,client,task,arm,by_id[row["group_id"]],candidate,index)
                queue.finish(task,"SUCCEEDED",result={"verified_artifact":fingerprint(revised),"data":revised})
                row["arms"][arm]=revised
                repairs[arm]+=1
            except BudgetExceeded as exc:
                queue.defer(task,str(exc))
    for row in records:
        row["arms"]={tag:comparison_gate(index,by_id[row["group_id"]],tag,value)
                     for tag,value in row["arms"].items()}
    write_jsonl(samples,records)
    final=deepcopy(initial)
    for tag in ("A","B"):
        rows=[r["arms"][tag] for r in records]
        a=final["arm_metrics"][tag]
        a["first_pass_admitted"]=a["admitted"]
        a["admitted"]=sum(r["status"]=="admitted" for r in rows)
        a["admitted_rate"]=a["admitted"]/len(rows) if rows else None
        a["statuses"]=dict(Counter(r["status"] for r in rows))
        a["evidence_bound"]=sum(bool(r.get("claim_evidence")) for r in rows)
        a["technical_errors_remaining"]=sum(bool(r.get("error")) for r in rows)
        receipts=[read_json(file)["response"] for file in (root/"raw").glob(f"*/{tag}_verify_repair.json")]
        a["receipts"]+=len(receipts)
        for target,source in (("model_seconds","elapsed_seconds"),("input_tokens","input_tokens"),("output_tokens","output_tokens")):
            a[target]+=sum(r.get(source) or 0 for r in receipts)
    final["calls_reserved_all_v029"]=queue.used("qa_calls_reserved")
    final["bounded_verification_repairs"]=dict(repairs)
    write_json(metrics,final)
    write_json(report_path,{"final_comparison_sha256":digest(samples)[0],"repairs":dict(repairs),
                            "primary_candidates_regenerated":0,"failure_budget":"one per arm for invalid verification"})
    return final
