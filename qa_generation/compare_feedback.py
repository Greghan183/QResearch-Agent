"""Budgeted, paired local comparison with disjoint source works."""

from collections import Counter
from pathlib import Path
import random
import re

from jsonschema import ValidationError

from ingestion.parser_runner import read_json, write_json
from ingestion.parsers.schema import fingerprint
from ingestion.storage import write_jsonl
from llm_client import ModelError, OllamaClient
from .evidence_context import EvidenceIndex, clean
from .evidence_selector import ARXIV, allocate, select
from .pipeline import BudgetExceeded, request
from .quality import (SCREEN, SINGLE_CLAIM_DRAFT, concise_draft, concise_messages, parse_response, principal_claim,
                      screen_messages, validate, words)
from .quality_feedback import (DRAFT, SCHEMA, REVISION, anchor_shortlist, bind_claims, classification,
                               content_flags, dedup_signal, generation_prompts, review_prompts)
from .review_feedback import read_jsonl

SETTINGS = {"max_calls":240,"max_tokens":1120000,"context":4096,"seed":29}
ORDER = ("concept_definition","algorithm_description","experimental_result","comparison",
         "limitation","research_method")


def keys(work):
    return {str(work["work_id"]),str(work.get("arxiv_base_id") or ""),
            str(work.get("normalized_doi") or ""),re.sub(r"\W+","",str(work.get("title") or "").lower())}-{""}


def comparison_plan(snapshot, historic, protected, limit):
    index = EvidenceIndex(snapshot)
    historical = {k for p in historic.papers.values() for k in keys(historic.works[
        historic.versions[p["version_id"]]["work_id"]])}
    historical_pdfs = {p["pdf_sha256"] for p in historic.papers.values()}
    held_arxiv = {m[1].lower() for row in protected for m in ARXIV.finditer(str(row["source"]))}
    held = {k for work in index.works.values() if str(work.get("arxiv_base_id") or "").lower() in held_arxiv
            for k in keys(work)}
    _, refs, _, _ = select(snapshot,protected,29)
    available = []
    filtered = []
    seen = set()
    for (legacy,) in allocate(refs,29):
        if keys(index.works[legacy["work_id"]]) & (held|historical) or legacy["artifact_sha256"] in historical_pdfs:
            continue
        ref = index.resolve(legacy)
        primary = principal_claim(legacy)
        if not primary:
            continue
        signature = fingerprint(words(primary).casefold())
        if signature in seen:
            continue
        seen.add(signature)
        # V0.2.8 references remain unchanged. Only compare generation where the same passage can be used.
        risks = index.flags(ref)
        if risks:
            filtered.append({"anchor_sha256":signature,"version_id":ref["version_id"],
                             "page_number":ref["page_number"],"flags":risks,"v028":"eligible","v029":"blocked"})
            continue
        anchor = locate_fact(ref, primary, index)
        if not anchor:
            continue
        if len(primary) > 250:
            continue
        text = primary.casefold()
        checks = (
            ("concept_definition",r"defined as|is called|refers to|can be defined"),
            ("experimental_result",r"experiment|we measur|our results|observed|benchmark result"),
            ("comparison",r"compared|unlike|rather than|whereas"),
            ("limitation",r"however|limitation|only when|requires|cannot|restricted"),
            ("algorithm_description",r"algorithm|decoder|decoding|train|update rule"),
        )
        kind = next((label for label,pattern in checks if re.search(pattern,text)), "research_method")
        available.append({"legacy":legacy,"anchor":anchor,"planned_type":kind,"anchor_sha256":signature})
    bins = {kind:[r for r in available if r["planned_type"]==kind] for kind in ORDER}
    selected, work_counts = [], Counter()
    while len(selected)<limit and any(bins.values()):
        for kind in ORDER:
            if not bins[kind] or len(selected)>=limit:
                continue
            options=bins[kind]
            slot=min(range(len(options)),key=lambda i:work_counts[options[i]["anchor"]["work_id"]])
            row=options.pop(slot)
            work_counts[row["anchor"]["work_id"]]+=1
            selected.append({"group_id":f"pair-{len(selected)+1:02d}",**row})
    return selected, filtered


def locate_fact(ref, fact, index):
    # Legacy quote uses whitespace-normalized text. Retain physical offsets and the source hash.
    tokens=fact.split()
    found=re.search(r"\s+".join(re.escape(t) for t in tokens), ref["text"])
    if found:
        record=index.evidence[ref["evidence_id"]]
        return index.make_ref(record,ref["char_start"]+found.start(),ref["char_start"]+found.end())
    # The legacy normalization can expand ligatures. In that case the auditable range is the original paragraph.
    if fact in words(ref["text"]):
        return ref
    return None


def call(root,queue,client,item,stage,messages,schema,tokens):
    raw = request(root,queue,SETTINGS,client,item,stage,messages,schema,tokens)
    if raw.get("model") != "qwen3.5:9b":
        raise ValueError("Model identity did not match pinned tag")
    return parse_response(raw,schema)


def arm(root,queue,client,item,label,sample,index,protected):
    from .admission import admission_preflight

    ref,anchor=sample["legacy"],sample["anchor"]
    gate=admission_preflight(index,{},[ref])
    if label=="B" and gate:
        return {"status":"not_admitted","json_valid":False,"flags":sorted(gate)}
    fact=principal_claim(ref)
    result={"status":"invalid_generation","json_valid":False}
    try:
        prompts,schema=(concise_messages(ref),SINGLE_CLAIM_DRAFT) if label=="A" else (generation_prompts(ref,fact),DRAFT)
        qa=call(root,queue,client,item,label+"_generate",prompts,schema,180)
        result={"status":"generation_abstained","json_valid":True,**qa}
        if not all(qa.values()):
            return result
        result.update({"status":"not_admitted","flags":content_flags(qa["question"],qa["answer"],[fact],protected=protected),
                       "question_type":classification(qa["question"],qa["answer"])[0]})
        if label=="A":
            draft=concise_draft(qa,ref)
            old=validate(draft,[ref],protected)
            result["v028_flags"]=old
            result["claim_evidence"]=[{**draft["key_claims"][0],"quotes":[anchor]}]
            if old:
                return result
            screen=call(root,queue,client,item,label+"_verify",screen_messages(draft,[ref],concise=True),SCREEN,180)
            result.update(screen=screen, status="admitted" if all(v for k,v in screen.items() if k!="reason") else "not_admitted")
        else:
            if result["flags"]:
                return result
            anchors=[[anchor]]
            # Same original paragraph for both arms. B may bind a second claim to an exact span within it.
            anchors.extend(group for group in index.anchors(anchor,False,legacy=True) if all(
                ref["char_start"]<=g["char_start"]<=g["char_end"]<=ref["char_end"] for g in group
            ) and group != [anchor])
            screen=call(root,queue,client,item,label+"_verify",review_prompts(qa["question"],qa["answer"],anchors),SCHEMA,600)
            claims=bind_claims(screen,anchors)
            result.update(screen=screen,claim_evidence=claims,status="admitted" if all(
                screen[name] for name in ("answer_coverage","condition_completeness","information_gain","question_specific")
            ) and all(c["support"]=="supported" and "deterministic_numeric_risk" not in c for c in claims) else "not_admitted")
    except (ValidationError, ValueError, ModelError, KeyError) as exc:
        result.update(error=f"{type(exc).__name__}: {str(exc).splitlines()[0][:180]}")
    return comparison_gate(index,sample,label,result)


def run_comparison(root, snapshot, historical, protected, queue, client, limit):
    plan_path=root/"comparison_plan.json"
    if plan_path.is_file():
        frozen=read_json(plan_path)
        if frozen["limit"] != limit or frozen["snapshot_id"] != snapshot.name:
            raise ValueError("Frozen comparison sample count or snapshot changed")
    else:
        planned,filtered=comparison_plan(snapshot,historical,protected,limit)
        frozen={"limit":limit,"snapshot_id":snapshot.name,"planned":planned,"filtered":filtered}
        write_json(plan_path,frozen)
    if not frozen["planned"]:
        raise ValueError("No independent common full-text evidence")
    index=EvidenceIndex(snapshot)
    ident_path=root/"model_identity.json"
    ident=client.identity() if client else read_json(ident_path)
    if ident_path.exists() and read_json(ident_path)!=ident:
        raise ValueError("Ollama identity changed during the frozen comparison")
    write_json(ident_path, ident)
    results=[]
    for sample in frozen["planned"]:
        key=queue.add("V029_COMPARISON",fingerprint(sample),fingerprint([REVISION,ident,SETTINGS,"comparison"]),
                      max_attempts=2)
        previous=queue.get(key)
        if previous["status"]=="SUCCEEDED":
            cached=__import__("json").loads(previous["result_json"])["data"]
            cached["arms"]={tag:comparison_gate(index,sample,tag,arm_result) for tag,arm_result in cached["arms"].items()}
            results.append(cached)
            continue
        task=queue.claim("v029-ab",task_id=key)
        if task is None:
            continue
        try:
            labels=["A","B"]
            random.Random(fingerprint([29,sample["group_id"]])).shuffle(labels)
            arms={label:arm(root,queue,client,task,label,sample,index,protected) for label in labels}
            arms["A"]={**arms["A"],"experiment_only":True}
            data={"group_id":sample["group_id"],"condition":sample["planned_type"],
                  "evidence":sample["anchor"],"common_passage":sample["legacy"]["text"],"arms":arms}
            queue.finish(task,"SUCCEEDED",result={"verified_artifact":fingerprint(data),"data":data})
            results.append(data)
            write_jsonl(root/"qa_comparison_samples.jsonl",results)
        except BudgetExceeded as exc:
            queue.defer(task,str(exc))
            break
    write_jsonl(root/"qa_comparison_samples.jsonl",results)
    details={}
    for tag in ("A","B"):
        a=[row["arms"][tag] for row in results]
        qualified=[r for r in a if r["status"]=="admitted"]
        pairs=[(i,j) for i,left in enumerate(qualified) for j,right in enumerate(qualified[i+1:],i+1) if dedup_signal(left,right)]
        receipts=[]
        for file in (root/"raw").glob(f"*/{tag}_*.json"):
            receipt=read_json(file)
            receipts.append(receipt.get("response",receipt))
        tokens={field:sum(r.get(field) or 0 for r in receipts) for field in ("input_tokens","output_tokens")}
        details[tag]={"executed":len(a),"json_valid":sum(r["json_valid"] for r in a),"admitted":len(qualified),
                      "admitted_rate":len(qualified)/len(a) if a else None,"statuses":dict(Counter(r["status"] for r in a)),
                      "information_gain_risk":sum("LOW_INFORMATION_GAIN" in r.get("flags",[]) for r in a),
                      "evidence_bound":sum(bool(r.get("claim_evidence")) for r in a),
                      "deterministic_risks":dict(Counter(x for r in a for x in r.get("flags",[]))),
                      "duplicate_pairs":pairs,"receipts":len(receipts),
                      "model_seconds":sum(r["elapsed_seconds"] for r in receipts),**tokens}
    metrics={"planned":len(frozen["planned"]),"completed_pairs":sum(all(r["arms"][k].get("question") and
             r["arms"][k].get("answer") for k in ("A","B")) for r in results),
             "evaluated_pairs":len(results),"planned_types":dict(Counter(r["planned_type"] for r in frozen["planned"])),
             "independent_works":len({r["anchor"]["work_id"] for r in frozen["planned"]}),
             "source_snapshot":snapshot.name,"model_identity":ident,"requested_model_context":4096,
             "same_source_policy":"paired original paragraph; source work/DOI/title/arXiv/PDF excludes 19-paper pilot and baseline source works",
             "non_common_filter_dispositions":len(frozen["filtered"]),"calls_reserved_all_v029":queue.used("qa_calls_reserved"),
             "historical_and_rag_eval_overlap":"none detected on source identity, with question overlap checked per arm",
             "human_ab_status":"pending","arm_metrics":details}
    write_json(root/"qa_comparison_metrics.json",metrics)
    return metrics


def comparison_gate(index,sample,label,result):
    from .admission import evaluate

    if label=="A":
        return {**result,"experiment_only":True}
    if result.get("status")!="admitted":
        return result
    gate=evaluate(index,result,[sample["legacy"]],result.get("claim_evidence",[]),
                  validation_method="comparison_gate_rechecked",
                  conditions_complete=result.get("screen",{}).get("condition_completeness") is True)
    return {**result,"status":"admitted" if gate["status"]=="admitted" else "not_admitted","admission":gate}
