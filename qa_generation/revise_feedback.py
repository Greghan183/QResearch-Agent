"""Revalidate the human edits against the original paper versions and retained source spans."""

from collections import Counter
from copy import deepcopy
import json
import re

from jsonschema import ValidationError

from ingestion.parser_runner import read_json, write_json
from ingestion.parsers.schema import fingerprint
from ingestion.storage import write_jsonl
from llm_client import ModelError
from .compare_feedback import call, locate_fact, SETTINGS
from .admission import reference_reasons, revision_gate
from .evidence_context import anchor_text, clean, COMPLETE
from .pipeline import BudgetExceeded
from .quality import canonical, compare, numbers
from .quality_feedback import (REVISION, SCHEMA, anchor_shortlist, bind_claims, classification, content_flags,
                               dedup_signal, evidence_only, review_prompts, taxonomy)
from .review_feedback import read_jsonl

BLOCK_SIGNALS = {"UNVERIFIED_MATH","REFERENCE_POLLUTION","ACKNOWLEDGEMENT_POLLUTION","TOC_POLLUTION",
                 "TABLE_STRUCTURE_LOSS","BASELINE_OVERLAP","QUESTION_ANSWER_TAUTOLOGY","INVALID_QUESTION",
                 "LOW_INFORMATION_GAIN","TERMINOLOGY_ERROR","MODALITY_ERROR","NUMERIC_ERROR","QUANTIFIER_ERROR",
                 "MISSING_THEOREM_CONDITION","MISSING_SYMBOL_DEFINITION","TEMPORAL_SCOPE_ERROR"}


def historical_features(question, answer, raw, context):
    """Detect risks in the exact legacy quote and neighboring text without reading the review."""
    flags=set()
    quote=clean(" ".join(raw))
    passage=clean(context)
    if re.search(r"\[\d+\]\s+[A-Z]",context) and len(re.findall(r"(?:^|\n)\s*\[\d+\]",context))>=3:
        if re.search(r"Journal of|Phys\.|Physical Review|doi\.org|Springer|arxiv:",quote+" "+passage,re.I) and (
                 re.search(r"^[A-Z][\w-]+,|\b20\d\d\b|Phys\.|,\s+Journal",quote,re.I)
                 or not re.search(r"\b(?:we |can be used|we show|there is|we define|this expression)\b",quote,re.I)):
            flags.add("REFERENCE_POLLUTION")
    if len(re.findall(r"\b(?:MHz|GHz|μs|µs|ns|mK)\b",passage))>=2 and len(re.findall(r"[-−]?\d+\.\d+",quote))>=5:
        flags.update(("TABLE_STRUCTURE_LOSS","CLAIM_QUOTE_MISMATCH"))
    if re.search(r"(?:码距|距离)\s*[-−]\s*\d",question) and "distance" in passage.casefold():
        flags.update(("NUMERIC_ERROR","FORMULA_PARSE_ERROR"))
    if re.search(r"might|may|not necessarily|possibly",passage,re.I) and re.search(r"会超出|必然|一定|无法避免",answer):
        flags.add("MODALITY_ERROR")
    if re.search(r"\bcan (?:choose|rule out)\b",quote,re.I) and re.match(r"不能|不存在|无法",answer):
        flags.update(("QUANTIFIER_ERROR","TRUNCATED_EVIDENCE"))
    if re.search(r"\b(?:for all |for every |for each )",quote,re.I) and re.search(r"始终|总是|保证|等于",question+answer) and not re.search(r"所有|每个|全部|任意",answer):
        flags.update(("QUANTIFIER_ERROR","MISSING_THEOREM_CONDITION"))
    if re.search(r"\b(?:by the assumption|assuming|under the assumption|definition\s+\d)",quote,re.I) and not re.search(r"根据|假设|条件|如果|定义",answer):
        flags.add("MISSING_THEOREM_CONDITION")
    if re.search(r"(?i)\bO\s*\(.*(?:polylog|log\d)",quote) and not re.search(r"其中|定义",answer):
        flags.add("MISSING_SYMBOL_DEFINITION")
        if re.search(r"log\d",quote,re.I):
            flags.add("FORMULA_PARSE_ERROR")
    if re.search(r"D_[ML]|子矩阵",question+answer) and re.search(r"子集",answer) and not re.search(r"⊆|subset|submatrix of",quote,re.I):
        flags.add("CLAIM_QUOTE_MISMATCH")
    return flags


def historical_signals(original,index,protected=()):
    refs=[index.resolve(r) for r in original["evidence_refs"]]
    claim_refs=[locate_fact(refs[c["evidence_slot"]-1],c["quote"],index) for c in original["key_claims"]]
    selected=[r for r in claim_refs if r is not None]
    regional={kind for ref in (selected or refs) for kind in index.flags(ref)}
    raw=[r["text"] for r in selected] or [c["quote"] for c in original["key_claims"]]
    flags=set(content_flags(original["question"],original["answer"],raw,regional,protected))
    if any(not r or not COMPLETE.search(clean(r["text"])) or re.match(r"^[a-z]",clean(r["text"])) for r in claim_refs):
        flags.add("TRUNCATED_EVIDENCE")
    flags.update(historical_features(original["question"],original["answer"],raw," ".join(r["text"] for r in refs)))
    anchors=[g for ref in refs for g in index.anchors(ref,False)]
    proven=evidence_only(original["question"],original["answer"],anchors)
    if proven and all(clean(c["quote"]) not in [anchor_text(anchors[i-1]) for claim in proven["claims"] for i in claim["anchors"]]
                      for c in original["key_claims"]):
        flags.add("CLAIM_QUOTE_MISMATCH")
    return sorted(flags)


def revision_record(original,item):
    review=item["original_review"]
    kind=item["revision_kind"] or review["decision"]
    question=review["revised_question"] if kind=="revise_qa" else original["question"]
    answer=review["revised_answer"] if kind=="revise_qa" else original["answer"]
    label,difficulty=classification(question,answer)
    return {"qa_id":("qa-rev-"+fingerprint([REVISION,original["qa_id"],review["binding_sha256"],kind,question,answer]))
            if kind.startswith("revise_") else original["qa_id"],
            "parent_qa_id":original["qa_id"],"review_order":review["review_order"],"review_kind":kind,
            "original_binding_sha256":review["binding_sha256"],"original_decision":review["decision"],
            "corpus_snapshot_id":original["corpus_snapshot_id"],"source_version_ids":original["source_version_ids"],
            "question":question,"answer":answer,"question_type":label,"difficulty":difficulty,
            "human_review_status":"pending_reconfirmation" if kind.startswith("revise_") else "original_"+review["decision"],
            "risk_flags":[],"revision_policy":REVISION}


def prepare(original,item,index,protected):
    record=revision_record(original,item)
    review=item["original_review"]
    refs=[index.resolve(r) for r in original["evidence_refs"]]
    anchors=[group for group in anchor_shortlist(index,refs,record["question"],record["answer"])
             if not any(reference_reasons(index,ref) for ref in group)]
    record.update(original_evidence=refs, candidate_context=anchors)
    original_quotes=[locate_fact(refs[c["evidence_slot"]-1],c["quote"],index) for c in original["key_claims"]]
    original_quotes=[r for r in original_quotes if r is not None]
    use_original=review["decision"] in {"accept","uncertain","reject"}
    regional={flag for ref in original_quotes for flag in index.flags(ref)} if use_original else set()
    evidence_text=[r["text"] for r in original_quotes] if use_original else []
    flags=content_flags(record["question"],record["answer"],evidence_text,regional,protected)
    record["risk_flags"]=flags
    if review["decision"]=="reject":
        record.update(status="rejected_human",reason=review["comment"])
    elif review["decision"]=="uncertain":
        record.update(status="uncertain_human",reason=review["comment"],
                      suggested_edits={"question":review["revised_question"],"answer":review["revised_answer"]})
    elif item["criteria_status"]["evidence_support"] in {"fail","uncertain"}:
        record.update(status="needs_context",reason="Human evidence support requires confirmation")
    elif record["review_kind"]=="revise_evidence":
        # Align to the entire original page before shortlisting so supporting clauses cannot be lost.
        candidates=[g for ref in refs for g in index.anchors(ref,False)]
        screen=evidence_only(record["question"],record["answer"],candidates)
        if screen:
            record.update(status="auto_admitted",reason=screen["reason"],claim_evidence=bind_claims(screen,candidates),
                          validation_status="deterministic_source_alignment")
        else:
            record.update(status="needs_context",reason="Direct claim anchors could not be located")
    elif set(flags)&BLOCK_SIGNALS or not anchors:
        record.update(status="needs_context",reason="Deterministic evidence, scientific scope or mathematics gate")
    return record


def semantic(root,queue,client,item,record,*,repair=False):
    anchors=record["candidate_context"]
    try:
        messages=review_prompts(record["question"],record["answer"],anchors)
        schema=SCHEMA
        if repair:
            messages[0]["content"]+=" 此次只修复无效 JSON。请勿复述答案。各理由压缩为最多20字。"
            schema=deepcopy(SCHEMA)
            schema["properties"]["claims"]["maxItems"]=4
            schema["properties"]["claims"]["items"]["properties"]["anchors"]["items"]["maximum"]=len(anchors)
        result=call(root,queue,client,item,"revision_verify_repair" if repair else "revision_verify",
                    messages,schema,800 if repair else 690)
        claims=bind_claims(result,anchors)
        bound=[q["exact_quote"] for c in claims for q in c["quotes"]]
        flags=sorted(set(record["risk_flags"])|set(content_flags(record["question"],record["answer"],bound)))
        valid=(not (set(flags)&BLOCK_SIGNALS) and all(result[x] for x in ("answer_coverage","condition_completeness","information_gain","question_specific"))
               and all(c["support"]=="supported" and not c.get("deterministic_numeric_risk") for c in claims))
        return {**record,"status":"auto_admitted" if valid else "needs_context","validation_status":"model_screened",
                "reason":result["reason"],"screen":result,"claim_evidence":claims,"risk_flags":flags}
    except (ValidationError, ValueError, KeyError, ModelError) as exc:
        return {**record,"status":"needs_context","reason":f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"}


def repair_revision(root,queue,client,record,ident):
    if not record.get("reason","").startswith(("ValueError: Incomplete structured response",
                                               "ValueError: Claim cites an unknown anchor","ValidationError:")):
        return record
    key=queue.add("V029_REVALIDATION_REPAIR",fingerprint(record),
                  fingerprint([ident,REVISION,"bounded_revision_verification_repair_v1"]),max_attempts=1)
    saved=queue.get(key)
    if saved["status"]=="SUCCEEDED":
        result=json.loads(saved["result_json"])
        if result["verified_artifact"]!=fingerprint(result["data"]):
            raise ValueError("Saved revision repair checksum differs")
        return result["data"]
    if not client:
        return record
    task=queue.claim("v029-revision-repair",task_id=key)
    if not task:
        return record
    try:
        repaired=semantic(root,queue,client,task,record,repair=True)
        repaired.update(initial_validation_error=record["reason"],repair_attempted=True)
        queue.finish(task,"SUCCEEDED",result={"verified_artifact":fingerprint(repaired),"data":repaired})
        return repaired
    except BudgetExceeded as exc:
        queue.defer(task,str(exc))
        return record


def run_revision(root,imported,originals,index,protected,queue,client,*,repair=False):
    out=[]
    identity_path=root/"model_identity.json"
    ident = client.identity() if client else (read_json(identity_path) if identity_path.is_file() else None)
    if ident:
        if identity_path.exists() and read_json(identity_path)!=ident:
            raise ValueError("Local model revision does not match this campaign")
        write_json(identity_path,ident)
    for item in imported:
        review=item["original_review"]
        record=prepare(originals[review["qa_id"]],item,index,protected)
        if "status" in record:
            out.append(record)
            continue
        key=queue.add("V029_REVALIDATE",fingerprint([record,review]),fingerprint([REVISION,ident,SETTINGS,"revision"]),
                      max_attempts=2)
        saved=queue.get(key)
        if saved["status"]=="SUCCEEDED":
            result=json.loads(saved["result_json"])
            if result["verified_artifact"] != fingerprint(result["data"]):
                raise ValueError("A saved revision failed its receipt checksum")
            out.append(repair_revision(root,queue,client,result["data"],ident) if repair else result["data"])
            continue
        task=queue.claim("v029-revision",task_id=key)
        if not task:
            out.append({**record,"status":"pending","reason":"Revision task lease or retry not ready"})
            continue
        try:
            result=semantic(root,queue,client,task,record)
            queue.finish(task,"SUCCEEDED",result={"verified_artifact":fingerprint(result),"data":result})
            out.append(repair_revision(root,queue,client,result,ident) if repair else result)
        except BudgetExceeded as exc:
            queue.defer(task,str(exc))
            out.append({**record,"status":"pending","reason":str(exc)})
    # Keep the earlier human accept when an equivalent candidate is admitted.
    accepted=[]
    for row in sorted(out,key=lambda r:(r["original_decision"]!="accept",r["review_order"])):
        if row["status"]!="auto_admitted":
            continue
        gate=revision_gate(index,row)
        row["admission_policy"]=gate["policy"]
        if gate["status"]!="admitted":
            row.update(status=gate["status"],risk_flags=sorted(set(row["risk_flags"])|set(gate["reasons"])))
            continue
        hit=next((prev["qa_id"] for prev in accepted if dedup_signal(prev,row)),None)
        if hit:
            row.update(status="duplicate_pending_review",duplicate_of=hit)
        else:
            accepted.append(row)
    rejects=[r for r in out if r["status"]=="rejected_human"]
    uncertain=[r for r in out if r["status"] not in {"rejected_human","auto_admitted"}]
    revised=[r for r in out if r["original_decision"]=="revise"]
    for name,value in (("revised_qa_candidates",revised),("accepted_qa",accepted),("rejected_qa",rejects),("uncertain_qa",uncertain)):
        write_jsonl(root/(name+".jsonl"),value)
    report={"processed_revisions":len(revised),"evidence_only_revisions":sum(r["review_kind"]=="revise_evidence" for r in revised),
            "evidence_only_fixed":sum(r["review_kind"]=="revise_evidence" and r["status"]=="auto_admitted" for r in revised),
            "counts":dict(Counter(r["status"] for r in out)),"human_reconfirmed_revisions":0,
            "auto_admitted_revisions_pending_reconfirmation":sum(r["human_review_status"]=="pending_reconfirmation" for r in accepted),
            "auto_admitted_originals":sum(r["original_decision"]=="accept" for r in accepted),
            "question_types":dict(Counter(r["question_type"] for r in accepted)),
            "difficulty":dict(Counter(r["difficulty"] for r in accepted)),
            "technical_repair_attempts_used":sum(bool(r.get("repair_attempted")) for r in out),
            "calls_reserved_all_v029":queue.used("qa_calls_reserved")}
    write_json(root/"qa_revision_report.json",report)
    pairs=duplicate_watch(imported,out)
    write_json(root/"qa_duplicate_diagnostics.json",pairs)
    return report


def duplicate_watch(imported,out):
    by_order={r["review_order"]:r for r in out}
    pairs={}

    def facts(row):
        text=row["question"]+" "+row["answer"]
        technical=set(re.findall(r"[A-Z][A-Z0-9-]{1,}|[0-9]+[a-z](?![A-Za-z])",text))
        technical.update(term for term in ("着色","样本复杂度","综合征","经典通信","纠缠子空间","旋转策略","验证算符") if term in text)
        claims={canonical(c["claim"]) for c in row.get("claim_evidence",[]) if c["support"]=="supported"}
        binding=numbers(text)
        return technical,claims,binding

    for item in imported:
        human=item["original_review"]
        note=human["comment"]
        if not re.search(r"重复|知识点",note):
            continue
        for match in re.finditer(r"第\s*(\d+)\s*条",note):
            left,right=sorted([human["review_order"],int(match[1])])
            if left==right or left not in by_order or right not in by_order:
                continue
            a,b=by_order[left],by_order[right]
            same_work=bool(set(a["source_version_ids"])&set(b["source_version_ids"]))
            a_terms,a_claims,a_numbers=facts(a)
            b_terms,b_claims,b_numbers=facts(b)
            pairs[(left,right)]={"review_orders":[left,right],"human_comment_suggested_review":True,
                                 "common_technical_markers":sorted(a_terms&b_terms),
                                 "distinct_technical_markers":[sorted(a_terms-b_terms),sorted(b_terms-a_terms)],
                                 "matching_supported_claim_count":len(a_claims&b_claims),
                                 "different_numeric_context":a_numbers!=b_numbers,
                                 "exact_or_near_text":dedup_signal(a,b),
                                 "question_similarity":round(compare(canonical(a["question"]),canonical(b["question"])),4),
                                 "same_source_version":same_work,"disposition":"review_core_fact_and_conditions"}
    return list(pairs.values())


def regress(root,imported,originals,index,protected):
    labelled, detections=[],[]
    reference_total, hits, safe, false=0,0,0,0
    for item in imported:
        review=item["original_review"]
        qa=originals[review["qa_id"]]
        expected=taxonomy(review["comment"])
        if item["criteria_status"]["evidence_support"] in {"fail","uncertain"}:
            if not any(row["label"]=="UNSUPPORTED_CLAIM" for row in expected):
                expected.append({"label":"UNSUPPORTED_CLAIM","source":"automatic_interpretation_of_human_criterion",
                                 "basis":item["criteria_status"]["evidence_support"]})
        flags=historical_signals(qa,index,protected)
        labels={r["label"] for r in expected}
        comparison=labels&set(flags)
        reference_total+=bool(labels)
        hits+=bool(comparison)
        ordinary_accept=(review["decision"]=="accept" and "UNVERIFIED_MATH" not in flags)
        safe+=ordinary_accept
        false+=ordinary_accept and bool(set(flags)&BLOCK_SIGNALS)
        labelled.append({"qa_id":qa["qa_id"],"review_order":review["review_order"],"human_decision":review["decision"],
                         "labels":expected,"content_detected":[{"label":flag,"source":"deterministic_original_qa_evidence"} for flag in flags]})
        detections.append({"qa_id":qa["qa_id"],"review_order":review["review_order"],"content_flags":flags,
                           "comment_labels":sorted(labels),"matched":sorted(comparison),"ordinary_human_accept":ordinary_accept})
    write_jsonl(root/"qa_error_labels.jsonl",labelled)
    analysis={"scope":"100 reviewed development records; labels are automated, multi-label",
              "comment_pattern_counts":dict(Counter(r["label"] for item in labelled for r in item["labels"])),
              "content_detector_counts":dict(Counter(r["label"] for item in labelled for r in item["content_detected"])),
              "original_difficulty":dict(Counter(o["difficulty"] for o in originals.values())),
              "original_question_types":dict(Counter(o["question_type"] for o in originals.values()))}
    write_json(root/"qa_error_analysis.json",analysis)
    report={"records":len(detections),"reference_records_with_comment_labels":reference_total,
            "records_with_at_least_one_matched_label":hits,"ordinary_human_accept_records":safe,
            "ordinary_human_accept_flagged_by_blocking_heuristics":false,
            "reference_note":"agreement with automatically classified comments, not an independent accuracy estimate",
            "records_detail":detections}
    write_json(root/"qa_regression_report.json",report)
    return {k:v for k,v in report.items() if k!="records_detail"}
