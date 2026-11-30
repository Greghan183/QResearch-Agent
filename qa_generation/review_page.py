"""Build local review files, keeping the A/B answer key outside the HTML."""

from collections import Counter
import json
from pathlib import Path
import random

from ingestion.parser_runner import read_paper, write_json
from ingestion.storage import atomic_output, write_jsonl
from .review_feedback import METRICS, read_jsonl


def json_for_script(value):
    return json.dumps(value,ensure_ascii=False).replace("<","\\u003c").replace("\u2028","\\u2028").replace("\u2029","\\u2029")


def prepare_blind(results):
    reviews, secret = [], []
    rng=random.Random(29030)
    sides=["A","B"]*(len(results)//2)+(["A"] if len(results)%2 else [])
    rng.shuffle(sides)
    for item, tag in zip(results,sides):
        other="A" if tag=="B" else "B"
        record={"pair_id":item["group_id"],"evidence":item["common_passage"],
                "source":{k:item["evidence"][k] for k in ("version_id","page_number","source_url","content_hash")}}
        for side, arm in (("left",tag),("right",other)):
            candidate=item["arms"][arm]
            record[side]={k:candidate.get(k,"") for k in ("question","answer")}
        reviews.append(record)
        secret.append({"pair_id":item["group_id"],"left_pipeline":tag,"right_pipeline":other})
    return reviews,secret


def export_review(root,imported,samples):
    verified={}
    for name in ("revised_qa_candidates","accepted_qa","uncertain_qa","rejected_qa"):
        file=root/(name+".jsonl")
        if file.exists():
            verified.update({r["parent_qa_id"]:r for r in read_jsonl(file)})
    items=[]
    locations={}
    for item in imported:
        original_review=item["original_review"]
        sam=samples[original_review["qa_id"]]
        revised=verified.get(sam["qa_id"],{})
        versions=sam["source_version_ids"]
        for version in versions:
            if version not in locations:
                _,path,_=read_paper(Path("local-runs/campaign-v027-20").resolve(),version)
                locations[version]=path.as_uri()
        items.append({"sample":sam,"review":original_review,"revision_kind":item["revision_kind"],
                      "revised_status":revised.get("status"),"spans":[r for c in revised.get("claim_evidence",[])
                          for r in c["quotes"]],"pdf_urls":[locations[ref["version_id"]]+"#page="+str(ref["page_number"])
                          for ref in sam["evidence_refs"]]})
    comparison=root/"qa_comparison_samples.jsonl"
    pairs,key=prepare_blind(read_jsonl(comparison) if comparison.exists() else [])
    write_jsonl(root/"qa_review_ab_key.jsonl",key)
    template=(Path(__file__).with_name("resources")/"review_v029.html").read_text(encoding="utf-8")
    with atomic_output(root/"qa_review_ab.html") as stream:
        stream.write(template.replace("__REVIEW_PAYLOAD__",json_for_script({"reviews":items,"pairs":pairs,"metrics":METRICS})))
    report={"pilot_review_rows":len(items),"pairs":len(pairs),"awaiting_user_ab_review":len(pairs),
            "decision_counts":dict(Counter(row["review"]["decision"] for row in items)),
            "html":str(root/"qa_review_ab.html")}
    write_json(root/"review_export_report.json",report)
    return report
