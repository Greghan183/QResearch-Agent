"""Freeze and run one bounded local QA pilot through the existing pipeline."""
import argparse
from collections import Counter
from contextlib import ExitStack
from hashlib import file_digest
import html
import json
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

PROJECT=Path(__file__).resolve().parents[2]
OUT = PROJECT / "local-runs" / "v061-third-pilot"
sys.path.insert(0,str(PROJECT))
from ingestion.parser_runner import read_json,write_json
from ingestion.parsers.schema import fingerprint
from ingestion.repository import corpus_lock
from ingestion.storage import write_jsonl
from ingestion.task_queue import TaskQueue
from llm_client import OllamaClient
from qa_generation import pipeline, validation_fix
from qa_generation.admission import policy_index, admission_preflight, reference_reasons
from qa_generation.quality import SINGLE_CLAIM_DRAFT, canonical
import production_revision as revision

RUNS=PROJECT/"local-runs"
V06=RUNS/"v06-data-and-integration"
PREVIOUS=RUNS/"v061-quality-review"
ARTIFACTS=OUT/"execution"
OUT.mkdir(parents=True, exist_ok=True)
PLAN_PATH=OUT/"third_pilot_frozen_tasks.json"
EXPECTED_MODEL="56671c2ab9385f9cfcb404638e32cd62d88e3501d44822208363c010179a3c90"
ORIGINAL_REQUEST=pipeline.request

def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()

def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]

def snapshot_path():
    manifest = read_json(V06/"corpus_manifest.json")
    return V06/"snapshots"/"quantumcorpus_500_open"/manifest["snapshot_id"]

def freeze():
    references=read_json(OUT/"source_pool.json")
    selection={"definition":(5,6,9,11,12,13,16,21,24,29,34,36),
               "fact":(2,8,13,18,24,31),
               "method":(0,4,5,7,8,10,12,14,16,22,25,36)}
    tasks=[]
    index=policy_index(snapshot_path())
    for group, positions in selection.items():
        for position in positions:
            source=references[group][position]
            context,anchor=source["context"],source["anchor"]
            assert context["char_start"]<=anchor["char_start"]<anchor["char_end"]<=context["char_end"]
            for ref in (context,anchor):
                assert index.resolve(ref)["text"]==ref["text"]
                assert not reference_reasons(index,ref)
            assert not admission_preflight(index,{},[context])
            identifier=f"V061-P3-{len(tasks)+1:02}"
            context={**context,"kind":"concept_definition" if group=="definition" else "research_method",
                     "topic":"L2" if group=="method" else "L1","paper_title":source["title"],
                     "target_text":anchor["text"],"pilot_id":identifier}
            tasks.append({"id":identifier,"category":group,"license":source["license"],
                          "source_anchor":anchor,"context_reference":context})
    old={r["id"] for r in rows(PREVIOUS/"review_records.jsonl")}
    old_spans=read_json(PREVIOUS/"source_evidence.json")["spans"]
    old_works={old_spans[s]["ref"]["work_id"] for r in rows(PREVIOUS/"review_records.jsonl")
               if r["cohort"] in {"round1","round2"} for s in r["source_ids"]}
    assert len(tasks)==len({t["source_anchor"]["work_id"] for t in tasks})==30
    assert not (old_works & {t["source_anchor"]["work_id"] for t in tasks})
    assert not (old & {t["id"] for t in tasks})
    write_json(PLAN_PATH,{"tasks":tasks,"tasks_sha256":fingerprint(tasks),"snapshot_id":index.snapshot,
        "source_pool_sha256":sha(OUT/"source_pool.json"),"protocol_source_sha256":sha(Path(revision.__file__)),
        "prompt_sha256":fingerprint([revision.GENERATION,revision.VERIFICATION,SINGLE_CLAIM_DRAFT]),
        "prior_qa_total":52,"cap":60,"model_revision":EXPECTED_MODEL,"auto_retry":False})

def protected():
    inputs=[PROJECT/"data/baseline_qa.json", RUNS/"campaign-data-1/gold/qa_gold.jsonl",
            RUNS/"campaign-data-2-2/frozen_cases.json",RUNS/"v04-final/frozen_questions.json",
            RUNS/"v045-live-evaluation/experiment_manifest.json",RUNS/"v048-object-retrieval/frozen_questions.json",
            RUNS/"v055-knowledge-utilization/independent_questions.json",PREVIOUS/"review_records.jsonl"]
    found={}
    def collect(node):
        if isinstance(node,list):
            for item in node:
                collect(item)
        elif isinstance(node,dict):
            for key in ("question","original_question","user_question"):
                q=node.get(key)
                if isinstance(q,str) and q.strip():
                    a=next((node[k] for k in ("reference_answer","answer") if isinstance(node.get(k),str)),"")
                    found[canonical(q)]={"question":q,"reference_answer":a}
                    break
            for value in node.values():
                if isinstance(value,(dict,list)):
                    collect(value)
    for source in inputs:
        collect(rows(source) if source.suffix==".jsonl" else read_json(source))
    return list(found.values()),{str(p.relative_to(PROJECT)):sha(p) for p in inputs}

def archive(root,queue,settings,client,item,name,messages,schema,tokens,**kw):
    if name not in {"draft","screen"} or kw:
        raise RuntimeError("No automatic repair stage is allowed")
    path=root/"requests"/item["task_id"]/(name+".json")
    if path.exists():
        raise RuntimeError("Duplicate request reservation")
    write_json(path,{"messages":messages,"schema":schema,"max_output":tokens})
    return ORIGINAL_REQUEST(root,queue,settings,client,item,name,messages,schema,tokens)

def execute():
    plan=read_json(PLAN_PATH)
    tasks=plan["tasks"]
    assert len(tasks)==30 and plan["tasks_sha256"]==fingerprint(tasks)
    assert plan["protocol_source_sha256"]==sha(Path(revision.__file__))
    assert plan["prompt_sha256"]==fingerprint([revision.GENERATION,revision.VERIFICATION,SINGLE_CLAIM_DRAFT])
    index=policy_index(snapshot_path())
    assert index.snapshot==plan["snapshot_id"]
    assert read_json(V06/"scientific_request_ledger.json")["total_scientific_requests"]==97
    assert read_json(V06/"qa_production_request_ledger.json")["cumulative"]==52
    blocked,provenance=protected()
    specs=[[task["context_reference"]] for task in tasks]
    ARTIFACTS.mkdir(exist_ok=True)
    start=perf_counter()
    results=[]
    def verify(root,queue,settings,client,item,qa,refs,index,model):
        outcome=revision.verify_once(root,queue,settings,client,item,qa,refs,index,model,request_fn=archive)
        write_json(root/"verdicts"/(item["task_id"]+".json"),outcome)
        return outcome
    with corpus_lock(ARTIFACTS/".pilot-lock"), OllamaClient(timeout=150) as client, TaskQueue(ARTIFACTS/"tasks.db") as queue:
        if (ARTIFACTS/"activated.json").exists():
            raise RuntimeError("Experiment already activated. Inspect stored receipts without resending.")
        identity=client.identity()
        assert identity["model_revision"]==EXPECTED_MODEL
        config={"snapshot_id":index.snapshot,"snapshot_path":str(snapshot_path()),"prompt_version":pipeline.PROMPT_VERSION,
            "model_identity":identity,"protected":provenance,"split_manifest":{"seed":28},
            "settings":{"seed":28,"context":4096,"question_type":None,"draft_tokens":205,"screen_tokens":180,
                        "max_attempts":1,"max_calls":60,"max_tokens":280000},
            "revision_sha256":plan["protocol_source_sha256"],"frozen_tasks_sha256":plan["tasks_sha256"]}
        write_json(ARTIFACTS/"activated.json",config)
        with ExitStack() as overrides:
            for module,name,fn in [(pipeline,"request",archive),(pipeline,"validate",revision.validate),
                (pipeline,"concise_messages",revision.generation_messages),(pipeline,"concise_draft",revision.generate_draft),
                (validation_fix,"verify_generated",verify)]:
                overrides.enter_context(patch.object(module,name,fn))
            for i,task_id in enumerate(pipeline.queue_tasks(queue,config,specs)):
                assert queue.used("qa_calls_reserved")<=58
                item=queue.claim("v061-third-pilot",task_id=task_id)
                assert item
                pipeline.process(ARTIFACTS,queue,config,client,item,i,specs[i],blocked,index)
                task=queue.get(task_id)
                data=json.loads(task["result_json"] or "{}")
                candidate=data.get("qa") or data.get("draft")
                if candidate:
                    blocked.append({"question":candidate["question"],"reference_answer":candidate["answer"]})
                results.append({"id":tasks[i]["id"],"source":tasks[i],"task":task,"result":data,
                                "independent_review":"pending"})
                write_jsonl(OUT/"third_pilot_predictions.jsonl",results)
                count=queue.used("qa_calls_reserved")
                write_json(OUT/"third_pilot_request_ledger.json",{"prior":52,"new_reserved_calls":count,"cumulative":52+count,
                    "cap":60,"raw_metrics":dict(pipeline.raw_metrics(ARTIFACTS)),"scientific_cumulative":97,"automatic_retries":0})
                print(tasks[i]["id"],task["status"],count,flush=True)
    report(results,perf_counter()-start)

def report(results,seconds):
    statuses=Counter(r["task"]["status"] for r in results)
    flags=Counter(flag for r in results for flag in r["result"].get("flags",[]))
    write_json(OUT/"third_pilot_metrics.json",{"attempted":len(results),"program_initial_admissions":statuses["SUCCEEDED"],
        "outcomes":dict(statuses),"flags":dict(flags),"seconds":seconds,"formal_gold":0})
    parts=[]
    for r in results:
        task=r["task"]["task_id"]
        raw=ARTIFACTS/"raw"/task[:24]
        requests=ARTIFACTS/"requests"/task
        result=r["result"]
        qa=result.get("qa") or result.get("draft")
        def block(title,data):
            return f"<details><summary>{title}</summary><pre>"+html.escape(json.dumps(data,ensure_ascii=False,indent=2))+"</pre></details>"
        source=r["source"]["context_reference"]
        question=qa["question"] if qa else "候选未解析，请查原始响应"
        answer=qa["answer"] if qa else ""
        parts.append(f'<article><h2>{r["id"]}</h2><p>{html.escape(question)}</p><p>{html.escape(answer)}</p>'
            f'<p>{html.escape(source["paper_title"])} · {source["version_id"]} · PDF {source["page_number"]} · '
            f'[{source["char_start"]}, {source["char_end"]})</p><blockquote>{html.escape(source["text"])}</blockquote>'
            +block("原文坐标和候选结构",{"source":r["source"],"candidate":qa})
            +block("程序和模型回执",{"result":result,"status":r["task"]["status"],
                "responses":{p.name:read_json(p) for p in raw.glob("*.json")},
                "requests":{p.name:read_json(p) for p in requests.glob("*.json")}})
            +"</article>")
    (OUT/"third_pilot_review.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>第三轮 QA 科学审核</title>'
        '<style>body{max-width:90ch;margin:2rem auto;padding:0 1rem;background:#faf9f5;color:#212d27;'
        'font:18px/1.6 "Microsoft YaHei",sans-serif}pre,blockquote{white-space:pre-wrap;overflow-wrap:anywhere}article{border-top:1px solid #a5b3aa}</style>'
        '<h1>第三轮 QA 科学审核</h1><p>先看原文、范围与问题，再展开程序回执。全部待独立审核。</p>'
        +"".join(parts)+"</html>",encoding="utf-8")

if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--live",action="store_true")
    args=cli.parse_args()
    execute() if args.live else freeze()
