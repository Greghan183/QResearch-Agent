"""Validate the supplied reviewer artifacts against the frozen review bundle."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json
import shutil
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[2]
OUT = ROOT / "local-runs" / "v061-third-pilot"
OUT.mkdir(parents=True, exist_ok=True)
STAGED=OUT/"review-import"
NAMES=("V0.6.1_AI_SCIENTIFIC_REVIEW.md","v061_ai_scientific_review.jsonl","v061_ai_scientific_review_summary.json")
LOCAL=ROOT/"local-runs/v061-ai-review"
DOWNLOADS=Path.home() / "Downloads"
INPUT=LOCAL if all((LOCAL/n).exists() for n in NAMES) else DOWNLOADS
BUNDLE=ROOT/"local-runs/v061-quality-review/v061_independent_review_bundle.zip"
STATE="ai_assisted_pending_human_confirmation"

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def dump(name,obj):
    (STAGED/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def write_rows(name,rows):
    (STAGED/name).write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rows),encoding="utf-8")

def main():
    payload={name:(INPUT/name).read_bytes() for name in NAMES}
    summary=json.loads(payload[NAMES[2]])
    assert summary["review_status"]==STATE
    assert sha256(BUNDLE.read_bytes()).hexdigest()==summary["input_bundle_sha256"]
    review=[json.loads(s) for s in payload[NAMES[1]].decode("utf-8-sig").splitlines() if s]
    statuses=set()
    with ZipFile(BUNDLE) as z:
        assert z.testzip() is None
        manifest=json.loads(z.read("review_manifest.json"))
        checks=manifest["bundle_file_checksums"]
        assert len(checks)==summary["bundle_checksums_verified"]
        for name,entry in checks.items():
            assert sha256(z.read(name)).hexdigest()==entry["sha256"]
        originals={r["id"]:r for l in z.read("review_records.jsonl").decode().splitlines() if (r:=json.loads(l))}
        source=json.loads(z.read("source_evidence.json"))["spans"]
    assert len(source)==summary["source_span_count"]
    assert len(review)==len(originals)==len({r["id"] for r in review})==summary["records"]==70
    revisions=[]
    recommendations=[]
    mismatches=[]
    for row in review:
        base=originals[row["id"]]
        for field in ("question","answer","cohort","source_ids"):
            assert row[field]==base[field], (row["id"],field)
        assert row["display_id"]==base.get("display_id",base["id"])
        assert row["review_status"]==STATE
        spans=[{k:v for k,v in source[x].items() if k in {"id","version","physical_page","char_span","coordinate_system","published_title"}} for x in base["source_ids"]]
        assert spans==row["sources"], row["id"]
        program=base["program"]
        expected=program.get("actual_task_status",program.get("status"))
        screen=(program.get("screen") or {}).get("parsed")
        admitted=program.get("in_initial_admitted_file",False) if base["cohort"]!="scientific" else None
        assert (row["historical_program_status"],row["historical_initial_admission"],row["historical_screen"])==(expected,admitted,screen),row["id"]
        assert row["verdict"] in {"完整支持","局部支持","有误","缺证"}
        public=base["cohort"]=="public"
        if public:
            state="selective_evidence_plan" if int(row["display_id"].split("-")[-1])<=7 else "quarantined_template_excluded_from_target"
        else:
            state={"完整支持":"pending_human_confirmation","局部支持":"pending_revision","有误":"quarantined_pending_revision","缺证":"quarantined_missing_evidence"}[row["verdict"]]
        recommendations.append({"id":row["id"],"display_id":row["display_id"],"cohort":row["cohort"],
            "review_status":STATE,"scientific_verdict":row["verdict"],"disposition":state,
            "historical_program_status":expected,"counts_as_new_admission":False,
            "supplement_plan":([{"source_ids":row["source_ids"],"source_metadata":base.get("source_metadata",[]),
                    "goal":"确认完整原文、精确版本、页码、许可及必要范围后独立复核"}]
                    if state=="selective_evidence_plan" else [])})
        if not public and row["suggested_revision"] and row["verdict"] in {"局部支持","有误"}:
            revision=row["suggested_revision"]
            key=sha256(json.dumps([row["id"],revision],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
            revisions.append({"revision_id":key,"supersedes_only_if_future_reviewed":row["id"],
                "proposal":revision,"source_ids":row["source_ids"],"review_status":STATE,
                "verification_status":"not_reverified","counts_as_new_admission":False})
    recomputed={cohort:dict(Counter(r["verdict"] for r in review if r["cohort"]==cohort)) for cohort in summary["cohorts"]}
    assert recomputed==summary["cohorts"]
    for admitted,key in [(True,"round2_initial_admitted"),(False,"round2_initial_rejected")]:
        counts=Counter(r["verdict"] for r in review if r["cohort"]=="round2" and r["historical_initial_admission"]==admitted)
        assert summary[key]==dict(n=sum(counts.values()),full=counts["完整支持"],partial=counts["局部支持"],incorrect=counts["有误"])
    STAGED.mkdir(exist_ok=True)
    for name,blob in payload.items():
        (STAGED/name).write_bytes(blob)
    write_rows("assisted_review_import.jsonl",review)
    write_rows("historical_dispositions.jsonl",recommendations)
    write_rows("revision_proposals.jsonl",revisions)
    dump("import_manifest.json",{"input_path":str(INPUT),"input_files":{name:sha256(blob).hexdigest() for name,blob in payload.items()},
        "bundle_sha256":summary["input_bundle_sha256"],"verified_bundle_files":len(checks),"records":len(review),
        "bound_sources":len(source),"review_status":STATE,"cohorts":recomputed,"revision_proposals":len(revisions),
        "dispositions":dict(Counter(x["disposition"] for x in recommendations)),"new_formal_admissions":0})
    print(len(review),"records",len(revisions),"proposals")

if __name__=="__main__":
    main()
