"""Import human feedback while preserving the frozen QA dataset."""

from collections import Counter
import json
from pathlib import Path

from ingestion.parser_runner import write_json
from ingestion.storage import digest, write_jsonl
from .pipeline import review_binding, verify_dataset

FORMAT = "manual_review_intermediate_v1"
DECISIONS = {"accept", "revise", "reject", "uncertain"}
METRICS = ("question_quality", "answer_correctness", "evidence_support", "answer_completeness", "conditions", "source_quality")
PILOT = "81f056a44d38113ec119db9f0d941ed77ef68a83f7f62c4f26af686b309a0f1f"
SNAPSHOT = "5cd996f54d1a7984cbacb98968e44877a69ab452a3f276bfe15caacf7439b7c8"
PILOT_DS = Path("local-runs/campaign-v028/qa-pilot/datasets")/PILOT
PILOT_SNAPSHOT = Path("local-runs/campaign-v027-20/snapshots/corpus-pilot")/SNAPSHOT
AB_SNAPSHOT = Path("local-runs/campaign-v028/b1/snapshots/v028-partial-37")/"83140abcbbbb10da7a07422bcf031435ed280f3cd688968aad15a51983d98e3e"


def read_jsonl(path):
    def unique(items):
        value = dict(items)
        if len(items) != len(value):
            raise ValueError("Duplicate JSON object key")
        return value
    return [json.loads(line, object_pairs_hook=unique) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def pilot(dataset):
    manifest = verify_dataset(dataset)
    if manifest["dataset_id"] != PILOT or manifest["snapshot_id"] != SNAPSHOT:
        raise ValueError("This review is bound to the frozen 19-paper QA-Pilot")
    original = {r["qa_id"]:r for r in read_jsonl(dataset/"accepted.jsonl")}
    samples = read_jsonl(dataset/"qa_review_samples.jsonl")
    if len(original) != 100 or len(samples) != 100 or {r["review_order"] for r in samples} != set(range(1, 101)):
        raise ValueError("Incomplete frozen pilot")
    for sample in samples:
        item = original.get(sample["qa_id"])
        if (not item or any(sample[k] != v for k,v in item.items())
                or sample["binding_sha256"] != review_binding(item)):
            raise ValueError("Original QA sample and binding differ")
    return original, {r["qa_id"]:r for r in samples}


def validate_reviews(source, dataset):
    originals, samples = pilot(dataset)
    result, issues, seen = [], [], set()
    for review in read_jsonl(source):
        key = review["qa_id"]
        sample = samples.get(key)
        if key in seen or not sample or review.get("format") != FORMAT:
            raise ValueError(f"Duplicate, invalid or unrecognized review: {key}")
        if any(review[k] != sample[k] for k in ("binding_sha256", "corpus_snapshot_id", "review_order")):
            raise ValueError(f"Feedback is not bound to its original QA: {key}")
        seen.add(key)
        if review["decision"] not in DECISIONS or not review["comment"].strip():
            raise ValueError(f"Review is missing a decision/comment: {key}")
        criteria = review["criteria"]
        if set(criteria) != set(METRICS) or not all(v in {"", "pass", "fail", "uncertain"} for v in criteria.values()):
            raise ValueError(f"Invalid criteria values: {key}")
        changes = bool(review["revised_question"].strip()), bool(review["revised_answer"].strip())
        revision_kind = None
        if review["decision"] == "revise":
            mode=review.get("review_mode","")
            if mode not in {"","revise_qa","revise_evidence"} or mode=="revise_evidence" and any(changes):
                raise ValueError(f"Revision mode and submitted fields conflict: {key}")
            if all(changes):
                revision_kind = "revise_qa"
            elif not any(changes) and (mode=="revise_evidence" or not mode and rebind_intent(review["comment"])):
                revision_kind = "revise_evidence"
            else:
                revision_kind = "incomplete_revision"
                issues.append({"qa_id":key,"issue":revision_kind})
        result.append({"original_review":review, "revision_kind":revision_kind,
                       "criteria_status":{k:criteria[k] or "missing" for k in METRICS},
                       "reviewer_status":"provided" if review["reviewer"].strip() else "missing"})
    if seen != set(originals):
        raise ValueError(f"Incomplete review set: {len(seen)}/{len(originals)}")
    result.sort(key=lambda r:r["original_review"]["review_order"])
    report = {"source_path":str(source.absolute()), "source_sha256":digest(source)[0], "format":FORMAT,
              "dataset_id":PILOT,"corpus_snapshot_id":SNAPSHOT,"imported":len(result),
              "decision_counts":dict(Counter(r["original_review"]["decision"] for r in result)),
              "revision_counts":dict(Counter(r["revision_kind"] for r in result if r["revision_kind"])),
              "criteria_complete":sum("missing" not in r["criteria_status"].values() for r in result),
              "criteria_missing_records":sum("missing" in r["criteria_status"].values() for r in result),
              "reviewer_missing":sum(r["reviewer_status"]=="missing" for r in result)}
    consistency = {"qa_id_matches":len(seen), "review_order_matches":len(seen), "binding_matches":len(seen),
                   "snapshot_matches":len(seen),"comments_present":len(seen),"duplicates":0,"issues":issues,
                   "authorship":"user supplied review; missing reviewer preserved"}
    return result, report, consistency


def rebind_intent(comment):
    return (("引文" in comment or "quote" in comment or "论断" in comment)
            and ("正确" in comment or "不改" in comment or "保留" in comment))


def import_feedback(source, dataset, output):
    result, report, consistency = validate_reviews(source, dataset)
    existing = output/"human_review_import_report.json"
    if existing.is_file() and json.loads(existing.read_text(encoding="utf-8"))["source_sha256"] != report["source_sha256"]:
        raise ValueError("Use a separate run for a changed feedback file")
    write_jsonl(output/"human_reviews_imported.jsonl",result)
    write_json(output/"review_consistency_report.json",consistency)
    write_json(existing,report)
    return report
