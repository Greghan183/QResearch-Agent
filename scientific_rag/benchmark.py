"""Coverage and bounded paired evaluation of the frozen independent questions."""

import json
import re
from statistics import mean
from time import perf_counter

from evaluation.evaluate import load_questions
from ingestion.parser_runner import read_json, write_json
from ingestion.repository import corpus_lock
from ingestion.storage import digest, write_jsonl
from .answer import answer

ARXIV = re.compile(r"(?<!\d)(\d{4}\.\d{4,5})(v\d+)?(?!\d)", re.I)
DOI = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.I)


def normal(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def source_coverage(index, questions):
    searchable = {}
    for version, paper in index.papers.items():
        work = index.works[index.versions[version]["work_id"]]
        searchable[version] = (normal(work["title"]), set(DOI.findall(paper["source_url"].casefold())))
    coverage = []
    for row in questions:
        source = row["source"].casefold()
        text = normal(source)
        ids = set(ARXIV.findall(source))
        dois = {value.rstrip(".") for value in DOI.findall(source)}
        matches = []
        for version, (title, canonical_dois) in searchable.items():
            base = version.split("v", 1)[0]
            if ((len(title) >= 20 and f" {title} " in f" {text} ")
                    or (base, "") in ids or (base, "v" + version.rsplit("v", 1)[1]) in ids
                    or canonical_dois & dois):
                matches.append(version)
        coverage.append({"question_id": row["id"], "answerable": row["answerable"],
                         "exact_source_versions": sorted(matches),
                         "supported_passage_coverage": "pending_manual"})
    return coverage


def gold_labels(path, questions, index):
    if path is None:
        return {}
    labels = read_json(path)
    keys = {row["id"] for row in questions}
    if set(labels) - keys:
        raise ValueError("Unknown question in relevance labels")
    for key, ids in labels.items():
        if (not isinstance(ids, list) or not ids or len(ids) != len(set(ids))
                or any(i not in index.evidence or index.evidence[i]["evidence_scope"] != "pdf_text" for i in ids)):
            raise ValueError(f"Invalid evidence gold list for {key}")
    return labels


def retrieval_scores(results, labels):
    measured = []
    for row in results:
        gold = set(labels.get(row["question_id"], []))
        if not gold:
            continue
        ranks = [item["rank"] for item in row["hits"] if gold.intersection(item["evidence_ids"])]
        found = {i for hit in row["hits"] for i in hit["evidence_ids"]} & gold
        measured.append((len(found) / len(gold), 1 / min(ranks) if ranks else 0))
    return {"Recall@K": mean(x[0] for x in measured) if measured else None,
            "MRR": mean(x[1] for x in measured) if measured else None,
            "labelled_questions": len(measured),
            "status": "measured_against_page_evidence_labels" if measured else "pending_manual"}


def prepare(index, baseline_path, root, limit):
    if not 1 <= limit <= 20:
        raise ValueError("Formal experiment limit is 1–20 paired questions")
    questions = load_questions(baseline_path)[:limit]
    coverage = source_coverage(index, questions)
    result = {"snapshot_id": index.snapshot, "baseline_sha256": digest(baseline_path)[0],
              "question_count": len(questions), "matching_source_count": sum(bool(r["exact_source_versions"]) for r in coverage),
              "items": coverage, "method": "exact archival version ID, title, or DOI match; relevance still requires review"}
    write_json(root / "baseline_coverage.json", result)
    return questions, result


def evaluate_pairs(root, index, dense, count, client, questions, coverage, labels, top_k):
    manifest = {
        "snapshot_id": index.snapshot, "baseline_sha256": coverage["baseline_sha256"],
        "chunks_sha256": read_json(root / "chunking_report.json")["chunks_sha256"],
        "embedding": dense.encoder.identity, "generator": client.identity(),
        "tokenizer": count.identity, "top_k": top_k, "questions": [q["id"] for q in questions],
        "limits": {"generation_calls": 2 * len(questions), "verification_calls": len(questions)},
    }
    folder = root / "evaluation"
    predictions, retrieval = [], []
    with corpus_lock(folder):
        path = folder / "experiment.json"
        if path.exists() and read_json(path) != manifest:
            raise ValueError("Existing experiment has a different baseline, model or configuration")
        write_json(path, manifest)
        for row in questions:
            question, qid = row["question"], row["id"]
            # File names are sequence numbers, never content from the private question file.
            order = len(retrieval) + 1
            hit_file = folder / f"{order:02d}-retrieval.json"
            if hit_file.exists():
                retrieved = read_json(hit_file)
            else:
                start = perf_counter()
                hits = dense.retrieve(question, top_k=top_k)
                retrieved = {"question_id": qid, "seconds": perf_counter() - start, "hits": hits}
                write_json(hit_file, retrieved)
            retrieval.append(retrieved)
            for arm in ("A", "B"):
                outfile = folder / f"{order:02d}-{arm}.json"
                if outfile.exists():
                    saved = read_json(outfile)
                else:
                    saved = {"question_id": qid, "question": question, "arm": arm, "state": "attempt_started"}
                    write_json(outfile, saved)
                    prediction = answer(index, question, retrieved["hits"], count, client, baseline=arm == "A", allow_supplement=False)
                    saved.update(state="finished", prediction=prediction)
                    write_json(outfile, saved)
                predictions.append(saved)
            write_jsonl(root / "retrieval_results.jsonl", retrieval)
            write_jsonl(root / "rag_predictions.jsonl", predictions)
    metrics = {}
    for arm in ("A", "B"):
        rows = [r["prediction"] for r in predictions if r["arm"] == arm and r["state"] == "finished"]
        calls = [call for row in rows for call in row["calls"] if call.get("requested", True)]
        metrics[arm] = {
            "completed": len(rows), "calls_attempted_known": len(calls),
            "input_tokens_reported": sum(c.get("input_tokens") or 0 for c in calls),
            "output_tokens_reported": sum(c.get("output_tokens") or 0 for c in calls),
            "generation_seconds_reported": sum(c.get("elapsed_seconds") or 0 for c in calls if c["role"] == "generate"),
            "verification_seconds_reported": sum(c.get("elapsed_seconds") or 0 for c in calls if c["role"] == "verify"),
            "refusals": sum(r["status"] == "refused" for r in rows),
            "errors": sum(r["status"] == "error" for r in rows),
            "interrupted_attempts": sum(r["arm"] == arm and r["state"] != "finished" for r in predictions),
        }
    report = {**manifest, "coverage": coverage, "retrieval": retrieval_scores(retrieval, labels),
              "retrieval_seconds": sum(row["seconds"] for row in retrieval),
              "arm_metrics": metrics, "answer_correctness": "pending_manual",
              "citation_precision_recall_f1": "pending_manual",
              "unsupported_claim_ratio": "pending_manual", "refusal_quality": "pending_manual"}
    write_json(root / "rag_evaluation_report.json", report)
    return report
