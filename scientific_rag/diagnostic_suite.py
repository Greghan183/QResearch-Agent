"""Run the frozen six-question diagnostic without changing RAG policy."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil

from ingestion.parser_runner import read_json, write_json
from ingestion.parsers.schema import fingerprint
from ingestion.repository import corpus_lock
from ingestion.storage import atomic_output, digest, write_jsonl
from llm_client import OllamaClient, OllamaError
from qa_generation.admission import admission_preflight, reference_reasons, resolve_ref
from qa_generation.evidence_context import EvidenceIndex, anchor_text
from qa_generation.review_feedback import AB_SNAPSHOT, read_jsonl
from .adaptation import QUESTION
from .answer import answer, context_documents
from .chunks import TokenCounter, load_chunks
from .dense import DenseEncoder, DenseIndex, open_qdrant
from .diagnostics import replay_hits
from .evidence_repair import adapt_slots

ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "local-runs" / "campaign-v030"
DEFAULT_OUT = CAMPAIGN / "rag-diagnostics"
LIMIT = 24
TOP_K = 5
CASE_FILE = "rag_diagnostic_cases.jsonl"
RESULT_FILE = "rag_diagnostic_results.jsonl"
REVIEW_FILE = "rag_manual_review.jsonl"
REPORT_FILE = "rag_diagnostic_report.md"
REPORT_LINKS = (
    "[逐论断历史失败分析](rag_failure_analysis.md) · [诊断题](rag_diagnostic_cases.jsonl) · "
    "[原始候选与结果](rag_diagnostic_results.jsonl) · [人工审核材料](rag_manual_review.jsonl)"
)


class Ledger:
    def __init__(self, directory):
        self.path = directory / "request_budget.json"
        frozen = digest(directory / CASE_FILE)[0]
        self.info = read_json(self.path) if self.path.is_file() else {"cases_sha256": frozen, "events": []}
        if self.info["cases_sha256"] != frozen:
            raise ValueError("Cases changed after the request budget was opened")
        self.events = self.info["events"]

    @property
    def remaining(self):
        return LIMIT - sum(r["status"] != "not_delivered" for r in self.events)

    def start(self, case, route, model):
        if self.remaining <= 0:
            raise ValueError("Diagnostic model request limit reached")
        entry = {"case_id": case, "route": route, "model": model, "status": "at_most_one"}
        self.events.append(entry)
        write_json(self.path, self.info)
        return entry

    def unreachable(self, entry):
        entry["status"] = "not_delivered"
        write_json(self.path, self.info)


class CountedOllama:
    def __init__(self, client, ledger, case_id, route):
        self.client, self.ledger, self.case_id, self.route = client, ledger, case_id, route
        self.model_name, self.http = client.model_name, client.http

    def structured(self, *args, **kwargs):
        entry = self.ledger.start(self.case_id, self.route, "Qwen")
        try:
            return self.client.structured(*args, **kwargs)
        except OllamaError as exc:
            if exc.http_status is None and type(exc.__cause__).__name__ == "ConnectError":
                self.ledger.unreachable(entry)
            raise


def oracle_hits(index, case):
    hits = []
    for rank, ref in enumerate(case["gold_evidence"], 1):
        exact = resolve_ref(index, ref)
        if exact["text"] != ref.get("text") or reference_reasons(index, ref):
            raise ValueError(f"Oracle evidence failed source checks for {case['case_id']}")
        r = index.evidence[exact["evidence_id"]]
        if r["evidence_scope"] != "pdf_text":
            raise ValueError("Oracle evidence must come from article body text")
        hits.append({
            "chunk_id": "oracle-" + fingerprint([index.snapshot, ref["evidence_id"]]),
            "rank": rank, "refs": [ref], "unit_sizes": [1],
            "version_id": exact["version_id"], "page_numbers": [exact["page_number"]],
            "math_status": "unverified_math_risk" if r.get("formula_risk") else "ordinary_text",
        })
    return hits


def coverage(gold, retrieved_refs):
    result = []
    for g in gold:
        start, end = g["char_start"], g["char_end"]
        page = g.get("parent_evidence_id", g["evidence_id"])
        intervals = sorted((r["char_start"], r["char_end"]) for r in retrieved_refs
                           if r.get("parent_evidence_id", r["evidence_id"]) == page
                           and r["artifact_sha256"] == g["artifact_sha256"])
        edge = start
        for left, right in intervals:
            if right <= edge:
                continue
            if edge >= end:
                break
            if left > edge and not g["text"][edge - start:min(left, end) - start].isspace():
                break
            edge = right
        if start < edge < end and g["text"][edge - start:].isspace():
            edge = end
        result.append({"span_id": g["evidence_id"], "version_id": g["version_id"],
                       "page": g["page_number"], "covered": edge >= end})
    return {"expected": len(gold), "covered": sum(r["covered"] for r in result), "spans": result}


def record_hits(index, case, hits, count):
    docs = context_documents(case["question"], hits, count)
    slots, _ = adapt_slots(index, [g for doc in docs for g in doc.metadata["groups"]])
    return {
        "hits": hits,
        "top_k_coverage": coverage(case["gold_evidence"], [r for row in hits for r in row["refs"]]),
        "retained_context_coverage": coverage(case["gold_evidence"], [r for group in slots for r in group]),
        "retained_chunk_ids": [doc.metadata["chunk_id"] for doc in docs],
    }


def verifier_evidence(index, case, hits, count, receipts):
    if not receipts:
        return []
    docs = context_documents(case["question"], hits, count)
    slots, repaired = adapt_slots(index, [g for doc in docs for g in doc.metadata["groups"]])
    numbers = sorted({n for receipt in receipts for claim in receipt["claims"] for n in claim["slots"]})
    return [
        {"slot": n, "text": repaired[n]["display"] if n in repaired else anchor_text(slots[n - 1]),
         "refs": slots[n - 1]}
        for n in numbers
    ]


def load_results(outdir, ordered, index, archived, count, catalog):
    results_path = outdir / RESULT_FILE
    saved = read_jsonl(results_path) if results_path.is_file() else []
    by_key = {(r["case_id"], r["route"]): r for r in saved}
    results = []
    for case in ordered:
        for route in case["routes"]:
            row = by_key.get((case["case_id"], route))
            if row is not None:
                if "retrieval" in row:
                    hits = row["retrieval"]["hits"]
                    if route == "dense":
                        hits = replay_hits({"hits": hits}, catalog)
                    if route == "oracle" and hits != oracle_hits(index, case):
                        raise ValueError("Oracle evidence changed after validation")
                    row["retrieval"] = record_hits(index, case, hits, count)
                results.append(row)
                continue
            row = {"case_id": case["case_id"], "route": route, "status": "pending",
                   "question": case["question"]}
            if route == "oracle":
                row["retrieval"] = record_hits(index, case, oracle_hits(index, case), count)
            if route == "historical":
                latest = archived["attempts"][-1]["prediction"]
                candidate, verification = parse_calls(latest)
                row.update(status="historical", final_status=latest["status"], reason=latest.get("reason"),
                           final_answer=latest["answer"], citations=latest["citations"], candidate=candidate,
                           model_verification=verification, verification=latest.get("verification"),
                           model_requests_this_round=0)
            results.append(row)
    return results


def refresh_review(outdir, results, cases):
    path = outdir / REVIEW_FILE
    previous = {(row["case_id"], row["route"]): row
                for row in read_jsonl(path)} if path.is_file() else {}
    fields = ("scientific_correctness", "evidence_coverage", "generation_error", "false_rejection",
              "false_acceptance", "correct_refusal", "conditions_preserved", "notes")
    rows = []
    for result in results:
        key = result["case_id"], result["route"]
        case = cases[key[0]]
        prior = previous.get(key, {})
        rows.append({
            **prior,
            "case_id": key[0], "route": key[1], "question": case["question"],
            "source_derived_reference": case["reference_answer"],
            "necessary_conditions": case["necessary_conditions"], "gold_evidence": case["gold_evidence"],
            "raw_candidate_for_review": result.get("candidate"), "final_answer": result.get("final_answer"),
            "final_status": result.get("final_status"), "citations": result.get("citations", []),
            "top_k_gold_span_coverage": result.get("retrieval", {}).get("top_k_coverage"),
            "model_verification": result.get("model_verification"),
            "verifier_bound_evidence": result.get("verifier_bound_evidence"),
            "oracle_reference_preflight": result.get("oracle_reference_preflight"),
            "full_catalog_gold_span_coverage": result.get("catalog_gold_span_coverage"),
            "review": prior.get("review", dict.fromkeys(fields)),
        })
    write_jsonl(path, rows)


def refresh_report(outdir, results, ledger):
    lines = [
        "# RAG 小规模诊断报告", "",
        "四道有原文证据的题使用 Oracle 和 Dense 两条路线。域外题仅用 Dense，表面码原题复用历史回执。",
        "两条路线共用 Qwen 生成、原证据检查和补验策略。Oracle 使用人工从冻结原文摘选的证据，参考答案未送入生成或核验。",
        "覆盖按同一 PDF 与页证据的原始字符区间计算，允许相邻跨度之间只有原文空白。局部跨度修复和上下文裁剪计入实际核验上下文。",
        "", f"本轮模型调用上限 {LIMIT}，剩余保守预算 {ledger.remaining}。新 BGE 查询也按一次计费。"
        "已明确在连接阶段失败的请求单独记账。", "",
        "| 案例 | 路线 | 原文跨度覆盖（检索／核验上下文） | 全部正式 Chunk 是否含标准跨度 | 结果 |",
        "|---|---|---|---|---|",
    ]
    for row in results:
        source = row.get("retrieval")
        if source and source["top_k_coverage"]["expected"]:
            first, last = source["top_k_coverage"], source["retained_context_coverage"]
            amount = f'{first["covered"]}/{first["expected"]} ／ {last["covered"]}/{last["expected"]}'
        else:
            amount = "无可计量标准跨度" if source else "待运行或历史对照"
        status = row.get("final_status", row["status"])
        if row.get("last_blocker"):
            status = f"pending（{row['last_blocker']}）"
        whole = row.get("catalog_gold_span_coverage")
        full = f'{whole["covered"]}/{whole["expected"]}' if whole and whole["expected"] else "—"
        lines.append(f'| {row["case_id"]} | {row["route"]} | {amount} | {full} | {status} |')
    oracle = [row for row in results if row["route"] == "oracle"]
    dense = [row for row in results if row["route"] == "dense" and row.get("retrieval", {}).get("top_k_coverage", {}).get("expected")]
    lines += ["", f"Oracle 预备核验上下文的标准跨度覆盖为 "
              f'{sum(r["retrieval"]["retained_context_coverage"]["covered"] for r in oracle)}/{len(oracle)}。'
              f'Dense 已检索的正例覆盖为 {sum(r["retrieval"]["retained_context_coverage"]["covered"] for r in dense)}/{len(dense)}。'
              "该比例衡量登记的精确跨度，允许其余片段存在语义等效证据。"]
    risk_rows = [row for row in oracle if row.get("oracle_reference_preflight")]
    for row in risk_rows:
        risks = "、".join(row["oracle_reference_preflight"])
        lines.append(f'\n{row["case_id"]} 使用原文整理的参考答案做静态生产预检，触发 {risks}。'
                     "这是确定性预检观察，真实模型生成和核验结果需另判。")
    bge = sum(e["model"] == "BGE-M3" for e in ledger.events)
    qwen = [e for e in ledger.events if e["model"] == "Qwen"]
    lines.append(f'\n执行账本记录 BGE 查询 {bge} 次，Qwen 发起 {len(qwen)} 次，'
                 f'未送达 {sum(e["status"] == "not_delivered" for e in qwen)} 次。'
                 f'已完成新 Qwen 路线 {sum(r["status"] == "executed" for r in results)} 条。')
    lines += [
        "", "## 人工判定", "",
        "对照标准答案与必要条件、原始生成候选、实际引用和最终拒答；分别记录科学正确性、检索覆盖、生成越界、"
        "核验误拒绝、核验错误放行和正确拒答。模型自评与程序门禁只作为判定线索。未填人工审核项均为 pending。",
        "", REPORT_LINKS, "",
    ]
    path = outdir / REPORT_FILE
    notes = ""
    if path.is_file():
        previous = path.read_text(encoding="utf-8")
        _, footer, notes = previous.partition(f"\n{REPORT_LINKS}\n")
        if previous.strip() and not footer:
            return  # Preserve externally edited reports without the generated footer.
    with atomic_output(path) as output:
        output.write("\n".join(lines) + notes)


def save(outdir, results, cases, ledger):
    write_jsonl(outdir / RESULT_FILE, results)
    refresh_review(outdir, results, cases)
    refresh_report(outdir, results, ledger)


@contextmanager
def dense_reader(outdir, model, index, report, catalog):
    # The embedded Qdrant client may open its database read-write, even for search.
    # Use a byte copy of the existing index and a fresh query cache.
    copy = outdir / "query-sandbox"
    source = CAMPAIGN / "qdrant"
    target = copy / "qdrant"
    if not target.is_dir():
        shutil.copytree(source, target, ignore=shutil.ignore_patterns(".lock"))
    encoder = DenseEncoder(model, "cuda", 8)
    with open_qdrant(copy) as client:
        dense = DenseIndex(CAMPAIGN, client, encoder, report, catalog)
        dense.root = copy
        yield dense


def retrieve_pending(outdir, args, index, report, catalog, results, cases, ledger, count):
    pending = [row for row in results if row["route"] == "dense" and "retrieval" not in row]
    if not pending:
        return
    if args.bge_root is None:
        raise ValueError("--bge-root is required for Dense retrieval")
    with dense_reader(outdir, args.bge_root, index, report, catalog) as dense:
        for row in pending:
            if ledger.remaining <= 0:
                break
            case = cases[row["case_id"]]
            ledger.start(case["case_id"], "dense", "BGE-M3")
            row["retrieval"] = record_hits(index, case, dense.retrieve(case["question"], top_k=TOP_K), count)
            save(outdir, results, cases, ledger)


def parse_calls(prediction):
    candidate = None
    verification = []
    for call in prediction["calls"]:
        if call["status"] != "parsed":
            continue
        parsed = json.loads(call["raw_output"])
        if call["role"] == "generate":
            candidate = parsed
        elif call["role"].startswith("verify"):
            verification.append(parsed)
    return candidate, verification


def run_live(outdir, args, index, catalog, results, cases, ledger, count):
    with OllamaClient(timeout=180) as client:
        for row in results:
            if row["status"] != "pending" or "retrieval" not in row:
                continue
            if ledger.remaining < 3:
                break
            case = cases[row["case_id"]]
            route = row["route"]
            hits = row["retrieval"]["hits"]
            if route == "dense":
                hits = replay_hits({"hits": hits}, catalog)
            if route == "oracle" and hits != oracle_hits(index, case):
                raise ValueError("Oracle evidence changed after validation")
            calls = CountedOllama(client, ledger, case["case_id"], route)
            # Reserve one generation, one verification and the same optional coverage retry for every arm.
            prediction = answer(index, case["question"], hits, count, calls, debug=args.debug)
            candidate, verification = parse_calls(prediction)
            if (prediction.get("error", {}).get("original_type") == "ConnectError"
                    and all(c.get("http_status") is None for c in prediction["calls"])):
                row.update(last_blocker=prediction["error"]["original_message"], blocked_attempt=prediction)
                save(outdir, results, cases, ledger)
                return False
            row.pop("last_blocker", None)
            row.update(status="executed", final_status=prediction["status"], reason=prediction.get("reason"),
                       final_answer=prediction["answer"], citations=prediction["citations"],
                       candidate=candidate, model_verification=verification, prediction=prediction,
                       verifier_bound_evidence=verifier_evidence(index, case, hits, count, verification),
                       supplemental_verification_allowed=True,
                       scientific_correctness="pending_manual")
            save(outdir, results, cases, ledger)
    return True


def run(args):
    outdir = args.out_dir.resolve()
    if not outdir.is_relative_to(CAMPAIGN.resolve()) or outdir == CAMPAIGN.resolve():
        raise ValueError("Choose a dedicated diagnosis directory below the campaign")
    with corpus_lock(outdir):
        cases = read_jsonl(outdir / CASE_FILE)
        by_id = {row["case_id"]: row for row in cases}
        if len(cases) != 6 or len(by_id) != 6:
            raise ValueError("Expected six locked diagnosis cases")
        index = EvidenceIndex(AB_SNAPSHOT)
        if any(case["snapshot_id"] != index.snapshot for case in cases):
            raise ValueError("Case snapshot does not match the verified corpus")
        report, catalog = load_chunks(CAMPAIGN, index)
        historical = read_jsonl(CAMPAIGN / "rag-adaptation" / "rag_adaptation_smoke.jsonl")
        archived = next(row for row in reversed(historical) if row["case"] == QUESTION and row["live_model_requests_upper_bound"])
        count = TokenCounter(args.qwen_tokenizer)
        ledger = Ledger(outdir)
        results = load_results(outdir, cases, index, archived, count, catalog)
        catalog_refs = [ref for chunk in catalog.values() for ref in chunk["refs"]]
        for row in results:
            case = by_id[row["case_id"]]
            if row["route"] == "dense":
                row["catalog_gold_span_coverage"] = coverage(case["gold_evidence"], catalog_refs)
            if row["route"] == "oracle":
                row["oracle_reference_preflight"] = sorted(admission_preflight(
                    index, {"question": case["question"], "answer": case["reference_answer"]}, case["gold_evidence"]
                ))
        save(outdir, results, by_id, ledger)
        if args.phase in {"retrieve", "live"}:
            retrieve_pending(outdir, args, index, report, catalog, results, by_id, ledger, count)
        available = True
        if args.phase == "live":
            available = run_live(outdir, args, index, catalog, results, by_id, ledger, count)
        print(json.dumps({"phase": args.phase, "rows": len(results), "remaining": ledger.remaining,
                          "ollama_reachable": available if args.phase == "live" else None,
                          "executed_rows": sum(row["status"] == "executed" for row in results)},
                         ensure_ascii=False))
        return 0 if available else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=("prepare", "retrieve", "live"))
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--qwen-tokenizer", required=True, type=Path)
    parser.add_argument("--bge-root", type=Path)
    parser.add_argument("--debug", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
