"""Measured corpus statistics and deterministic version-level export checks."""
from collections import Counter
import json

from .downloader import usable_pdf
from .parser import parser_cache, read_pages
from .storage import atomic_output, local_path, write_jsonl

QUALITY_FLAGS = (
    "empty_text", "suspected_garbled_text", "formula_dense", "duplicate_page_text",
    "possible_scan_or_figure_page", "uncertain_column_order", "possible_formula_or_glyph_loss",
    "extraction_error",
)


def valid_pages(repo, root, paper, config, pdf=None):
    version_id = paper["version_id"]
    pdf = repo.get_artifact(version_id, "pdf") if pdf is None else pdf
    if not usable_pdf(root, pdf):
        return None, "missing_or_invalid_pdf"
    pages = repo.get_artifact(version_id, "pages")
    path = parser_cache(root, pages, pdf, config)
    if path is None:
        return None, "missing_stale_or_invalid_pages"
    try:
        rows = list(read_pages(path))
    except (OSError, ValueError):
        return None, "unreadable_page_records"
    if len(rows) != pages.page_count or not rows:
        return None, "invalid_page_count"
    for number, row in enumerate(rows, 1):
        if (row["version_id"] != version_id or row["pdf_sha256"] != pdf.sha256
                or row["page_number"] != number):
            return None, "invalid_page_provenance"
    return rows, None


def export_rejection(rows, config):
    flags = Counter(flag for row in rows for flag in row["quality_flags"])
    if not config.allow_partial and flags["extraction_error"]:
        return "partial_extraction"
    if (len(rows) - flags["empty_text"]) / len(rows) < config.min_nonempty_ratio:
        return "low_nonempty_page_ratio"
    if flags["suspected_garbled_text"] / len(rows) > config.max_garbled_pages_ratio:
        return "high_garbled_page_ratio"
    return None


def last_stage_stats(repo, stage, current):
    if stage in current:
        return current[stage]
    for row in repo.db.execute(
        """SELECT stats_json FROM ingestion_runs WHERE stats_json IS NOT NULL
        AND command IN (?, 'run') ORDER BY run_id DESC""", (stage,),
    ):
        stats = json.loads(row[0])
        if stage in stats:
            return stats[stage]
    return None


def summarize(repo, root, config, run_id, stage_counts):
    latest = list(repo.versions())
    counts = repo.counts()
    labels, flags = Counter(), Counter({flag: 0 for flag in QUALITY_FLAGS})
    download = Counter({key: 0 for key in ("success", "failed", "not_processed")})
    parse = Counter({key: 0 for key in ("success", "partial", "failed", "not_processed", "stale_or_invalid")})
    pages_total = chars_total = replacements = pdf_bytes = 0
    issues, classification = [], []
    for paper in latest:
        rel = paper["relevance"]
        version_id = paper["version_id"]
        if rel:
            labels.update(rel["relevance_labels"])
        pdf = repo.get_artifact(version_id, "pdf")
        pages = repo.get_artifact(version_id, "pages")
        has_pdf = bool(usable_pdf(root, pdf))
        pdf_status = "success" if has_pdf else ("failed" if pdf else "not_processed")
        parse_status = pages.status if pages else "not_processed"
        download[pdf_status] += 1
        if has_pdf:
            pdf_bytes += pdf.size
        if pdf and pdf.status == "success" and not has_pdf:
            issues.append({"stage": "download", "version_id": version_id, "reason": "invalid_pdf_cache"})
        if has_pdf and pages and pages.status != "failed":
            rows, reason = valid_pages(repo, root, paper, config, pdf)
            if reason:
                parse_status = "stale_or_invalid"
                issues.append({"stage": "parse", "version_id": version_id, "reason": reason})
            else:
                pages_total += len(rows)
                chars_total += sum(len(row["cleaned_text"]) for row in rows)
                replacements += sum(row["replacement_characters"] for row in rows)
                flags.update(flag for row in rows for flag in row["quality_flags"])
                rejection = export_rejection(rows, config)
                if rejection:
                    issues.append({"stage": "quality", "version_id": version_id, "reason": rejection})
        elif pages and pages.status != "failed":
            parse_status = "stale_or_invalid"
        parse[parse_status] += 1
        classification.append({
            "arxiv_id": paper["arxiv_id"], "version_id": version_id, "title": paper["title"],
            "topics": paper["topics"], "source_url": paper["source_url"],
            "relevance": rel, "download_status": pdf_status, "parse_status": parse_status,
        })
    last_ingest = repo.db.execute(
        """SELECT detail_json FROM run_events WHERE stage='ingest' AND outcome='summary'
        ORDER BY event_id DESC LIMIT 1"""
    ).fetchone()
    dataset = json.loads(last_ingest[0]) if last_ingest else None
    return {
        "run_id": run_id, "stage_counts": stage_counts, "latest_ingest": dataset,
        "candidate_count": dataset["candidates"] if dataset else 0,
        "table_counts": counts, "relevance_labels": dict(sorted(labels.items())),
        "latest_versions_without_doi": sum(not paper["doi"] for paper in latest),
        "latest_versions_unknown_license": sum(paper["license"] == "unknown" for paper in latest),
        "download": dict(download), "pdf_total_bytes": pdf_bytes, "parse": dict(parse),
        "latest_download": last_stage_stats(repo, "download", stage_counts),
        "latest_parse": last_stage_stats(repo, "parse", stage_counts),
        "pages": {"total": pages_total, "mean_characters": round(chars_total / pages_total, 2) if pages_total else None,
                  "replacement_characters": replacements, "flags": dict(sorted(flags.items()))},
        "classification": classification, "integrity_or_quality_issues": issues,
    }


def write_reports(repo, root, report):
    folder = local_path(root, "reports")
    run_folder = local_path(root, f"reports/runs/{report['run_id']:06d}")
    errors = list(repo.events(outcomes=("failed", "partial", "rejected", "invalid_cache", "excluded", "fatal")))
    errors.extend(report["integrity_or_quality_issues"])
    for path in (run_folder, folder):
        with atomic_output(path / "quality_report.json") as stream:
            stream.write(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        write_jsonl(path / "failed_items.jsonl", errors)
        write_jsonl(path / "request_log.jsonl", repo.events(report["run_id"], (
            "request", "response", "network_error",
        )))
        with atomic_output(path / "quality_report.md") as stream:
            stream.write(f"# 语料质量报告（运行 {report['run_id']}）\n\n")
            stream.write("以下统计来自本次流水线和当前数据库。库内分布按每篇论文的最新版本计算。\n\n")
            rows = [
                ("最近导入候选行数", report["candidate_count"]),
                ("文献数", report["table_counts"]["papers"]),
                ("历史版本数", report["table_counts"]["paper_versions"]),
                ("DOI 缺失", report["latest_versions_without_doi"]),
                ("许可未知", report["latest_versions_unknown_license"]),
                ("库内下载状态", report["download"]),
                ("最近下载批次", report["latest_download"]),
                ("PDF 字节数", report["pdf_total_bytes"]),
                ("库内解析状态", report["parse"]),
                ("最近解析批次", report["latest_parse"]),
                ("页数及质量标记", report["pages"]),
                ("本次操作", report["stage_counts"]),
                ("相关性标签", report["relevance_labels"]),
            ]
            stream.write("| 指标 | 实测值 |\n|---|---|\n")
            for metric, value in rows:
                stream.write(f"| {metric} | {value} |\n")
            stream.write("\n| arXiv 版本 | 主题 | 得分 | 分类 |\n|---|---|---:|---|\n")
            for paper in report["classification"]:
                rel = paper["relevance"] or {}
                tags = ", ".join(rel.get("relevance_labels", ()))
                stream.write(f"| {paper['version_id']} | {', '.join(paper['topics'])} | "
                             f"{rel.get('relevance_score', '')} | {tags} |\n")
