"""Deterministically export verified pages with exact PDF provenance."""
from .quality import export_rejection, valid_pages
from .storage import digest, local_path, write_jsonl


def export_pages(repo, root, run_id, config):
    path = local_path(root, "exports/documents.jsonl")
    counts = {"documents": 0, "papers": 0, "quality_excluded": 0, "missing_or_invalid": 0}

    def documents():
        for paper in repo.versions():
            version_id = paper["version_id"]
            rows, reason = valid_pages(repo, root, paper, config)
            if reason:
                counts["missing_or_invalid"] += 1
                if repo.get_artifact(version_id, "pages"):
                    repo.event(run_id, "export", "excluded", version_id, reason=reason)
                continue
            rejection = export_rejection(rows, config)
            if rejection:
                counts["quality_excluded"] += 1
                repo.event(run_id, "export", "excluded", version_id, reason=rejection)
                continue
            counts["papers"] += 1
            for row in rows:
                number = row["page_number"]
                counts["documents"] += 1
                yield {
                    "doc_id": f"{paper['document_id']}:p{number}", "paper_id": paper["arxiv_id"],
                    "version_id": version_id, "title": paper["title"], "authors": paper["authors"],
                    "published": paper["published"], "section_hint": row["section_hint"],
                    "page_number": number, "text": row["cleaned_text"], "source_url": paper["source_url"],
                    "pdf_sha256": row["pdf_sha256"],
                    "relevance_labels": (paper["relevance"] or {}).get("relevance_labels", []),
                    "quality_flags": row["quality_flags"], "license": paper["license"],
                }

    write_jsonl(path, documents())
    counts["sha256"], _ = digest(path)
    return counts
