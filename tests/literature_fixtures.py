"""Small, synthetic fixtures for offline ingestion tests."""
from pathlib import Path

import pymupdf

from ingestion.models import json_text
from ingestion.repository import Repository


def record(version_id="2410.12551v1", **overrides):
    return {
        "version_id": version_id, "title": "Quantum subspace verification for error correction codes",
        "abstract": "Quantum error correction can use a stabilizer code.",
        "authors": ["Test author"], "categories": ["quant-ph"], "topics": ["QSV"],
        "pdf_url": f"https://arxiv.org/pdf/{version_id}", **overrides,
    }


def write_input(root, rows, filename="candidates(1).jsonl"):
    path = Path(root) / filename
    path.write_text("".join(json_text(row) + "\n" for row in rows), encoding="utf-8")
    return path


def populate(root, rows=None):
    path = write_input(root, rows or [record()])
    repo = Repository(root / "literature.db")
    run_id = repo.start_run("fixtures", {})
    repo.ingest(path, run_id)
    return repo, run_id


def pdf_bytes():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((45, 50), "Introduction")
        page.insert_text((45, 80), "A test paragraph with enough text for normal extraction.")
        pdf.new_page()
        page = pdf.new_page()
        page.insert_text((45, 65), "Conclusions")
        page.insert_text((45, 95), "References to [1] and Figure 1.")
        return pdf.tobytes()
