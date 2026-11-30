"""Bounded offline import of explicitly authorized structured passages."""
from contextlib import closing
from pathlib import Path
import json
import re
import sqlite3
from urllib.parse import urlsplit

from .models import json_text
from .parsers.schema import fingerprint

MAX_BYTES = 50_000_000
MAX_PASSAGES = 50
PROVIDERS = {"semantic_scholar_snippet", "s2orc_v2", "pes2o", "openalex_tei"}
REUSABLE = {"cc0-1.0", "cc-by-4.0", "cc-by-sa-4.0", "cc-by-3.0"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS external_passages(
    passage_id TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL
);
"""


def https(value):
    if not isinstance(value, str):
        raise ValueError("A source URL is required")
    url = urlsplit(value)
    if url.scheme != "https" or not url.hostname or url.username or url.password:
        raise ValueError("Source references must be HTTPS URLs without credentials")
    return value


def required(row, name):
    value = row.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


def validate_passage(row):
    """Validate provenance and offsets without assigning physical PDF coordinates."""
    if not isinstance(row, dict):
        raise ValueError("Expected a passage object")
    provider = required(row, "provider")
    if provider not in PROVIDERS:
        raise ValueError("Unsupported external provider")
    if row.get("evidence_scope") not in {"abstract", "fulltext_passage"}:
        raise ValueError("External passages must declare abstract or fulltext_passage")
    if row.get("source_kind") != ("abstract" if row["evidence_scope"] == "abstract" else "body_excerpt"):
        raise ValueError("Snippet origin must match the declared scope")
    if row.get("page_number") is not None or row.get("bbox") is not None:
        raise ValueError("Unverified external position must not carry a physical page or bbox")
    https(required(row, "source_url"))
    https(required(row, "license_url"))
    for key in ("upstream_id", "release_id", "title", "dataset_license", "source_license", "approval_reference"):
        required(row, key)
    if row["source_license"] not in REUSABLE or row["dataset_license"].lower() in {"unknown", "restricted"}:
        raise ValueError("External passage needs a recorded reusable article and dataset license")
    text = required(row, "text")
    if len(text) > 40_000:
        raise ValueError("Passage is too large")
    start, end = row.get("char_start"), row.get("char_end")
    coordinates = row.get("offset_coordinate_system")
    if start is not None or end is not None:
        if (type(start) is not int or type(end) is not int or start < 0 or end <= start
            or not isinstance(coordinates, str) or not coordinates.strip()):
            raise ValueError("Invalid documented character range")
    elif coordinates is not None:
        raise ValueError("Offsets must be paired")
    if row.get("version_id") is not None:
        raise ValueError("This adapter does not certify arXiv-version equivalence")
    fields = (
        "provider", "upstream_id", "release_id", "title", "text", "doi", "authors", "publication_year",
        "source_url", "source_license", "dataset_license", "license_url", "approval_reference", "fetched_at",
        "section_path", "char_start", "char_end", "offset_coordinate_system", "evidence_scope", "source_kind",
    )
    approved = {name: row.get(name) for name in fields}
    if approved["authors"] is not None and (not isinstance(approved["authors"], list)
        or not all(isinstance(author, str) for author in approved["authors"])):
        raise ValueError("authors must be an array of strings")
    if approved["section_path"] is not None and (not isinstance(approved["section_path"], list)
        or not all(isinstance(part, str) for part in approved["section_path"])):
        raise ValueError("section_path must be an array of strings")
    if approved["doi"] is not None and (not isinstance(approved["doi"], str) or not re.search(r"10\.\d{4,9}/", approved["doi"])):
        raise ValueError("Invalid DOI")
    identity = [provider, approved["release_id"], approved["upstream_id"], approved["evidence_scope"],
                approved["section_path"], start, end, coordinates, text]
    stable = {key: value for key, value in approved.items() if key != "fetched_at"}
    return "ext-" + fingerprint(identity), stable


def import_passages(repo, path, *, authorized=False, dry_run=False):
    if not authorized:
        raise ValueError("Passage imports require explicit documented authorization")
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("External batch exceeds the 50 MB limit")
    selected, transferred = {}, 0
    with path.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            transferred += len(line)
            if transferred > MAX_BYTES or number > 2 * MAX_PASSAGES:
                raise ValueError("External batch exceeds the bounded input size")
            if not line.strip():
                continue
            original = json.loads(line)
            key, row = validate_passage(original)
            value = json_text({**row, "fetched_at": original.get("fetched_at")})
            if key in selected and selected[key] != value:
                raise ValueError("Conflicting provenance inside a passage batch")
            selected[key] = value
            if len(selected) > MAX_PASSAGES:
                raise ValueError("External batch exceeds the 50-passage limit")
    if not dry_run:
        repo.db.execute(SCHEMA)
        with repo.db:
            existing = {row[0] for row in repo.db.execute("SELECT passage_id FROM external_passages")}
            if len(existing | selected.keys()) > MAX_PASSAGES:
                raise ValueError("Campaign exceeds the 50-passage limit")
            for key, value in selected.items():
                previous = repo.db.execute(
                    "SELECT payload_json FROM external_passages WHERE passage_id=?", (key,)
                ).fetchone()
                if previous:
                    before, after = json.loads(previous[0]), json.loads(value)
                    before.pop("fetched_at")
                    after.pop("fetched_at")
                    if before != after:
                        raise ValueError("Conflicting prior provenance for an external passage")
                else:
                    repo.db.execute("INSERT INTO external_passages VALUES (?,?)", (key, value))
    return {"passages": len(selected), "bytes_read": transferred, "source": "local_file", "dry_run": dry_run}


def external_rows(database):
    with closing(sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='external_passages'").fetchone():
            return []
        output = []
        for key, payload in db.execute("SELECT * FROM external_passages ORDER BY passage_id"):
            row = json.loads(payload)
            verified, fields = validate_passage(row)
            if verified != key:
                raise ValueError("External passage identity mismatch")
            output.append({"passage_id": key, **fields})
        return output
