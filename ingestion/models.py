"""Versioned arXiv metadata and stable identifiers."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import re
from urllib.parse import urlsplit

PAPER_ID = r"(?:[0-9]{4}\.[0-9]{4,5}|[a-z][a-z0-9.-]*/[0-9]{7})"
VERSION_ID = re.compile(rf"({PAPER_ID})v([1-9][0-9]{{0,8}})")
DOI_PREFIX = re.compile(r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)", re.I)
DOI = re.compile(r"10\.[0-9]{4,9}/[^\s]+", re.I)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def split_version(version_id):
    match = VERSION_ID.fullmatch(version_id)
    if match is None:
        raise ValueError("Expected a versioned arXiv ID")
    return match[1], int(match[2])


def file_id(version_id):
    split_version(version_id)
    return version_id.replace("/", "__")


def text_field(row, key):
    value = row.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string or null")
    value.encode("utf-8")
    return value.strip() or None


def list_field(row, key):
    value = row.get(key)
    if value is None:
        return ()
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{key} must be an array of strings")
    items = tuple(dict.fromkeys(item.strip() for item in value if item.strip()))
    for item in items:
        item.encode("utf-8")
    return items


def curated_field(row, key):
    value = text_field(row, key)
    reference = text_field(row, f"{key}_verified_source")
    if not value or value == "unknown" or not reference:
        return "unknown", None
    source = urlsplit(reference)
    if source.scheme != "https" or not source.hostname or source.username is not None:
        raise ValueError(f"{key}_verified_source must be an HTTPS reference")
    return value, reference


@dataclass(frozen=True)
class PaperMetadata:
    arxiv_id: str
    version_id: str
    document_id: str
    title: str
    abstract: str | None
    authors: tuple[str, ...]
    published: str | None
    updated: str | None
    categories: tuple[str, ...]
    doi: str | None
    journal_ref: str | None
    source_url: str
    pdf_url: str | None
    topics: tuple[str, ...]
    source: str
    license: str = "unknown"
    publication_status: str = "unknown"
    license_verified_source: str | None = None
    publication_status_verified_source: str | None = None

    @classmethod
    def from_record(cls, row):
        if not isinstance(row, dict):
            raise ValueError("Expected a JSON object")
        version_id = text_field(row, "version_id") or ""
        arxiv_id, _ = split_version(version_id)
        provided_id = text_field(row, "arxiv_id")
        if provided_id is not None and provided_id != arxiv_id:
            raise ValueError("arxiv_id and version_id disagree")
        source = text_field(row, "source") or "arxiv"
        if source.lower() != "arxiv":
            raise ValueError("This importer accepts arXiv metadata")
        title = text_field(row, "title")
        if not title:
            raise ValueError("Missing title")
        doi = text_field(row, "doi")
        doi = DOI_PREFIX.sub("", doi).strip().lower() if doi else None
        if doi and not DOI.fullmatch(doi):
            doi = None
        license_name, license_source = curated_field(row, "license")
        publication, publication_source = curated_field(row, "publication_status")
        return cls(
            arxiv_id=arxiv_id, version_id=version_id, document_id=f"arxiv:{version_id}",
            title=title, abstract=text_field(row, "abstract"),
            authors=list_field(row, "authors"), published=text_field(row, "published"),
            updated=text_field(row, "updated"), categories=list_field(row, "categories"),
            doi=doi, journal_ref=text_field(row, "journal_ref"),
            source_url=f"https://arxiv.org/abs/{version_id}",
            pdf_url=text_field(row, "pdf_url"), topics=list_field(row, "topics"), source="arxiv",
            license=license_name, publication_status=publication,
            license_verified_source=license_source, publication_status_verified_source=publication_source,
        )

    def as_dict(self):
        return asdict(self)
