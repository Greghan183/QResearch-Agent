"""Translate versioned arXiv Atom entries to the repository's metadata records."""
from urllib.parse import urlsplit
from xml.etree import ElementTree

from .models import PaperMetadata, split_version

API = "https://export.arxiv.org/api/query"
NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def parse_feed(payload, topic):
    if len(payload) > 8 * 1024 * 1024:
        raise ValueError("Unsafe or oversized Atom response")
    xml = payload.decode("utf-8-sig")
    if "<!DOCTYPE" in xml.upper():
        raise ValueError("Unsafe or oversized Atom response")
    feed = ElementTree.fromstring(xml)
    if feed.tag != f"{{{NS['atom']}}}feed":
        raise ValueError("Expected an arXiv Atom feed")
    records = []
    for entry in feed.findall("atom:entry", NS):
        def field(tag):
            value = entry.findtext(tag, namespaces=NS)
            return " ".join(value.split()) if value else None

        identifier = urlsplit(field("atom:id") or "")
        if identifier.hostname not in {"arxiv.org", "export.arxiv.org"} or not identifier.path.startswith("/abs/"):
            raise ValueError("Invalid arXiv entry identifier")
        exact = identifier.path.removeprefix("/abs/")
        base, _ = split_version(exact)
        record = {
            "arxiv_id": base, "version_id": exact, "title": field("atom:title"),
            "abstract": field("atom:summary"), "published": field("atom:published"),
            "updated": field("atom:updated"), "doi": field("arxiv:doi"),
            "journal_ref": field("arxiv:journal_ref"),
            "authors": [name.text.strip() for name in entry.findall("atom:author/atom:name", NS) if name.text],
            "categories": [category.attrib["term"] for category in entry.findall("atom:category", NS)
                           if category.get("term")],
            "source": "arxiv", "source_url": f"https://arxiv.org/abs/{exact}",
            "pdf_url": f"https://arxiv.org/pdf/{exact}", "topics": [topic] if topic else [],
        }
        PaperMetadata.from_record(record)
        records.append(record)
    return records
