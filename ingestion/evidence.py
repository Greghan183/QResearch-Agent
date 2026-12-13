"""Map existing arXiv records, verified PDFs and external passages to evidence."""
from collections import defaultdict
import re
import unicodedata

from .models import DOI_PREFIX
from .parsers.schema import fingerprint

SCHEMA_VERSION = "0.2.7.1"
CONDITION = re.compile(r"\b(?:suppose|assume|provided that|only if|if and only if|under the assumption|spectral gap|confidence level)\b", re.I)
CONDITION_ONLY = re.compile(r"\b(?:suppose|assume|provided that|only if|if and only if|under the assumption)\b", re.I)


def canonical_text(text):
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def evidence_content_hash(text, latex=None, *, equation=False):
    return fingerprint([canonical_text(latex if equation else text), latex])


def doi(value):
    return DOI_PREFIX.sub("", value.strip()).lower() if value else None


def work_id(namespace, identity):
    return "work-" + fingerprint([namespace, identity])


def source(version, provider, upstream_id, url, digest, *, release=None, license="unknown",
           dataset_license=None, license_reference=None):
    key = [version, provider, upstream_id, release, digest]
    return {
        "artifact_id": "src-" + fingerprint(key), "version_id": version,
        "provider": provider, "upstream_id": upstream_id, "source_url": url, "release_id": release,
        "fetched_at": None,
        "artifact_sha256": digest, "source_license": license, "dataset_license": dataset_license,
        "digest_kind": "pdf_sha256" if provider == "arxiv_pdf" else "canonical_record_sha256",
        "license_status": "documented" if license != "unknown" and license_reference else "unknown",
        "license_reference": license_reference,
    }


def record(work, version, artifact, scope, kind, reference, *, text=None, latex=None, page=None,
           bbox=None, section=None, offsets=None, quality="accepted", review="unreviewed",
           parser=None, risk=None):
    if page is not None and (type(page) is not int or page < 1):
        raise ValueError("Physical page numbers are positive integers")
    if bbox is not None and page is None:
        raise ValueError("A PDF bounding box requires a physical page")
    start, end, coordinates = offsets or (None, None, None)
    identity = [work, version, artifact["artifact_id"], scope, reference, page, bbox, start, end, coordinates]
    parser = parser or {}
    allowed = {
        "metadata": ["discovery"], "abstract": ["discovery", "abstract_claims"],
        "fulltext_passage": ["ordinary_text"], "pdf_text": ["ordinary_text"],
        "verified_equation": ["scientific_evidence"],
        "verified_theorem_condition": ["scientific_evidence"],
    }
    return {
        "evidence_id": "ev-" + fingerprint(identity), "work_id": work, "version_id": version,
        "artifact_id": artifact["artifact_id"], "evidence_scope": scope, "content_type": kind,
        "text": text, "raw_latex": latex, "section_path": section or [],
        "page_number": page, "bbox": bbox, "char_start": start, "char_end": end,
        "offset_coordinate_system": coordinates, "source_reference": reference,
        "normalized_content_hash": evidence_content_hash(text, latex, equation=scope == "verified_equation"),
        "quality_status": quality, "review_status": review, "formula_risk": risk,
        "parser_name": parser.get("parser_name"), "parser_version": parser.get("parser_version"),
        "parser_config_hash": parser.get("parser_config_hash"), "license_status": artifact["license_status"],
        "allowed_usage": allowed.get(scope, ["review_only"]),
    }


def condition_rows(document):
    for block in document["blocks"]:
        text = block["text"]
        if block["bbox"] is None or not CONDITION.search(text):
            continue
        if block["block_type"] in {"theorem", "proof"} or CONDITION_ONLY.search(text):
            yield block


def metadata_layers(versions, pdf_inputs):
    works, entries, sources, abstracts, evidence = {}, [], {}, [], []
    pdfs = {row["version_id"]: row for row in pdf_inputs}
    latest = {}
    for row in versions:
        latest[row["arxiv_id"]] = row
        arxiv_id, ver = row["arxiv_id"], row["version_id"]
        work = work_id("arxiv", arxiv_id)
        entries.append({
            "version_id": ver, "work_id": work, "source_version": ver,
            "published_at": row.get("published"), "updated_at": row.get("updated"),
            "pdf_sha256": pdfs.get(ver, {}).get("pdf_sha256"), "version_status": "arxiv_exact",
        })
        payload = {field: row.get(field) for field in ("title","abstract","authors","doi","published","version_id","categories")}
        part = source(ver, "arxiv_metadata", ver, row["source_url"], fingerprint(payload),
                      license="cc0-1.0", dataset_license="cc0-1.0",
                      license_reference="https://info.arxiv.org/help/license/index.html#metadata-license")
        sources[part["artifact_id"]] = part
        evidence.append(record(work, ver, part, "metadata", "bibliography", "title", text=row["title"]))
        if row.get("abstract"):
            abstracts.append(record(work, ver, part, "abstract", "text", "abstract", text=row["abstract"]))
    for arxiv_id, row in latest.items():
        key = work_id("arxiv", arxiv_id)
        works[key] = {"work_id": key, "normalized_doi": doi(row.get("doi")), "arxiv_base_id": arxiv_id,
                      "corpus_id": None, "title": row["title"], "authors": row.get("authors", []),
                      "publication_year": (row.get("published") or "")[:4] or None,
                      "topics": row.get("topics", [])}
    return works, entries, sources, abstracts, evidence


def build_evidence(versions, bundle, external, *, condition_reviews=()):
    versions = tuple(versions)
    works, entries, sources, abstracts, evidence = metadata_layers(versions, bundle["paper_manifest.jsonl"])
    version_index = {r["version_id"]: r for r in entries}
    version_metadata = {r["version_id"]: r for r in versions}
    doi_map = defaultdict(list)
    for item in works.values():
        if item["normalized_doi"]:
            doi_map[item["normalized_doi"]].append(item["work_id"])
    for item in external:
        candidate = doi_map.get(doi(item.get("doi")), [])
        key = candidate[0] if len(candidate) == 1 else work_id(item["provider"], item["upstream_id"])
        if key not in works:
            works[key] = {"work_id": key, "normalized_doi": doi(item.get("doi")), "arxiv_base_id": None,
                          "corpus_id": item["upstream_id"] if item["provider"].startswith("semantic_scholar") else None,
                          "title": item["title"], "authors": item.get("authors") or [],
                          "publication_year": item.get("publication_year"), "topics": []}
        payload = {k: v for k, v in item.items() if k != "approval_reference"}
        art = source(None, item["provider"], item["upstream_id"], item["source_url"], fingerprint(payload),
                     release=item["release_id"], license=item["source_license"],
                     dataset_license=item["dataset_license"], license_reference=item["license_url"])
        sources[art["artifact_id"]] = art
        evidence.append(record(key, None, art, item["evidence_scope"], "text", item["passage_id"],
                               text=item["text"], section=item.get("section_path"),
                               offsets=(item.get("char_start"),item.get("char_end"),item.get("offset_coordinate_system"))))
    for item in bundle["paper_manifest.jsonl"]:
        version = item["version_id"]
        meta = version_metadata[version]
        art = source(version,"arxiv_pdf", version, item["source_url"], item["pdf_sha256"],
                     license=meta.get("license", "unknown"), license_reference=meta.get("license_verified_source"))
        sources[art["artifact_id"]] = art

    pdf_sources = {r["version_id"]: r for r in sources.values() if r["provider"] == "arxiv_pdf"}
    conditions, candidates, verified, claims = [], [], [], []
    candidate_index = {}
    for doc in sorted(bundle["documents.jsonl"], key=lambda item: item["doc_id"]):
        version = doc["version_id"]
        work, art = version_index[version]["work_id"], pdf_sources[version]
        evidence.append(record(work, version, art, "pdf_text", "page", doc["doc_id"], text=doc["text"],
                               page=doc["page_number"], bbox=doc.get("bbox"),
                               quality=doc["quality_status"], parser=doc["source"],
                               risk=doc.get("contains_unverified_formula")))
        for block in condition_rows(doc):
            candidate = record(work, version, art, "theorem_condition", "block", block["block_id"],
                               text=block["text"], page=doc["page_number"], bbox=block["bbox"],
                               section=block.get("section_path"), quality="needs_review",
                               review="pending", parser=doc["source"])
            candidate["review_binding_sha256"] = fingerprint([art["artifact_sha256"], doc["source"]["parser_artifact_sha256"],
                                                                candidate["evidence_id"], candidate["normalized_content_hash"]])
            conditions.append(candidate)
    for item in bundle["equation_candidates.jsonl"]:
        version = item["version_id"]
        formula = record(version_index[version]["work_id"], version, pdf_sources[version], "equation_candidate",
                         "equation", item["candidate_id"], latex=item["raw_latex"], page=item["page_number"],
                         bbox=item["bbox"], quality="needs_review", review="pending", parser=item["source"])
        candidate_index[item["candidate_id"]] = formula
        candidates.append(formula)
    formulas = {item["candidate_id"]: item for item in bundle["equations.jsonl"]}
    condition_index = {item["evidence_id"]: item for item in conditions}
    approved_ids = set()
    for review in condition_reviews:
        if not review.get("reviewer") or review.get("decision") != "approved" or review.get("conditions_complete") is not True:
            raise ValueError("An explicit human approval of all linked conditions is required")
        formula = formulas.get(review.get("equation_candidate_id"))
        if not formula:
            raise ValueError("Reviewed condition must link to an approved equation from the same current run")
        equation = candidate_index[formula["candidate_id"]]
        condition_ids = review.get("condition_evidence_ids")
        if not isinstance(condition_ids,list) or not condition_ids or len(condition_ids)!=len(set(condition_ids)):
            raise ValueError("A claim needs unique condition evidence IDs")
        bound = [condition_index.get(cid) for cid in condition_ids]
        if any(not item or item["version_id"] != equation["version_id"] for item in bound):
            raise ValueError("Condition and equation must resolve to the same exact version")
        if review.get("binding_sha256") != fingerprint([equation["evidence_id"],formula["latex"],
                                                        formula["source"]["parser_artifact_sha256"],
                                                        [item["review_binding_sha256"] for item in bound]]):
            raise ValueError("Stale mathematical review evidence")
        if equation["evidence_id"] in approved_ids:
            raise ValueError("Duplicate reviewed equation")
        approved_ids.add(equation["evidence_id"])
        proof = {**equation, "evidence_id": "ev-" + fingerprint(["verified", equation["evidence_id"]]),
                 "evidence_scope": "verified_equation", "quality_status": "accepted",
                 "review_status": "verified", "raw_latex": formula["latex"],
                 "normalized_content_hash": evidence_content_hash(None, formula["latex"], equation=True),
                 "allowed_usage": ["scientific_evidence"]}
        verified.append(proof)
        linked = []
        for item in bound:
            accepted = {**item, "evidence_id": "ev-" + fingerprint(["verified", item["evidence_id"]]),
                        "evidence_scope": "verified_theorem_condition", "quality_status": "accepted",
                        "review_status": "verified", "allowed_usage": ["scientific_evidence"]}
            if accepted not in verified:
                verified.append(accepted)
            linked.append(accepted["evidence_id"])
        claims.append({"claim_id":"claim-" + fingerprint([proof["evidence_id"],linked]),
                       "equation_evidence_id":proof["evidence_id"],"condition_evidence_ids":linked,
                       "supporting_context_ids":[],"paper_version":equation["version_id"],
                       "review_status":"verified","reviewer":review["reviewer"]})
    records = evidence + abstracts + conditions + candidates + verified
    if len({r["evidence_id"] for r in records}) != len(records):
        raise ValueError("Evidence IDs must be unique")
    return {
        "works.jsonl": sorted(works.values(), key=lambda item:item["work_id"]),
        "versions.jsonl": sorted(entries,key=lambda item:item["version_id"]),
        "sources.jsonl": sorted(sources.values(),key=lambda item:item["artifact_id"]),
        "evidence.jsonl": sorted(records,key=lambda item:item["evidence_id"]),
        "equations.jsonl": sorted((r for r in verified if r["evidence_scope"]=="verified_equation"),key=lambda r:r["evidence_id"]),
        "theorem_conditions.jsonl": sorted(conditions + [r for r in verified if r["evidence_scope"]=="verified_theorem_condition"],key=lambda r:r["evidence_id"]),
        "claims.jsonl": sorted(claims,key=lambda r:r["claim_id"]),
    }
