"""Local literature tools with explicit scope and traceable original evidence."""

from collections import defaultdict
from itertools import zip_longest
import json
from pathlib import Path
import re
import unicodedata

from ingestion.models import file_id
from ingestion.scheduler import rows
from ingestion.storage import digest
from qa_generation.admission import resolve_ref
from .answer import INPUT, citation, tokens
from .evidence_first import evidence_registry, generation_prompt, generation_schema, public_evidence
from .question_contract import PROTOCOL, active_contract

DIMENSIONS = {
    "research_question": r"\b(?:aims?|goal|objective|we study|we investigate|we address|problem)\b",
    "method": r"\b(?:algorithm|decoder|protocol|method|we apply|we use|first step)\b",
    "assumptions": r"\b(?:assum\w*|independent|identically distributed|non.i.i.d|trusted|adversar\w*|provided that|under the)\b",
    "noise_model": r"\b(?:depolariz\w*|noise model|noise level|channel|code.capacity|circuit.level|measurement error)\b",
    "setup": r"\b(?:simulat\w*|experiment\w*|Monte Carlo|hardware|qubits|setup|samples|benchmark\w*)\b",
    "results": r"\b(?:outperform\w*|reduc\w*|achiev\w*|increase\w*|improv\w*|results? show|threshold)\b",
    "limitations": r"\b(?:limitation|restricted|cannot|remains|future work|limited to|only benchmarked|not yet)\b",
}
TOPIC_ALIASES = {
    "量子纠错": "quantum error correction", "量子态验证": "quantum state verification",
    "量子子空间验证": "quantum subspace verification", "表面码": "surface code",
    "稳定子码": "stabilizer code", "译码": "decoding", "保真度": "fidelity",
}
PHYSICAL_CONTEXT = {"claim_status": "unreviewed_source_text", "math_formula_verified": False}



def normalized(text):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text or "").casefold()))


def relevance(query, fields):
    term = normalized(TOPIC_ALIASES.get(query.strip(), query))
    whole = normalized(" ".join(str(field or "") for field in fields))
    if not term:
        raise ValueError("A nonempty literature query is required")
    wanted = set(term.split())
    matching = wanted & set(whole.split())
    if term in whole:
        return 10 + len(wanted)
    return len(matching) / len(wanted) if len(matching) >= min(2, len(wanted)) else 0


def hit_summary(hit):
    return {key: hit[key] for key in ("chunk_id", "version_id", "section", "page_numbers", "rank", "score")}


def formal_gold_rows(path):
    if not path or not path.is_file():
        raise ValueError("The authoritative Gold QA export is unavailable")
    for row in rows(path):
        if (row.get("admission", {}).get("tier", "").casefold() == "gold"
                and row.get("human_review_status") == "accepted" and row.get("validation_status") == "admitted"):
            yield row


def group_key(ref):
    return (ref.get("span_id", ref["evidence_id"]), ref["char_start"])


def pack_one(index, question, hits, count, allowance, dimensions):
    registry, skipped = evidence_registry(index, question, hits, count)
    candidates = list(registry)
    # Take at most one distinct initial anchor per requested facet, then resume Dense order.
    leading = {}
    for name in dimensions:
        pattern = DIMENSIONS[name]
        anchor = next((item for item in candidates if item["citation_id"] not in leading
                       and re.search(pattern, item["text"], re.I)), None)
        if anchor:
            leading[anchor["citation_id"]] = anchor
    selected = []
    base = tokens(count, generation_prompt(question, []))
    for entry in [*leading.values(), *(x for x in candidates if x["citation_id"] not in leading)]:
        if tokens(count, generation_prompt(question, [*selected, entry])) - base <= allowance:
            selected.append(entry)
    wanted = {group_key(entry["sources"][0]) for entry in selected}
    constrained = []
    for hit in hits:
        offset = 0
        refs, sizes = [], []
        for size in hit["unit_sizes"]:
            group = hit["refs"][offset:offset + size]
            offset += size
            if group_key(group[0]) in wanted:
                refs.extend(group)
                sizes.append(size)
        if refs:
            constrained.append({**hit, "refs": refs, "unit_sizes": sizes})
    return constrained, {"eligible_slots": len(registry), "allocation_kept": len(selected),
                         "allocation_dropped": len(registry) - len(selected), "initial_registry_skips": skipped,
                         "allocated_tokens_used": tokens(count, generation_prompt(question, selected)) - base}


class LiteratureTools:
    def __init__(self, index, *, catalog=None, dense=None, count=None, query_cache=None,
                 gold=None, pdf_roots=(), pdf_paths=None, review_rows=(), retrieval=None):
        self.index, self.catalog, self.dense, self.count = index, catalog, dense, count
        self.query_cache, self.gold = query_cache, gold
        self.retrieval = retrieval
        self.pdf_roots, self.pdf_paths, self.review_rows = pdf_roots, pdf_paths or {}, review_rows
        self.abstracts = {r["version_id"]: r["text"] for r in index.evidence.values()
                          if r["evidence_scope"] == "abstract"}

    def exact(self, version):
        if version not in self.index.versions:
            raise ValueError(f"Unknown exact paper version: {version}")
        return self.index.versions[version]

    def metadata(self, version):
        item = self.exact(version)
        paper = self.index.papers.get(version)
        source = next((r.get("source_url") for r in self.index.sources.values()
                       if r["version_id"] == version and r["provider"] == "arxiv_metadata"), None)
        return {**self.index.works[item["work_id"]], "version_id": version,
                "pdf_sha256": item["pdf_sha256"], "abstract": self.abstracts.get(version),
                "fulltext_status": "technically_admitted" if paper else "metadata_only",
                "admitted_pages": paper["admitted_pages"] if paper else 0,
                "license": paper.get("license") if paper else None, "source_url": source}

    def search_papers(self, query, limit=8):
        if not 1 <= limit <= 30 or not query.strip():
            raise ValueError("A nonempty query and a result limit of 1–30 are required")
        candidates = []
        for version, item in self.index.versions.items():
            work = self.index.works[item["work_id"]]
            identity = query.strip().casefold().removeprefix("arxiv:")
            exact = any(identity == str(key or "").casefold()
                        for key in (version, work.get("arxiv_base_id"), work.get("normalized_doi")))
            score = 100 if exact else relevance(query, [work.get("title"), *work.get("authors", []),
                                                         *work.get("topics", []), self.abstracts.get(version)])
            if score:
                candidates.append((version, score))
        ordered = sorted(candidates, key=lambda pair: (-pair[1], pair[0] not in self.index.papers, pair[0]))
        return {"query": query, "total": len(ordered), "matches": [
            {**self.metadata(v), "match_score": score} for v, score in ordered[:limit]]}

    def read_paper(self, version, section=None, offset=0, limit=4):
        meta = self.metadata(version)
        if offset < 0 or not 1 <= limit <= 8:
            raise ValueError("Use an offset >= 0 and a limit of 1–8 structured passages")
        if version not in self.index.papers:
            return {"paper": meta, "status": "metadata_only", "passages": []}
        if self.catalog is None:
            raise ValueError("The structured chunk catalog is required")
        chunks = sorted((r for r in self.catalog.values() if r["version_id"] == version),
                        key=lambda r: (r["page_numbers"][0], r["refs"][0]["char_start"], r["chunk_id"]))
        inventory = list(dict.fromkeys(r["section"] for r in chunks))
        selected = [r for r in chunks if not section or normalized(section) in normalized(r["section"])]
        passages = [{"chunk_id": row["chunk_id"], "section": row["section"], "text": row["text"],
                     "math_status": row["math_status"],
                     "sources": [citation(self.index, ref) for ref in row["refs"]]} for row in selected[offset:offset+limit]]
        return {"paper": meta, "status": "ok" if passages else "no_structured_passage", "sections": inventory,
                "passages": passages, "total": len(selected),
                "next_offset": offset + limit if offset + limit < len(selected) else None}

    def inspect_source(self, version, page, start=None, end=None):
        self.exact(version)
        paper = self.index.papers.get(version)
        if not paper:
            return {"version_id": version, "status": "metadata_only", "page": page}
        if not 1 <= page <= paper["pdf_pages"]:
            raise ValueError("Page is outside the physical PDF range")
        if (start is None) != (end is None):
            raise ValueError("Character start and end must be provided together")
        pdf = next((candidate for candidate in
                    [*self.pdf_paths.get(version, ()), *(Path(root)/"raw"/"pdf"/f"{file_id(version)}.pdf" for root in self.pdf_roots)]
                    if candidate.is_file() and digest(candidate)[0] == paper["pdf_sha256"]), None)
        url = paper["source_url"].replace("/abs/", "/pdf/", 1) + f"#page={page}"
        result = {"version_id": version, "status": "ok", "page": page, "pdf_sha256": paper["pdf_sha256"],
                  "pdf_url": url, "local_pdf": str(pdf.resolve()) if pdf else None, **PHYSICAL_CONTEXT}
        row = self.index.pages.get(version, {}).get(page)
        if start is not None:
            if row is None or not 0 <= start < end <= len(row["text"]) or end-start > 4000:
                raise ValueError("The requested interval is not within admitted page text or exceeds 4000 characters")
            ref = self.index.make_ref(row, start, end)
            result["excerpt"] = {"text": ref["text"], "source": citation(self.index, ref)}
        result["admitted_text"] = row is not None
        result["admitted_text_length"] = len(row["text"]) if row else None
        result["formula_risk"] = row.get("formula_risk") if row else None
        result["review_items"] = [
            {key: item.get(key) for key in ("evidence_id", "chunk_id", "evidence_scope", "formula_risk",
                                           "math_status", "char_start", "char_end", "bbox", "review_status")}
            for item in self.review_rows if item.get("version_id") == version and
            (item.get("page_number") == page or page in item.get("page_numbers", ()))][:30]
        return result

    def search_qa(self, query, limit=6):
        if not self.gold or not self.gold.is_file():
            raise ValueError("The authoritative Gold QA export is unavailable")
        if not query.strip() or not 1 <= limit <= 20:
            raise ValueError("A nonempty query and a result limit of 1–20 are required")
        found = []
        for row in formal_gold_rows(self.gold):
            score = relevance(query, [row.get("qa_id"), row.get("question"), row.get("answer"), row.get("topic")])
            if score:
                found.append((score, row))
        results = []
        for _, row in sorted(found, key=lambda pair: (-pair[0], pair[1]["qa_id"]))[:limit]:
            verified = [{"text": resolve_ref(self.index, ref)["text"],
                         "source": citation(self.index, ref)} for ref in row["evidence_refs"]]
            results.append({key: row[key] for key in ("qa_id","question","answer","topic","human_review_status")} |
                           {"evidence": verified})
        return {"query": query, "matches": results, "total": len(found), "source": "authoritative_gold_read_only"}

    def retrieve_hits(self, question, version, top_k, *, feedback_query=None, broaden=False):
        filters = {"version_id": version} if version else None
        if self.retrieval is not None:
            return self.retrieval.retrieve(question, filters=filters, feedback_query=feedback_query, broaden=broaden)
        return self.dense.retrieve(question, top_k=top_k, query_cache=self.query_cache, filters=filters)

    def retrieve_evidence(self, question, version=None, *, top_k=5, feedback_query=None, broaden=False):
        if version is not None:
            self.exact(version)
        if self.dense is None or self.count is None:
            raise ValueError("Dense retrieval and the local Qwen tokenizer are required")
        hits = self.retrieve_hits(question, version, top_k, feedback_query=feedback_query, broaden=broaden)
        if version and any(hit["version_id"] != version for hit in hits):
            raise ValueError("Dense returned a hit outside the exact paper version")
        contract = active_contract(question, version)
        registry, skipped = evidence_registry(self.index, question, hits, self.count, contract=contract)
        return self.assembled(question, hits, registry, skipped, contract=contract)

    def assembled(self, question, hits, registry, skipped, *, contract=None):
        draft = generation_prompt(question, registry, contract=contract)
        size = tokens(self.count, draft)
        schema_tokens = self.count(json.dumps(generation_schema(registry, contract=contract), ensure_ascii=False,separators=(",",":")))
        if size > INPUT - 768 or size + schema_tokens > INPUT:
            raise ValueError("Evidence registry exceeds the existing generation budget")
        protocol = {"verification_protocol": PROTOCOL, "question_contract_task": contract.task_type} if contract else {}
        return {**protocol, "question": question, "hits": [hit_summary(hit) for hit in hits], "registry_skipped": skipped,
                "registry": [public_evidence(entry) for entry in registry], "input_tokens": size,
                "schema_tokens": schema_tokens, "packed_hits": hits,
                "status": "evidence_ready" if registry else "no_admissible_evidence"}

    def compare_papers(self, question, versions, dimensions=tuple(DIMENSIONS), *, top_k=5):
        if len(versions) < 2:
            raise ValueError("Comparison requires at least two exact paper versions")
        return self.dimension_evidence(question, versions, dimensions, top_k=top_k)

    def dimension_evidence(self, question, versions, dimensions, *, top_k=5):
        if (not 1 <= len(versions) <= 4 or len(set(versions)) != len(versions) or not dimensions or
                len(set(dimensions)) != len(dimensions) or set(dimensions) - DIMENSIONS.keys()):
            raise ValueError("Use 1–4 distinct exact versions and recognized distinct comparison dimensions")
        works = [self.exact(version)["work_id"] for version in versions]
        if len(set(works)) != len(works):
            raise ValueError("Specify distinct works for research comparisons")
        if self.dense is None or self.count is None:
            raise ValueError("Dense retrieval and the local Qwen tokenizer are required")
        qualifier = "只按每篇论文自身证据作答；保留科学假设、噪声设定并区分模拟与实际实验。"
        if len(versions) > 1:
            qualifier += "每条论断只描述一篇论文，不跨论文混用证据或排名。"
        scoped = question + "\n" + qualifier
        base = tokens(self.count, generation_prompt(scoped, []))
        allocation = (INPUT - 768 - base - 32) // len(versions)
        if allocation < 100:
            raise ValueError("The question leaves insufficient evidence budget per paper")
        packed, diagnostics = {}, {}
        for version in versions:
            hits = self.retrieve_hits(question, version, top_k)
            if any(hit["version_id"] != version for hit in hits):
                raise ValueError("Dense returned a hit outside the exact paper version")
            packed[version], detail = pack_one(self.index, scoped, hits, self.count, allocation, dimensions)
            diagnostics[version] = {**detail, "pool": [hit_summary(hit) for hit in hits]}
        ordered = [hit for group in zip_longest(*packed.values()) for hit in group if hit is not None]
        registry, skipped = evidence_registry(self.index, scoped, ordered, self.count)
        result = self.assembled(scoped, ordered, registry, skipped)
        by_paper = defaultdict(list)
        for entry in registry:
            source_versions = {source["version_id"] for source in entry["sources"]}
            if len(source_versions) != 1 or not source_versions <= set(versions):
                raise ValueError("One evidence unit contains mixed or unexpected versions")
            by_paper[next(iter(source_versions))].append(entry)
        details = []
        for version in versions:
            categories = {}
            for name in dimensions:
                relevant = [entry["citation_id"] for entry in by_paper[version]
                            if re.search(DIMENSIONS[name], entry["text"], re.I)]
                categories[name] = {"status": "source_text_found" if relevant else "insufficient_in_selected_evidence",
                                    "evidence_ids": relevant[:3]}
            details.append({"version_id": version, "title": self.metadata(version)["title"],
                            "status": "evidence_ready" if by_paper[version] else "no_admissible_evidence",
                            "selected_slots": [entry["citation_id"] for entry in by_paper[version]],
                            "dimensions": categories, **diagnostics[version]})
        return {**result, "requested_question":question,"per_paper": details, "per_paper_token_cap":allocation,
                "same_basis_comparison": "not_established_by_selected_evidence",
                "paper_count": len(versions), "dimensions":list(dimensions)}
