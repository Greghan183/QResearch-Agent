"""Choose one verified page representation and preserve specialized candidates."""
from collections import Counter
import re
import sqlite3

from .adaptive_router import compare_page, inspect_page, margin_repeats, route, visible_text
from .batch_collector import SEEDS
from .corpus_builder import categorize_formulas, formula_candidates, page_documents, provenance
from .models import file_id
from .parser_benchmark import find_results
from .parser_runner import read_json, read_paper, verified_run


def accepted(status):
    return status in {"accepted","accepted_with_warning"}


def quality_flags(page, assessment):
    flags = set(page["quality_flags"])
    if assessment["features"]["layout_conflict"]:
        flags.add("uncertain_column_order")
    if assessment["features"]["severe_glyph_loss"]:
        flags.add("suspected_garbled_text")
    return sorted(flags)

def specialized_page_index(roots, version, pdf_hash):
    """Resolve exact input identity independently for every cached physical page."""
    selected = {}
    for root in roots:
        for backend in ("docling", "mineru"):
            directory = root/"processed"/"parsers"/backend/file_id(version)
            for marker in sorted(directory.glob("*/current.json")):
                hit = verified_run(marker.parent)
                if not hit:
                    continue
                path, run = hit
                if run["pdf_sha256"] != pdf_hash or run["version_id"] != version or run["backend"] != backend:
                    continue
                document = read_json(path/"paper.json")
                for page in document["pages"]:
                    number = page["page_number"]
                    equations = [item for item in document["equations"] if item["page_number"] == number]
                    rank = (any(item["latex"] and item["bbox"] for item in equations),
                            run["key"]["formula_enabled"], run["status"] != "partial",
                            run["files"]["paper.json"][0])
                    key = backend,number
                    if key not in selected or rank > selected[key][0]:
                        selected[key] = rank, (run, document), root
    return selected


def assess(corpus,plan,profile,config,*,known=None,scheduler=None,approvals=None,strategy="adaptive"):
    versions = [row["version_id"] for row in plan]
    runs,results = find_results(corpus,corpus,versions)
    runs = {(m["backend"],m["version_id"]):m for m in runs}
    evidence = {}
    all_docs,candidates,decisions,pages_for_review,pages_rejected,paper_manifest = [],[],[],[],[],[]
    all_valid_pdfs = {}
    for version in versions:
        try:
            meta,_,checksum = read_paper(corpus,version)
            all_valid_pdfs[version] = (meta,checksum)
        except (OSError,ValueError,sqlite3.Error):
            pass
    by_sha = {}
    pdf_duplicates = []
    parsed_versions = []
    for row in plan:
        version = row["version_id"]
        fast = results.get(("pymupdf",version))
        if version not in all_valid_pdfs or not fast:
            continue
        paper,checksum = all_valid_pdfs[version]
        if checksum in by_sha:
            pdf_duplicates.append({"left":by_sha[checksum],"right":version,"method":"pdf_sha256"})
            continue
        by_sha[checksum] = version
        parsed_versions.append(version)
        base_source = provenance(fast,runs["pymupdf",version],paper)
        specialists = specialized_page_index((corpus,known) if known and known!=corpus else (corpus,),
                                             version,checksum) if strategy!="fast" else {}
        margin = margin_repeats(fast["pages"])
        assessed = {}
        for pg in fast["pages"]:
            n = pg["page_number"]
            state = inspect_page(pg,config,repeated_margin=margin[n],seed=paper["arxiv_id"] in SEEDS,
                                 qsv=row["primary_topic"]=="qsv")
            assessed[n] = state
        manifest_pages = []
        for page in sorted(fast["pages"],key=lambda p:(-assessed[p["page_number"]]["risk"]["evidence_priority"],
                                                       -max(assessed[p["page_number"]]["risk"].values()),p["page_number"])):
            n = page["page_number"]
            state = assessed[n]
            code, choices, why = route(state,config)
            if strategy=="fast":
                choices=[]
            current,preferred_source,seen,alternatives = page,base_source,[],[]
            coverage = {}
            has_formula = False
            combined_improved = False
            for backend in choices:
                saved = specialists.get((backend,n))
                origin = "cached_parser"
                selected = None
                if saved:
                    _, selected, artifact_root = saved
                elif scheduler and not (code == "C" and has_formula) and not (
                    code == "D" and has_formula and combined_improved and
                    inspect_page(current,config)["risk"]["layout_risk"]<config["thresholds"]["high"]
                ):
                    selected,origin = scheduler.enhance(backend,version,n,checksum)
                    artifact_root = corpus
                else:
                    artifact_root = corpus
                    origin = "unnecessary_after_enhancement" if has_formula else "no_cached_parser"
                if not selected:
                    alternatives.append({"backend":backend,"status":origin if scheduler else "no_cached_parser"})
                    continue
                run,doc = selected
                source = provenance(doc,run,paper)
                if artifact_root != corpus:
                    source["parser_run_root"]="verified_reference_cache"
                alt = next((p for p in doc["pages"] if p["page_number"]==n),None)
                if alt is None:
                    alternatives.append({"backend":backend,"status":"missing_page"})
                    continue
                second = inspect_page(alt,config)
                alt_candidates = [c for c in formula_candidates(paper,doc,source) if c["page_number"]==n]
                has_formula |= any(c["bbox"] and c["latex"] for c in alt_candidates)
                coverage[backend] = {n}
                seen.extend(alt_candidates)
                improved,reason = compare_page(
                    current,alt,inspect_page(current,config),second,config)
                if improved:
                    current,preferred_source = alt,source
                    combined_improved = True
                alternatives.append({"backend":backend,"status":"verified","selection_result":reason,
                                     "rescan_risk":second["risk"],"source":source,"formula_candidates":len(alt_candidates)})
            chosen_assessment=inspect_page(current,config)
            flags=quality_flags(current,chosen_assessment)
            risk_unverified=bool(seen or state["risk"]["formula_risk"]>=config["thresholds"]["high"])
            if risk_unverified:
                flags.append("unverified_math_content")
            doc, = page_documents(paper,{**fast,"pages":[{**current,"quality_flags":flags}]},
                                  preferred_source,profile,coverage)
            doc["selected_backend"]=preferred_source["parser_name"]
            doc["selection_reason"]="demonstrated_text_or_layout_improvement" if combined_improved else "kept_verified_pymupdf"
            doc["quality_profile"]=profile
            doc["contains_unverified_formula"]=risk_unverified
            doc["math_evidence_eligible"]=False
            doc["bbox"]=[0,0,current["width_pt"],current["height_pt"]]
            if accepted(doc["quality_status"]):
                all_docs.append(doc)
            else:
                stub={k:doc[k] for k in ("doc_id","paper_id","version_id","page_number","source","quality_flags","quality_status")}
                stub["record_type"]="page"
                (pages_rejected if doc["quality_status"]=="rejected" else pages_for_review).append(stub)
            unresolved = bool(choices) and (
                not any(a["status"]=="verified" for a in alternatives)
                or (code in {"C","D"} and not has_formula)
                or (code in {"B","D"} and not combined_improved
                    and max(chosen_assessment["risk"][kind] for kind in ("layout_risk","text_risk"))
                    >= config["thresholds"]["high"])
            )
            if unresolved:
                pages_for_review.append({"record_type":"page_enhancement","version_id":version,
                                         "page_number":n,"quality_status":"needs_review","route":code,
                                         "reason":"specialized_evidence_unavailable","attempts":alternatives})
            for candidate in seen:
                candidate_id=candidate["candidate_id"]
                if candidate_id in evidence:
                    continue
                evidence[candidate_id]={
                    "equation_number": (match.group(1) if (match:=re.search(r"\\tag\{([A-Za-z0-9.-]+)\}",candidate["latex"] or "")) else None),
                    "surrounding_context":visible_text(current)[:240],
                }
                candidates.append(candidate)
            manifest_pages.append(n)
            decisions.append({"version_id":version,"page_number":n,"pdf_sha256":checksum,
                              "route":code,"route_reason":why,"risk":state,"selected_backend":doc["selected_backend"],
                              "selection_reason":doc["selection_reason"],"quality_status":doc["quality_status"],
                              "alternate_results":alternatives,"formula_available_from":sorted(coverage),
                              "enhancement_state":"E" if unresolved else code})
        admitted = sum(d["version_id"]==version for d in all_docs)
        paper_manifest.append({
            "paper_id":paper["arxiv_id"],"version_id":version,"pdf_sha256":checksum,
            "primary_topic":row["primary_topic"],"pdf_pages":fast["page_count"],
            "processed_pages":sorted(manifest_pages),"admitted_pages":admitted,
            "admission_coverage":round(admitted/fast["page_count"],6),
            "license":paper.get("license","unknown"),"source_url":paper["source_url"],
            "pymupdf_source":base_source,
        })
    equations,pending,rejected,matches = categorize_formulas(candidates,approvals or {})
    statuses={r["candidate_id"]:status for items,status in
              ((equations,"verified"),(pending,"needs_review"),(rejected,"rejected")) for r in items}
    for item in candidates:
        item.update({**evidence[item["candidate_id"]],"equation_id":"eq-"+item["candidate_id"].removeprefix("eqc-"),
                     "raw_latex":item["latex"],"review_status":statuses[item["candidate_id"]],
                     "quality_flags":[] if item["bbox"] else ["unverified_coordinates"]})
    all_docs.sort(key=lambda d:(d["version_id"],d["page_number"]))
    decisions.sort(key=lambda d:(d["version_id"],d["page_number"]))
    parsed_lookup={p["version_id"] for p in paper_manifest}
    stats={"selected_versions":len(plan),"valid_fulltext_records":len(all_valid_pdfs),
           "independent_verified_fulltext":len({digest for _,digest in all_valid_pdfs.values()}),
           "parsed_independent_fulltext":len(paper_manifest),
           "pdf_pages":sum(r["pdf_pages"] for r in paper_manifest),"admitted_documents":len(all_docs),
           "fulltext_with_admitted_content":sum(r["admitted_pages"]>0 for r in paper_manifest),
           "parser_formula_candidates":len(candidates),"human_verified_equations":len(equations),
           "formula_region_pairs":matches,"risk_levels":dict(Counter(d["risk"]["level"] for d in decisions)),
           "routes":dict(Counter(d["route"] for d in decisions)),
           "selected_backend_pages":dict(Counter(d["selected_backend"] for d in decisions)),
           "checked_specialized_pages":dict(Counter(a["backend"] for d in decisions
                                 for a in d["alternate_results"] if a["status"]=="verified")),
           "page_quality":dict(Counter(d["quality_status"] for d in decisions)),
           "pdf_duplicate_relationships":pdf_duplicates,
           "missing_pdf_versions":[v for v in versions if v not in all_valid_pdfs],
           "missing_parsed_versions":[v for v in versions if v not in parsed_lookup]}
    records={"paper_manifest.jsonl":paper_manifest,"documents.jsonl":all_docs,
             "equation_candidates.jsonl":sorted(candidates,key=lambda r:r["candidate_id"]),
             "equations.jsonl":equations,"review_queue.jsonl":pages_for_review+pending,
             "rejected_records.jsonl":pages_rejected+rejected}
    return records,stats,decisions
