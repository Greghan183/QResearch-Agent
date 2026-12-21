"""One bounded repair round driven only by evidence or protocol diagnostics."""
from .retrieval_feedback import new_evidence
from .comparison_planner import align
from .evidence_extractor import pack
from .answer_generator_v060 import PromptBudget, run

STRUCTURE = {"structured_output_error", "invalid_candidate_claim", "invalid_citation_id",
             "comparison_condition_not_in_claim", "invalid_comparison_link", "response_truncated", "incomplete_response"}
EVIDENCE = {"missing_paper_coverage", "no_admissible_evidence", "insufficient_evidence_candidate",
            "insufficient_answer_coverage", "comparison_evidence_incomplete"}
SOURCE_CONFLICTS = {"DECLARED_PAPER_CITATION_CONFLICT", "NAMED_PAPER_CITATION_CONFLICT",
                    "EXPLICIT_PAPER_ID_CONFLICT", "MIXED_OR_WRONG_PAPER_SCOPE"}


def repair_reason(raw, public):
    if public["status"] == "answer":
        return None
    reason = public.get("reason")
    vote = raw.get("verification", {})
    if reason in EVIDENCE:
        return "evidence_coverage"
    if reason == "paper_attribution_conflict" or any(
            item["reason"] in SOURCE_CONFLICTS for item in public.get("guard_flags", [])):
        return "paper_attribution"
    if any(item.get("state") == "missing" for item in vote.get("condition_checks", [])):
        return "missing_conditions"
    if reason in STRUCTURE and raw.get("error", {}).get("stage") == "generation":
        return "generation_protocol"
    return None


def execute(index, plan, streams, count, first_client, *, mode="extracted", protocol="v060", context=8192,
            enable_repair=False, second_client=None, supplemental_lookup=None):
    def attempt(hits, client, hint=None):
        budget = PromptBudget(plan, context, protocol, hint)
        registered, facts, skipped = pack(index, plan, hits, count, budget, mode=mode)
        raw, public = run(index, plan, registered, count, client, context=context, protocol=protocol, hint=hint)
        alignment = align(plan, registered, facts)
        if public["status"] != "answer":
            public["evidence_gaps"] = {
                "reason": public.get("reason"),
                "missing_papers": [version for version in plan.versions
                                   if not any(fact["source_version"] == version for fact in facts)],
                "unrepresented_dimension_cues": alignment["missing_dimensions"],
                "unconfirmed_condition_units": [row["unit"] for row in raw.get("verification", {}).get(
                    "condition_checks", []) if row.get("state") in {"missing", "uncertain"}],
            }
        return {"raw": raw, "published": public, "extraction": facts, "rejected": skipped,
                "alignment": alignment, "registry": raw["evidence_registry"]}

    first = attempt(streams, first_client)
    report = {"first": first, "final": first["published"], "repair": {"status": "not_enabled"}}
    if not enable_repair:
        return report
    reason = repair_reason(first["raw"], first["published"])
    if reason is None:
        report["repair"] = {"status": "not_applicable", "reason": first["published"].get("reason")}
        return report
    if second_client is None:
        raise ValueError("Repair requires a separately budgeted second round")
    next_streams = [list(stream) for stream in streams]
    trace = {"status": "attempted", "reason": reason, "supplemental_searches": 0}
    report["repair"] = trace
    if reason in {"evidence_coverage", "missing_conditions"} and supplemental_lookup:
        scopes = plan.versions or (None,)
        represented = {source["version_id"] for entry in first["registry"] for source in entry["sources"]}
        missing = [i for i, version in enumerate(scopes) if version and version not in represented]
        issue_side = missing[0] if missing else 0
        if not missing and reason == "missing_conditions":
            units = {row["unit"] for row in first["raw"].get("verification", {}).get("condition_checks", [])
                     if row.get("state") == "missing"}
            by_slot = {entry["citation_id"]:entry for entry in first["registry"]}
            for claim in (first["raw"].get("candidate") or {}).get("claims", []):
                if claim["unit"] in units and scopes != (None,):
                    issue_side = scopes.index(by_slot[claim["evidence"][0]]["sources"][0]["version_id"])
                    break
        version = scopes[issue_side]
        query = plan.question + "\n" + (" ".join(plan.conditions) or "assumptions necessary conditions scope supporting evidence")
        trace.update(supplemental_searches=1, supplemental_version=version, query=query)
        try:
            additional = list(supplemental_lookup(query, version))
            if version and any(hit["version_id"] != version for hit in additional):
                raise ValueError("Supplemental retrieval violated the exact version filter")
        except (OSError, ValueError, RuntimeError) as exc:
            trace.update(status="supplemental_failure", error=str(exc))
            return report
        has = {hit["chunk_id"] for hit in next_streams[issue_side]}
        next_streams[issue_side].extend(hit for hit in additional if hit["chunk_id"] not in has)
    second = attempt(next_streams, second_client, reason)
    report["second"] = second
    trace["new_evidence"] = new_evidence(first, second)
    status = second["published"]["status"]
    if status == "answer" or status == "partial" and first["published"]["status"] != "partial":
        report["final"] = second["published"]
        trace["status"] = "second_published"
    else:
        trace["status"] = "first_retained"
    return report
