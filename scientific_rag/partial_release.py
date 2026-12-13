"""Prepare a blocked Web answer for a separately authorized subset verification."""

from jsonschema import ValidationError

from ingestion.parsers.schema import fingerprint
from .answer import CONTEXT, ResponseError, parse_completed_response, verification_budget
from .claims import claim_units
from .evidence_first import apply_verdict, evidence_registry, initial_result, public_evidence, semantic_request, semantic_verdict
from .research_agent import release_result
from .question_contract import describe_refusal, from_assembly
from .verification import independent_subset


def claim_issues(claims, verification, guard_flags=(), error=None):
    evidence = {claim["unit"]: claim["evidence"] for claim in claims}
    failed = [(row["unit"], row["reason"]) for row in guard_flags]
    for row in verification.get("claims", []):
        if row["support_status"] != "supported":
            failed.extend((row["unit"], reason) for reason in row["reason_codes"])
    failed.extend((row["unit"], "CONDITIONS_UNCONFIRMED")
                  for row in verification.get("condition_checks", []) if not row["ok"])
    if error and error.get("unit") in evidence and error.get("reason"):
        failed.append((error["unit"], error["reason"]))
    return [{"unit": unit, "reason": reason, "evidence": evidence.get(unit, [])}
            for unit, reason in dict.fromkeys(failed)]


def prepare_partial_release(assembled, research, versions, *, snapshot, run_id):
    """Return a pending request when scope checks exclude an independently readable subset."""
    publication = research["published"]
    raw = research["raw_gate"]
    claims = (raw.get("candidate") or {}).get("claims", [])
    flags = publication.get("guard_flags", [])
    verification = raw.get("verification", {})
    issues = claim_issues(claims, verification, flags, raw.get("error"))
    prepared = {key: value for key, value in research.items() if key != "subset_recheck"}
    prepared["published"] = {**publication, "claim_issues": issues}
    if verification.get("reasons") and publication["status"] not in {"answer", "partial"}:
        prepared["published"]["verification_reasons"] = verification["reasons"]
    if (publication.get("reason") != "scientific_scope_review_required"
            or raw.get("layer") != "C" or raw.get("status") not in {"answer", "partial"}
            or raw.get("verification_status") != "model_verified" or verification.get("status") != "admitted"):
        return prepared

    contract = from_assembly(assembled)
    if (verification.get("protocol_version") == 3) != (contract is not None):
        return prepared
    rejected = {flag["unit"] for flag in flags}
    retained = [claim for claim in claims if claim["unit"] not in rejected]
    unit_ids = {claim["unit"] for claim in retained}
    units = claim_units("\n".join(claim["text"] for claim in claims))
    if [unit["unit"] for unit in units] != [claim["unit"] for claim in claims] or not independent_subset(units, unit_ids):
        return prepared

    registry = {entry["citation_id"]: entry for entry in raw["evidence_registry"]}
    evidence_ids = list(dict.fromkeys(cid for claim in retained for cid in claim["evidence"]))
    messages, schema = semantic_request(assembled["question"], retained, [registry[cid] for cid in evidence_ids],
                                        subset=True, contract=contract)
    request = {"messages": messages, "schema": schema,
               "options": {"seed": 30, "context": CONTEXT, "output_tokens": verification_budget(len(retained))},
               "snapshot": snapshot, "source_run": run_id, "allowed_versions": list(versions)}
    request["id"] = fingerprint([request, claims, flags, [registry[cid] for cid in evidence_ids]])
    prepared["subset_recheck"] = {"status": "pending", "required_model_requests": 1,
                                  "units": sorted(unit_ids), "excluded_units": sorted(rejected), "request": request}
    prepared["published"] = {**prepared["published"], "status": "pending_subset_verification", "answer": "",
                             "reason": "subset_verification_required", "verification_status": "pending"}
    return prepared


def complete_partial_release(assembled, tools, research, versions, receipt, *, run_id, require_all_papers=True):
    """Apply a trusted follow-up receipt to the frozen subset without making a model request.

    The caller obtains the receipt under a separate authorization and ledger. This
    function accepts only the response to the exact prepared request; the normal
    generation/verification path never calls it or sends the prepared request.
    """
    raw = research["raw_gate"]
    publication = release_result(raw, versions, require_all_papers=require_all_papers)
    result = prepare_partial_release(assembled, {**research, "published": publication}, versions,
                                     snapshot=tools.index.snapshot, run_id=run_id)
    plan = result.get("subset_recheck")
    if not plan or result["published"]["status"] != "pending_subset_verification":
        return result

    request = plan["request"]
    status, reason = "failed", "subset_receipt_mismatch"
    new_issues = []
    if receipt.get("request_id") == request["id"]:
        plan["receipt"] = receipt
        reason = "subset_evidence_changed"
        try:
            contract = from_assembly(assembled)
            registry, skipped = evidence_registry(tools.index, assembled["question"], assembled["packed_hits"],
                                                  tools.count, contract=contract)
            if ([public_evidence(item) for item in registry] != raw["evidence_registry"]
                    or skipped != raw["registry_skipped"] or assembled["registry"] != raw["evidence_registry"]):
                raise ValueError("Subset evidence differs from the original registry")
            claims = [claim for claim in raw["candidate"]["claims"] if claim["unit"] in plan["units"]]
            evidence_ids = list(dict.fromkeys(cid for claim in claims for cid in claim["evidence"]))
            indexed = {item["citation_id"]: item for item in registry}
            selected = [indexed[cid] for cid in evidence_ids]

            reason = "subset_response_invalid"
            parsed = parse_completed_response(receipt["response"], request["schema"], request["options"]["output_tokens"])
            verdict = semantic_verdict(tools.index, assembled["question"], claims, selected, parsed, contract=contract)
            plan["verification"] = verdict
            new_issues = claim_issues(claims, verdict)
            candidate = {"claims": claims, "citations": [
                {"citation_id": item["citation_id"], "sources": item["sources"]} for item in selected]}
            subset_result = {**initial_result("C"), "evidence_registry": raw["evidence_registry"], "candidate": candidate}
            if "comparison" in raw:
                # The existing subset verifier approves independent claims. Pair relations need separate re-verification.
                subset_result["comparison"] = {"dimensions": raw["comparison"]["dimensions"], "links": []}
            screened = describe_refusal(apply_verdict(subset_result, verdict), contract)
            reason = screened.get("reason") or "subset_verification_failed"
            if screened["status"] in {"answer", "partial"}:
                checked = release_result(screened, versions, require_all_papers=require_all_papers)
                if checked["status"] in {"answer", "partial"}:
                    status = "passed"
                    result["published"] = {**checked, "status": "partial", "reason": "subset_reverified",
                                            "guard_flags": publication["guard_flags"],
                                            "claim_issues": result["published"]["claim_issues"]}
                else:
                    reason = checked["reason"]
                    new_issues = claim_issues(claims, verdict, checked["guard_flags"])
        except ResponseError as exc:
            plan["error_code"] = exc.code
        except (KeyError, TypeError, ValueError, ValidationError, AttributeError):
            pass
    if status == "failed":
        result["published"] = {**result["published"], "status": "refused", "reason": reason, "answer": "",
                                "verification_status": "unverified", "citations": [],
                                "claim_issues": result["published"]["claim_issues"] + new_issues,
                                "verification_reasons": plan.get("verification", {}).get("reasons", [])}
        describe_refusal(result["published"], from_assembly(assembled))
    plan.update(status=status, required_model_requests=0)
    return result
