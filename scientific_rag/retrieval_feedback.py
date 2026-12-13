"""One evidence feedback pass with independent publication checks."""

from contextlib import nullcontext


def followup(research, question):
    raw, published = research["raw_gate"], research["published"]
    reason = published.get("reason")
    verification = raw.get("verification", {})
    if raw.get("error") or published["status"] == "answer":
        return None
    if any(item.get("state") == "missing" for item in verification.get("condition_checks", [])):
        return ("missing_conditions", f"{question}\ntheorem hypotheses assumptions applicability conditions")
    if any(item.get("relation") == "conflict" for item in verification.get("claims", [])) or published.get("guard_flags"):
        return ("conflicting_evidence", f"{question}\nassumptions regimes limitations applicability")
    if reason in {"citation_verification_failed", "scientific_conditions_review_required"}:
        rejected = {vote["unit"] for vote in verification.get("claims", [])
                    if vote.get("support_status") != "supported"}
        focus = next((item["text"] for item in (raw.get("candidate") or {}).get("claims", [])
                      if item["unit"] in rejected), "")
        return ("unsupported_claim", f"{question}\n{focus}" if focus else question)
    if reason in {"insufficient_answer_coverage", "question_contract_review_required"}:
        return ("low_question_coverage", question)
    if published["status"] in {"refused", "partial"}:
        return ("insufficient_evidence", f"{question}\nmethod protocol supporting evidence")
    return None


def new_evidence(before, after):
    def locations(assembled):
        return {(source["pdf_sha256"], source["page_number"], source["char_start"], source["char_end"])
                for entry in assembled["registry"] for source in entry["sources"]}

    covered = locations(before)
    return any(not any(h == old_h and p == old_p and left >= old_left and right <= old_right
                       for old_h, old_p, old_left, old_right in covered)
               for h, p, left, right in locations(after))


def run_feedback(tools, initial, research, model, invoke, *, version=None, retrieval_lock=None):
    decision = followup(research, initial["question"])
    if decision is None:
        return initial, research, {"status": "not_needed"}
    category, query = decision
    trace = {"category": category, "query": query, "first": research}
    try:
        with retrieval_lock if retrieval_lock is not None else nullcontext():
            candidate = tools.retrieve_evidence(initial["question"], version, feedback_query=query, broaden=True)
    except (OSError, ValueError, RuntimeError) as exc:
        return initial, research, {**trace, "status": "retrieval_error", "error": str(exc)}
    if not new_evidence(initial, candidate):
        return initial, research, {**trace, "status": "no_new_evidence"}
    versions = [version] if version else list(dict.fromkeys(hit["version_id"] for hit in candidate["hits"]))
    try:
        second = invoke(candidate, tools, model.next_round(), versions, require_all_papers=version is not None)
    except (OSError, ValueError, RuntimeError) as exc:
        return initial, research, {**trace, "status": "second_error", "error": str(exc)}
    trace.update(second=second, first_registry=initial["registry"], second_registry=candidate["registry"])
    first_status, second_status = research["published"]["status"], second["published"]["status"]
    if second_status == "answer" or (second_status == "partial" and first_status != "partial"):
        return candidate, second, {**trace, "status": "second_published"}
    return initial, research, {**trace, "status": "first_retained"}
