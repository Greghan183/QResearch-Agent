"""Structure a two-paper answer without changing Evidence-First C admission."""

import json

from jsonschema import ValidationError

from llm_client import ModelError
from qa_generation.quality import object_schema
from .answer import ResponseError, call_model, failure, verification_budget
from .evidence_first import (
    GENERATION, MAX_CLAIMS, apply_verdict, candidate_claims, evidence_fields, evidence_registry,
    generation_schema, initial_result, public_evidence, semantic_request, semantic_verdict, wire,
)

SIDES = ("A", "B")
BASIS = ("noise_model", "setup", "metric")
EXPERIMENT_DIMENSIONS = {"noise_model", "setup", "results"}
MAX_LINKS = 2


def comparison_request(question, registry, versions, dimensions):
    """Use stable side labels and the original Registry identifiers in one generation request."""
    papers = dict(zip(SIDES, versions, strict=True))
    side_by_version = {version: side for side, version in papers.items()}
    evidence = evidence_fields(registry)
    for entry in registry:
        version, = {source["version_id"] for source in entry["sources"]}
        evidence[entry["citation_id"]]["paper"] = side_by_version[version]
    prompt = wire(GENERATION + (
        "\n每条论断标出 paper 和 dimension，只引该论文的证据。必要条件写在同一个科学句子中，"
        "condition 原样复制句内条件，无附加条件填空字符串。缺证省略，不填猜测。"
        "共同点或差异用 links 配对同维度的 A、B 论断，编号从 1 起。不得跨论文排名。"
    ), {"question": question, "papers": papers, "evidence": evidence})
    claim = generation_schema(registry)["properties"]["claims"]["items"]
    fields = {**claim["properties"], "paper": {"enum": list(SIDES)}, "dimension": {"enum": list(dimensions)},
              "condition": {"type": "string", "maxLength": 160}}
    unit = {"type": "integer", "minimum": 1, "maximum": MAX_CLAIMS}
    schema = object_schema({
        "claims": {"type": "array", "maxItems": MAX_CLAIMS, "items": object_schema(fields)},
        "links": {"type": "array", "maxItems": MAX_LINKS,
                  "items": object_schema({"kind": {"enum": ["common", "difference"]}, "a": unit, "b": unit})},
    })
    return prompt, schema


def comparison_candidate(draft, registry, versions):
    by_side = dict(zip(SIDES, versions, strict=True))
    claims = candidate_claims(draft, registry)
    for claim, row in zip(claims, draft["claims"], strict=True):
        condition = row["condition"].strip()
        if condition and condition not in claim["text"]:
            raise ResponseError("comparison_condition_not_in_claim", "Condition must be part of the verified statement")
        claim.update(paper_version=by_side[row["paper"]], dimension=row["dimension"], condition=condition)

    by_unit = {claim["unit"]: claim for claim in claims}
    links, seen = [], set()
    for link in draft["links"]:
        pair = link["a"], link["b"]
        left, right = (by_unit.get(unit) for unit in pair)
        if (not left or not right or [left["paper_version"], right["paper_version"]] != list(versions)
                or left["dimension"] != right["dimension"] or pair in seen):
            raise ResponseError("invalid_comparison_link", "Each comparison link must bind distinct papers in the same dimension")
        seen.add(pair)
        links.append({**link, "id": len(links) + 1})
    return claims, links


def comparison_verification_request(question, claims, selected, links):
    prompt, schema = semantic_request(question, claims, selected)
    instructions = ("\n逐条确认论断维度、论文和条件，维度错配用 support=scope。每条论断只凭自身论文原文核验。"
                    "逐项判定 links 所述共同点或差异是否由两侧证据共同支持。"
                    "basis 的噪声模型、实验设置和指标必须两侧明示且同口径才填 matched。"
                    "有明确不同填 different，其余填 unknown。不给排名。coverage 仅统计可核验内容。")
    body = json.loads(prompt[1]["content"])
    if links:
        body["links"] = links
        schema = object_schema({**schema["properties"], "links": {
            "type": "array", "minItems": len(links), "maxItems": len(links),
            "items": object_schema({"id": {"enum": [link["id"] for link in links]}, "supported": {"type": "boolean"},
                                    "basis": object_schema({key: {"enum": ["matched", "different", "unknown"]}
                                                            for key in BASIS})}),
        }})
    return wire(prompt[0]["content"] + instructions, body), schema


def run_comparison(index, question, hits, count, client, versions, dimensions):
    result = initial_result("C")
    result["comparison"] = {"dimensions": list(dimensions), "links": []}
    try:
        registry, skipped = evidence_registry(index, question, hits, count)
        result.update(evidence_registry=[public_evidence(item) for item in registry], registry_skipped=skipped,
                      retained_chunks=list(dict.fromkeys(item["chunk_id"] for item in registry)))
        if not registry:
            return {**result, "reason": "no_admissible_evidence"}
        prompt, schema = comparison_request(question, registry, versions, dimensions)
        draft = call_model(client, count, prompt, schema, result["calls"], "generate")
        from . import delivery_v059
        from . import candidate_v510
        if candidate_v510.enabled():
            draft = candidate_v510.normalize(question, draft, registry, schema, result, versions)
        elif delivery_v059.enabled():
            draft = delivery_v059.normalize(question, draft, registry, schema, result, versions)
        claims, links = comparison_candidate(draft, registry, versions)
        result["comparison"]["links"] = links
        used = list(dict.fromkeys(cid for claim in claims for cid in claim["evidence"]))
        by_id = {item["citation_id"]: item for item in registry}
        selected = [by_id[cid] for cid in used]
        result["candidate"] = {"claims": claims, "verification_status": "unverified", "citations": [
            {"citation_id": item["citation_id"], "sources": item["sources"]} for item in selected]}
        if not claims:
            return {**result, "reason": "insufficient_evidence_candidate"}
        prompt, schema = comparison_verification_request(question, claims, selected, links)
        parsed = call_model(client, count, prompt, schema, result["calls"], "verify",
                            output_budget=verification_budget(len(claims) + len(links)))
        verdict = semantic_verdict(index, question, claims, selected, parsed)
        votes = {vote["id"]: vote for vote in parsed.get("links", [])}
        if votes.keys() != {link["id"] for link in links}:
            raise ResponseError("comparison_verifier_coverage_error", "Verifier omitted or duplicated a comparison link")
        result["comparison"]["link_verification"] = list(votes.values())
        rejected = [link_id for link_id, vote in votes.items() if not vote["supported"]]
        if rejected and verdict["coverage"] == "complete":
            return {**result, "reason": "comparison_link_verification_failed", "verification": verdict}
    except (ModelError, ValidationError, ValueError, KeyError, TypeError) as exc:
        return failure(result, exc)
    return apply_verdict(result, verdict)


def published_comparison(result, versions):
    """Project scientific content only after the original release gate has approved its claims."""
    spec = result["comparison"]
    claims = {claim["unit"]: claim for claim in result["candidate"]["claims"]}
    papers = []
    for version in versions:
        scoped = [claim for claim in claims.values() if claim["paper_version"] == version]
        papers.append({"version_id": version, "claims": scoped, "insufficient_dimensions": [
            dimension for dimension in spec["dimensions"] if not any(row["dimension"] == dimension for row in scoped)]})

    votes = {vote["id"]: vote for vote in spec.get("link_verification", [])}
    links, unmatched, matched = [], [], []
    for link in spec["links"]:
        vote = votes.get(link["id"])
        if not vote or not vote["supported"] or link["a"] not in claims or link["b"] not in claims:
            continue
        left, right = claims[link["a"]], claims[link["b"]]
        basis = vote["basis"] if left["dimension"] in EXPERIMENT_DIMENSIONS else dict.fromkeys(BASIS, "unknown")
        links.append({"id": link["id"], "kind": link["kind"], "a": left, "b": right, "basis": basis})
        if "different" in basis.values():
            unmatched.append(link["id"])
        elif all(value == "matched" for value in basis.values()):
            matched.append(link["id"])
    return {"papers": papers, "links": links, "comparability": {
        "status": "different_basis" if unmatched else "matched_pairs" if matched else "not_established",
        "matched_links": matched, "different_links": unmatched,
    }}
