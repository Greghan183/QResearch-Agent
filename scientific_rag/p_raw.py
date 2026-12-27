"""Opt-in P-Raw generation with sentence-level V0 verification."""

import json
import re

from jsonschema import ValidationError

from llm_client import ModelError
from qa_generation.admission import reference_reasons, resolve_ref, span_ref
from qa_generation.evidence_context import anchor_text
from .answer import ResponseError, citation, failure
from .answer_generator_v060 import CONTEXT, VERIFY_CAP, generation_request, request
from .comparison import SIDES, comparison_candidate, comparison_verification_request
from .evidence_first import (apply_verdict, candidate_claims, initial_result, public_evidence,
                             semantic_request, semantic_verdict, wire)
from .research_agent import _release_result

# These checks handle explicit, contrastive scope cues. Other scientific relations
# still require V0 to assess the exact source sentences and their conditions.
GROUP_SCOPE = {
    "nonabelian": re.compile(
        r"非阿贝尔群|\bnon[- ]?abelian groups?\b|\bgroup(?: [A-Z])? is non[- ]?abelian\b", re.I),
    "abelian": re.compile(
        r"(?<!非)阿贝尔群|\b(?<!non[- ])abelian groups?\b|\bgroup(?: [A-Z])? is abelian\b"
        r"|循环群|\bcyclic groups?\b", re.I),
}
SIDE_CUE = re.compile(r"第([一二12])篇|\bpaper\s+([AB])\b", re.I)
SMALL_SCALE = re.compile(r"小规模|\bsmall[- ]scale\b", re.I)
TOOL_QUESTION = re.compile(r"工具|软件|模拟器|\b(?:tool|software|simulator)\b", re.I)
SIMULATION_METHOD = re.compile(r"(?:\bsimulat\w*\b.{0,40}\busing\b|\b(?:using|with)\b.{0,60}\bsimulator\b)", re.I)
EXPLICIT_CITATION_TAIL = re.compile(
    r"[，,]\s*(?:证据来自|证据编号为|evidence:)\s*(E\d+(?:\s*[,，]\s*E\d+)*)\s*([。.]?)$", re.I)
BACK_REFERENCE = re.compile(
    r"^(?:we (?:show|prove|find) that )?(?:the (?:obtained|resulting|constructed)|these|those|such)\b", re.I)
OPEN_FORMULA = re.compile(r"(?:[=≤≥+−×/∑∏]|[=≤≥]\s*P)\s*$")
FORMULA_CONTINUATION = re.compile(r"^[a-z0-9(∑∏Σ].{0,80}[=≤≥]")
SEPARATE_EXPLANATION = re.compile(
    r"(?:分别|逐篇)(?:说明|描述|解释|介绍|概述|总结|列出|回答)|\b(?:separately|independently|paper by paper)\b", re.I)
NEGATED_COMPARISON = re.compile(
    r"(?:不要|无需|无须|不必|不需要|不要求|不用|避免)(?:进行)?(?:横向|直接|跨论文)?(?:比较|对比|排名)"
    r"|\b(?:do not|don't|without|no)\s+(?:(?:a|any|direct|cross[- ]paper)\s+)*"
    r"(?:compare|comparing|comparison|rank|ranking)\b", re.I)
CROSS_PAPER_COMPARISON = re.compile(
    r"比较|对比|对照|相比|相较|异同|共同点|相同点|不同点|区别|差异|差别|优劣|优于|劣于|排名"
    r"|更(?:好|差|优|高|低|快|慢|有效|可靠)|是否(?:相同|一致|等价|可比)|(?:有何|有什么)不同"
    r"|\b(?:compare|comparing|comparison|contrast|versus|vs|differ\w*|similarities|comparable"
    r"|same|better|outperform\w*|rank(?:ing)?)\b",
    re.I)


def sentence_registry(index, registry):
    """Keep chunks for generation and enumerate authoritative sentence spans once."""
    chunks, sentences, seen = [], {}, {}
    for entry in registry:
        refs = entry["repair"]["components"] if entry.get("repair") else entry["refs"]
        labels = []
        for ref, source in zip(refs, entry["sources"], strict=True):
            exact = resolve_ref(index, ref)
            location = citation(index, ref)
            if exact["text"] != ref["text"] or location != source:
                raise ResponseError("invalid_source_sentence", "Raw context differs from its frozen source")
            if reference_reasons(index, ref):
                continue
            identity = (location["span_id"], entry["math_status"])
            if identity not in seen:
                label = f"E{len(sentences) + 101}"
                seen[identity] = label
                sentences[label] = {
                    "citation_id": label, "text": anchor_text([ref]), "refs": [ref],
                    "sources": [location], "math_status": entry["math_status"], "repair": None,
                }
            label = seen[identity]
            labels.append(f"[{label}] {sentences[label]['text']}")
        if labels:
            chunks.append({**entry, "text": "\n".join(labels)})
    return chunks, sentences


def method_scopes(plan):
    """Locate explicitly requested small-scale tools on the stated comparison side."""
    sides = list(SIDE_CUE.finditer(plan.question))
    required = set()
    for i, side in enumerate(sides):
        end = sides[i + 1].start() if i + 1 < len(sides) else len(plan.question)
        question = plan.question[side.end():end]
        if SMALL_SCALE.search(question) and TOOL_QUESTION.search(question):
            second_side = (side[1] or side[2]).upper() in ("二", "2", "B")
            required.add(plan.versions[second_side])
    return required


def covers_method(entry):
    return bool(SMALL_SCALE.search(entry["text"]) and SIMULATION_METHOD.search(entry["text"]))


def insufficient_papers(plan, entries, method_required):
    ready = {entry["sources"][0]["version_id"] for entry in entries
             if entry["sources"][0]["version_id"] not in method_required or covers_method(entry)}
    return [version for version in plan.versions if version not in ready]


def asks_for_separate_explanations(question):
    return bool(SEPARATE_EXPLANATION.search(question) and
                not CROSS_PAPER_COMPARISON.search(NEGATED_COMPARISON.sub("", question)))


def group_scope(text):
    return {name for name, pattern in GROUP_SCOPE.items() if pattern.search(text)}


def claim_scope(question, claim):
    groups = group_scope(question)
    if len(groups) != 1:
        groups = group_scope(claim["text"])
    return groups


def check_claim_scope(question, claim, entries):
    groups = claim_scope(question, claim)
    if len(groups) == 1:
        for entry in entries:
            if group_scope(entry["text"]) != groups:
                raise ResponseError("source_object_mismatch",
                                    f"Claim {claim['unit']} cites a sentence outside its specified group")


def adjoining(index, sentence, candidates, *, preceding):
    source = sentence["sources"][0]
    record = index.evidence[source["evidence_id"]]
    if record["evidence_scope"] != "pdf_text":
        return None
    matches = []
    for other in candidates:
        location = other["sources"][0]
        if (location["evidence_id"] != source["evidence_id"]
                or other["math_status"] != sentence["math_status"]):
            continue
        left, right = (location, source) if preceding else (source, location)
        gap = record["text"][left["char_end"]:right["char_start"]]
        # PDF extraction can insert a blank line inside a displayed equation.
        # Prose back-references still require the same paragraph.
        if (0 <= right["char_start"] - left["char_end"] <= 8 and not gap.strip()
                and (not preceding or not re.search(r"\n[ \t]*\n", gap))):
            matches.append(other)
    return matches[0] if len(matches) == 1 else None


def verification_span(index, sentence, sentences, groups):
    """Extend only over exact adjacent source text already present in the prompt."""
    text = sentence["text"]
    preceding = len(groups) == 1 and not group_scope(text) and bool(BACK_REFERENCE.match(text))
    if not preceding and not OPEN_FORMULA.search(text):
        return sentence
    neighbor = adjoining(index, sentence, sentences.values(), preceding=preceding)
    if neighbor is None or (preceding and group_scope(neighbor["text"]) != groups):
        return sentence
    if not preceding and not FORMULA_CONTINUATION.match(neighbor["text"]):
        return sentence
    left, right = (neighbor, sentence) if preceding else (sentence, neighbor)
    start, end = left["sources"][0], right["sources"][0]
    record = index.evidence[start["evidence_id"]]
    ref = span_ref(index.make_ref(record, start["char_start"], end["char_end"]))
    if reference_reasons(index, ref):
        return sentence
    return {**sentence, "text": anchor_text([ref]), "refs": [ref], "sources": [citation(index, ref)],
            "components": [start, end]}


def scoped_comparison_candidate(draft, sentences, versions):
    """Pass grounded source-language conditions through to V0 without adding them to the answer."""
    source_conditions = {}
    rows = []
    for unit, original in enumerate(draft["claims"], 1):
        row = dict(original)
        condition = row["condition"].strip()
        if condition and condition not in row["text"]:
            value = " ".join(condition.split()).casefold()
            if any(value in " ".join(sentences[label]["text"].split()).casefold() for label in row["evidence"]):
                source_conditions[unit] = condition
                row["condition"] = ""
        rows.append(row)
    claims, links = comparison_candidate({**draft, "claims": rows}, sentences.values(), versions)
    for claim in claims:
        if claim["unit"] in source_conditions:
            claim["source_condition"] = source_conditions[claim["unit"]]
    return claims, links


def candidate_draft(draft, sentences):
    rows = []
    for original in draft["claims"]:
        row = dict(original)
        suffix = EXPLICIT_CITATION_TAIL.search(row["text"])
        if suffix:
            cited = re.findall(r"E\d+", suffix[1], re.I)
            if cited != row["evidence"] or any(label not in sentences for label in cited):
                raise ResponseError("invalid_candidate_claim", "Trailing citation differs from structured evidence")
            row["text"] = row["text"][:suffix.start()] + suffix[2]
        rows.append(row)
    return {**draft, "claims": rows}


def run(index, plan, registry, count, client, *, context=CONTEXT):
    """Run the optional arm with numbered original sentences and the existing V0 gate."""
    result = initial_result("C")
    result.update(evidence_registry=[], evidence_mode="p_raw", evidence_expansions={})
    comparison = len(plan.versions) == 2
    required = method_scopes(plan) if comparison else set()
    scope = plan.versions
    stage = "generation"
    try:
        chunks, sentences = sentence_registry(index, registry)
        if not scope:
            scope = tuple(dict.fromkeys(e["sources"][0]["version_id"] for e in sentences.values()))
        if not chunks:
            result["reason"] = "no_admissible_evidence"
            return result, _release_result(result, scope)
        if comparison:
            missing = insufficient_papers(plan, sentences.values(), required)
            if missing:
                result.update(reason="comparison_evidence_incomplete", missing_evidence_papers=missing)
                return result, {**_release_result(result, scope), "missing_evidence_papers": missing}
        messages, schema = generation_request(plan, chunks, protocol="legacy")
        schema["properties"]["claims"]["items"]["properties"]["evidence"]["items"] = {"enum": list(sentences)}
        messages[0]["content"] += (
            "\n保留整块上下文理解问题。evidence 只填正文方括号里的原句编号。"
            "每项写明科学对象和适用条件，只引用描述同一对象的原句。不得把编号写进 text。"
        )
        if comparison:
            messages[0]["content"] += (
                "先为每篇选直接支持所问内容的原句，再写两侧；缺任一侧时返回空 claims 和 links。"
                "condition 从同条论断的正文原样复制，语言与论断一致。"
            )
        original = request(client, count, messages, schema, result["calls"], "generate", plan.output_tokens, context)
        if not original["claims"]:
            result["reason"] = "insufficient_evidence_candidate"
            return result, _release_result(result, scope)
        if comparison:
            drafts = {row["paper"] for row in original["claims"]}
            missing = [version for side, version in zip(SIDES, scope, strict=True) if side not in drafts]
            if missing:
                result.update(reason="missing_candidate_paper_coverage", missing_evidence_papers=missing)
                return result, {**_release_result(result, scope), "missing_evidence_papers": missing}
        draft = candidate_draft(original, sentences)
        claims, links = (scoped_comparison_candidate(draft, sentences, scope) if comparison else
                         (candidate_claims(draft, sentences.values()), []))
        verification_sentences = {}
        for claim in claims:
            bound = [sentences[label] for label in claim["evidence"]]
            versions = {entry["sources"][0]["version_id"] for entry in bound}
            if len(versions) != 1 or not versions <= set(scope) or (
                    comparison and versions != {claim["paper_version"]}):
                raise ResponseError("paper_attribution_conflict", "Claim cites another version or comparison side")
            groups = claim_scope(plan.question, claim)
            for label in claim["evidence"]:
                sentence = sentences[label]
                span = verification_span(index, sentence, sentences, groups)
                previous = verification_sentences.setdefault(label, span)
                if previous != span:
                    raise ResponseError("ambiguous_verification_span", "A reused citation requires different object scope")
                if span is not sentence:
                    result["evidence_expansions"][label] = span["components"]
            check_claim_scope(plan.question, claim, [verification_sentences[label] for label in claim["evidence"]])
        ids = dict.fromkeys(label for claim in claims for label in claim["evidence"])
        selected = [verification_sentences[label] for label in ids]
        if comparison:
            missing = insufficient_papers(plan, selected, required)
            if missing:
                result.update(reason="comparison_evidence_incomplete", missing_evidence_papers=missing)
                return result, {**_release_result(result, scope), "missing_evidence_papers": missing}
            result["comparison"] = {"dimensions": list(plan.dimensions), "links": links}
        result.update(evidence_registry=[public_evidence(entry) for entry in selected],
                      candidate={"claims": claims, "verification_status": "unverified", "citations": [
                          {"citation_id": entry["citation_id"], "sources": entry["sources"]} for entry in selected]})
        stage = "verification"
        prompt, schema = (comparison_verification_request(plan.question, claims, selected, links)
                          if comparison else semantic_request(plan.question, claims, selected))
        prompt[0]["content"] += (
            "\n只按该论断绑定的原句或连续原文投票。先核对题面对象、论断对象、原句对象和所述关系一致。"
            "对象错置标 conflict，指代无法从已绑定原句消解标 uncertain，其他槽不能补证。"
        )
        source_condition_units = {claim["unit"] for claim in claims if "source_condition" in claim}
        if source_condition_units:
            prompt[0]["content"] += (
                "\nsource_condition 是来自该论断所引原文的条件。核对论断正文是否保留它的科学含义，"
                "术语可跨语言对应。缺少时标 missing，含义不确定时标 uncertain，不能标 not_applicable。"
            )
        vote = request(client, count, prompt, schema, result["calls"], "verify", VERIFY_CAP, context)
        if source_condition_units:
            vote = {**vote, "claims": [
                {**row, "condition": "uncertain"}
                if row["unit"] in source_condition_units and row["condition"] == "not_applicable" else row
                for row in vote["claims"]
            ]}
        verdict = semantic_verdict(index, plan.question, claims, selected, vote)
        if comparison:
            decisions = vote.get("links", [])
            if sorted(row["id"] for row in decisions) != sorted(row["id"] for row in links):
                raise ResponseError("comparison_verifier_coverage_error", "The verifier did not vote once per link")
            result["comparison"]["link_verification"] = decisions
            if any(not row["supported"] for row in decisions):
                result.update(reason="comparison_link_verification_failed", verification=verdict)
                return result, _release_result(result, scope)
        result = apply_verdict(result, verdict)
    except (ResponseError, ModelError, ValidationError, ValueError, KeyError, TypeError) as exc:
        result = failure(result, exc, stage=stage)
    public = _release_result(result, scope, require_all_papers=bool(plan.versions))
    if (comparison and result["status"] == "answer" and not result["comparison"]["links"]
            and public["status"] == "partial" and public["reason"] == "comparison_evidence_incomplete"
            and not public["sources_without_final_citation"] and asks_for_separate_explanations(plan.question)):
        public.update(status="answer", reason=None)
        public["comparison"]["link_required"] = False
    if result.get("verification", {}).get("reasons"):
        public["verification_reasons"] = result["verification"]["reasons"]
    return result, public
