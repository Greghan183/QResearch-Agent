"""Shared, versioned QA evidence and answer-scope admission checks."""

from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
import re
import unicodedata

from ingestion.parsers.schema import fingerprint
from .evidence_context import EvidenceIndex, heading_type, clean, span_segments
from .quality import canonical, numbers

POLICY = "qresearch-qa-admission-0.2.9.1"
BIB_ENTRY = re.compile(r"(?m)^[ \t]*\[(\d+)]\s+(?=[A-ZÀ-Ö])")
PUBLICATION = re.compile(r"(?:\b(?:physical review|phys\.\s*(?:rev|lett)|PRX Quantum|IEEE Transactions|"
                         r"journal of|university press|Springer|Proceedings of|arXiv:\d|doi\.org)\b|"
                         r"\b\d+\s*\(\d+\)\s*:\s*\d+|\b(?:19|20)\d\d[.)]\s*$)", re.I | re.M)
FUNDING = re.compile(r"\b(?:the authors? (?:would like to )?thank|acknowledge[s]? (?:the|support|funding)|"
                     r"(?:this|the present) (?:work|study|research) (?:was|is) (?:also )?(?:supported|funded)|"
                     r"grant\s*(?:no[.]?\s*)?[-A-Z]*\d{5,}|(?:national science|research council|scholars) (?:foundation|program))\b",re.I)
META_HEADING = re.compile(r"(?im)^[ \t]*(?:(?:[IVX]+|\d+)[.)]?\s+)?"
                          r"(references|bibliography|acknowledg(?:e)?ments?|funding(?: information)?|"
                          r"author contributions?|(?:table of )?contents)\s*(?:[.:](?=\s|$)|(?=\r?$))")
BODY_HEADING = re.compile(r"(?im)^[ \t]*(?:appendix\b|supplemental (?:material|information)\b|"
                          r"(?:[IVX]+|\d+)\.\s+(?:methods|results|discussion|conclusions|introduction)\b)")
TABLE_HEAD = re.compile(r"(?im)^\s*(?:table\s+[IVX\d]+[.:]|.{2,60}\((?:MHz|GHz|µs|μs|ns|mK|%)\)\s*$)")
UNIT_RUNS = re.compile(r"[-−]?\d+\.\d+")
TRAILING = re.compile(r"(?:\b(?:i\.e|e\.g|such as|because|including|rather than|which)|[-–—,;])\s*[.:]?\s*$",re.I)
MATH = re.compile(r"[∑∫∈⊆⊂≥≤εϵδρσ⟨⟩⁻]|\\(?:frac|sqrt|[($\[])|"
                  r"(?<!\w)(?:2n|O\s*\(|[a-z]_[a-z0-9]|[a-z]\s*=\s*[a-z\d])\b|"
                  r"样本复杂度|渐近复杂度|(?:定理|引理)\s*\d",re.I)
CRYPTO_EN = re.compile(r"\bobfuscat\w+|\badversar\w+|\bleakage (?:resilien\w+|function)\b|\bAC0\b",re.I)
CRYPTO_ZH = re.compile(r"程序混淆|对手|泄露函数|抗泄露|密码学|\bAC0\b",re.I)
PHYSICAL_LEAK = re.compile(r"(?:qubit|population|computational subspace)\W{0,12}leakage|leakage removal|"
                           r"泄漏.{0,8}(?:量子比特|计算子空间)|量子比特.{0,8}泄漏",re.I)
ANSWER_BREAK = re.compile(r"[，。；；！？\n;]+|(?=(?:且|并且|并)(?:无需|不需要|随机|采用|使用|通过|满足|保证|消除|将|执行))")
# A small bilingual terminology check catches mismatched exact anchors. Missing mappings
# stay within the semantic verifier's remit, and are not evidence of support.
CONCEPTS = (
    (r"无需后处理|不需要后处理|无后处理",r"\b(?:no|without|does not require)\b.{0,22}\bpost[- ]processing\b"),
    (r"按层索引|按层.{0,5}更新|分层更新",r"(?:updates?.{0,35}indexed into layers|indexed into layers|update.{0,18}in layers)"),
    (r"随机化.{0,12}(?:更新|顺序)|更新顺序随机",r"randomiz\w+.{0,25}(?:order|sequence).{0,30}updates?"),
    (r"校验方程|综合征方程",r"(?:syndrome|parity[ -]check) equations"),
    (r"线性方程组",r"system of linear equations|linear system"),
    (r"信噪比|(?<![A-Za-z])SNR(?![A-Za-z])",r"\bSNR\b|signal.to.noise ratio"),
    (r"小于\s*1|低于\s*1",r"(?:smaller|less|below)\s+(?:than\s+)?1\b|<\s*1\b"),
    (r"不依赖动态门|无需动态门",r"\b(?:without|no|does not rely on)\b.{0,30}(?:dynamic|active|time.dependent).{0,10}gates?"),
    (r"量子过程层析|门集层析",r"quantum process tomography|gate set tomography"),
    (r"随机基准测试|串扰检测",r"randomized benchmarking|crosstalk detection"),
)
UNIT_PATTERN = re.compile(
    r"(?<![\d.])([-−]?\d+(?:\.\d+)?)\s*[- ]?\s*"
    r"(GHz|MHz|kHz|Hz|milliseconds?|microseconds?|nanoseconds?|ms|[μµ]s|ns|dB|%|bits?|位|毫秒|微秒|纳秒|赫兹)(?![A-Za-z])",re.I)
UNIT_ALIASES = {"bit":"bit","bits":"bit","位":"bit","millisecond":"ms","milliseconds":"ms","毫秒":"ms",
                "microsecond":"μs","microseconds":"μs","微秒":"μs","µs":"μs",
                "nanosecond":"ns","nanoseconds":"ns","纳秒":"ns","赫兹":"hz"}
MARGIN_LIKE = re.compile(r"^(?:\d+|arXiv:\S+.*|[\w.+-]+@[\w.-]+\.\w+|(?:submitted|preprint|draft version)\b.*)$",re.I)


@lru_cache(maxsize=8192)
def non_body_spans(text):
    """Find local non-body ranges. Inline citation numbers in prose remain ordinary text."""
    headings = list(META_HEADING.finditer(text))
    starts = [m.start() for m in headings]+[m.start() for m in BODY_HEADING.finditer(text)]+[len(text)]
    result = [(m.start(),min(s for s in starts if s>m.start()),heading_type(m[1])) for m in headings]
    entries = list(BIB_ENTRY.finditer(text))
    for i,entry in enumerate(entries):
        later = [x for x in (entries[i+1].start() if i+1<len(entries) else len(text), *starts)
                 if x>entry.start()]
        end = min(later)
        if PUBLICATION.search(text[entry.start():end]):
            result.append((entry.start(),end,"REFERENCE_POLLUTION"))
    for part in re.finditer(r"(?s)\S.*?(?=\n\s*\n|\Z)",text):
        snippet = clean(part[0])
        if FUNDING.search(snippet):
            # A funding continuation can be interleaved with another column. Mark the
            # matching sentence rather than ruling out the whole extracted paragraph.
            for left,right in span_segments(part[0]):
                if FUNDING.search(clean(part[0][left:right])):
                    result.append((part.start()+left,part.start()+right,"ACKNOWLEDGEMENT_POLLUTION"))
    tables=list(TABLE_HEAD.finditer(text))
    for i,table in enumerate(tables):
        limit=min(len(text), table.start()+240, tables[i+1].start() if i+1<len(tables) else len(text))
        if len(UNIT_RUNS.findall(text[table.start():limit]))>=4:
            result.append((table.start(),limit,"TABLE_STRUCTURE_LOSS"))
    return tuple(result)


def visible(value):
    return unicodedata.normalize("NFKC",clean(value))


def region_reasons(text, start, end, title=""):
    excerpt=text[start:end]
    norm=visible(excerpt)
    reasons={kind for left,right,kind in non_body_spans(text) if kind and left<end and start<right}
    if FUNDING.search(norm):
        reasons.add("ACKNOWLEDGEMENT_POLLUTION")
    if PUBLICATION.search(norm) and (len(norm.split())<=18 or
            re.search(r"\b\d+\s*\(\d+\)\s*:\s*\d+|,\s*(?:19|20)\d\d[.)]?$",norm)):
        reasons.add("REFERENCE_POLLUTION")
    if MARGIN_LIKE.fullmatch(norm) or title and canonical(title)==canonical(norm):
        reasons.add("PAGE_MARGIN")
    if len(UNIT_RUNS.findall(norm))>=5 and re.search(r"\b(?:MHz|GHz|μs|µs|ns|mK)\b",norm,re.I):
        reasons.add("TABLE_STRUCTURE_LOSS")
    if re.search(r"\.{3,}\s*\d+(?:\s|$)",norm) or len(re.findall(r"(?m)^[A-Z]\.\s+.{4,100}\s+\d+\s*$",excerpt))>=2:
        reasons.add("TOC_POLLUTION")
    return reasons


def resolve_ref(index, ref):
    if ref.get("parent_evidence_id"):
        source={**ref,"evidence_id":ref["parent_evidence_id"]}
        exact=index.resolve(source)
        if ref["evidence_id"]!=span_ref(exact)["evidence_id"]:
            raise ValueError("Invalid derived span identity")
        return exact
    return index.resolve(ref)


def span_ref(exact):
    digest=fingerprint([exact["evidence_id"],exact["artifact_sha256"],exact["page_number"],
                        exact["char_start"],exact["char_end"],exact["content_hash"]])
    return {**exact,"parent_evidence_id":exact["evidence_id"],"evidence_id":"evspan-"+digest}


def reference_reasons(index, ref):
    try:
        exact=resolve_ref(index,ref)
        if ("text" in ref and ref["text"]!=exact["text"]) or ("exact_quote" in ref and ref["exact_quote"]!=exact["text"]):
            return {"QUOTE_TEXT_MISMATCH"}
        record=index.evidence[exact["evidence_id"]]
        start,end=exact["char_start"],exact["char_end"]
        title=index.works[exact["work_id"]].get("title","")
        return region_reasons(record["raw_latex"] if record["evidence_scope"]=="verified_equation" else record["text"],start,end,title)
    except (KeyError,TypeError,ValueError):
        return {"EVIDENCE_PROVENANCE_MISMATCH"}


def admission_preflight(index, qa, refs):
    reasons=set()
    if not refs:
        return {"EVIDENCE_MISSING"}
    for ref in refs:
        reasons.update(reference_reasons(index,ref))
    question=qa.get("question","")
    answer=qa.get("answer","")
    prose=" ".join(visible(r.get("text","")) for r in refs)
    if (len(set(x.casefold() for x in CRYPTO_EN.findall(prose)))>=2
            and (CRYPTO_ZH.search(question+" "+answer) or not (question or answer)
                 and not re.search(r"\bquantum (?:error correction|state|code)\b",prose,re.I))
            and not PHYSICAL_LEAK.search(question+" "+answer+" "+prose)):
        reasons.add("NEEDS_TOPIC_REVIEW")
    math=qa.get("mathematical_conditions") or qa.get("question_type") in {"mathematical_formula","theorem_condition"} or MATH.search(question+" "+answer)
    if math and not all(r.get("review_status")=="verified" for r in refs):
        reasons.add("UNVERIFIED_MATH")
    return reasons


def scientific_risks(question, answer, quotes):
    text=visible(" ".join(quotes))
    result=set()
    if re.search(r"缺乏.{0,14}(?:无法|不能)|没有.{0,12}(?:就|便)无法|必要条件|必不可少",answer) and re.search(r"\bone of the key ingredients\b",text,re.I):
        result.add("NECESSITY_OVERGENERALIZATION")
    if re.search(r"秩\s*(?:为|等于)\s*H\b",answer,re.I):
        result.add("MATH_OBJECT_MISMATCH")
    if re.search(r"量子纠错码",question) and not re.search(r"GKP|Gottesman",question,re.I) and re.search(r"\b(?:GKP|Gottesman)\b",text,re.I) and re.search(r"无限|无界|相空间",question):
        result.add("SCOPE_OVERGENERALIZATION")
    if re.search(r"等价|完全一致|必然相同",answer) and not re.search(r"几乎|近似|基本相同|约",answer) and re.search(r"practically the same|approximately|nearly the same",text,re.I):
        result.add("APPROXIMATION_OVERGENERALIZATION")
    if re.search(r"不依赖动态门|无需动态门",answer) and not re.search(CONCEPTS[7][1],text,re.I):
        result.add("UNSUPPORTED_MECHANISM")
    return result


def answer_units(answer):
    """Deterministic, non-overlapping exact answer ranges, including conjoined facts."""
    result=[]
    start=0
    for boundary in [*ANSWER_BREAK.finditer(answer),None]:
        end=boundary.start() if boundary else len(answer)
        text=answer[start:end]
        if canonical(text):
            offset=start+len(text)-len(text.lstrip())
            end=start+len(text.rstrip())
            result.append({"unit":len(result)+1,"answer_span":answer[offset:end],
                           "answer_char_start":offset,"answer_char_end":end})
        if boundary:
            start=boundary.end()
    return result


def required_concepts(text):
    return {i for i,(pattern,_) in enumerate(CONCEPTS) if re.search(pattern,text,re.I)}


def claim_alignment(answer, claim):
    """Map legacy free-text claims conservatively. New receipts use exact unit IDs."""
    units=answer_units(answer)
    target=canonical(claim)
    matched=[]
    for unit in units:
        current=canonical(unit["answer_span"])
        if not current or not target:
            continue
        overlap=(len(current)>=5 and current in target) or (len(target)>=8 and target in current and len(target)/len(current)>=.70)
        similar=SequenceMatcher(None,target,current,autojunk=False).ratio()>=.78
        shared=required_concepts(current)&required_concepts(target)
        if overlap or similar or shared:
            matched.append(unit["unit"])
    return matched


def quote_support_risks(unit, refs, *, display_texts=None, numeric_text=None):
    text=unit["answer_span"]
    excerpts = display_texts if display_texts is not None else [r.get("text","") for r in refs]
    prose=visible(" ".join(excerpts))
    problems=set()
    if not refs:
        return {"EVIDENCE_MISSING"}
    if any(TRAILING.search(visible(text)) for text in excerpts):
        problems.add("TRUNCATED_QUOTE")
    if any(not re.search(CONCEPTS[i][1],prose,re.I) for i in required_concepts(text)):
        problems.add("CLAIM_QUOTE_MISMATCH")
    # Units, translation and identifier digits can be ambiguous. Require a matching
    # number for quantitative answers and route uncertain values to review.
    def measured(value):
        return {re.match(r"[-\d.,e+]+",n)[0] for n in numbers(value)
                if re.match(r"[-\d.,e+]+",n)}
    numeric_text = text if numeric_text is None else numeric_text
    if not measured(numeric_text)<=measured(prose):
        problems.add("NUMERIC_EVIDENCE_MISMATCH")
    def quantities(value):
        return {(n.replace("−","-"),UNIT_ALIASES.get(unit.casefold(),unit.casefold()))
                for n,unit in UNIT_PATTERN.findall(visible(value))}
    if not quantities(numeric_text)<=quantities(prose):
        problems.add("NUMERIC_UNIT_MISMATCH")
    return problems


def evaluate(index, qa, context_refs, bindings, *, validation_method, conditions_complete=True,
             units=None, quote_checker=None):
    """Apply the same final policy to fresh, historical, repaired and resumed QA."""
    units=answer_units(qa.get("answer","")) if units is None else units
    units_by_id={unit["unit"]:unit for unit in units}
    reasons=admission_preflight(index,qa,context_refs)
    reasons.update(scientific_risks(qa.get("question",""),qa.get("answer",""),[r.get("text","") for r in context_refs]))
    covered={}
    extraneous=[]
    allowed_sources={(r.get("version_id"),r.get("artifact_sha256")) for r in context_refs}
    for binding in bindings:
        ids=([binding["unit"]] if "unit" in binding else claim_alignment(qa.get("answer",""),binding.get("claim","")))
        if not ids or any(type(n) is not int or n not in units_by_id for n in ids):
            extraneous.append({"label":"EXTRANEOUS_CLAIM","claim":binding.get("claim"),"unit":binding.get("unit")})
            continue
        for i in ids:
            unit=units_by_id[i]
            quotes=binding.get("quotes",[])
            exact={reason for ref in quotes for reason in reference_reasons(index,ref)}
            integrity=bool(quotes) and not exact & {"QUOTE_TEXT_MISMATCH","EVIDENCE_PROVENANCE_MISMATCH"}
            if any((r.get("version_id"),r.get("artifact_sha256")) not in allowed_sources for r in quotes):
                exact.add("OUT_OF_CONTEXT_EVIDENCE")
            errors=exact|(quote_checker(unit,binding) if quote_checker else quote_support_risks(unit,quotes))
            if binding.get("support")!="supported":
                errors.add("CLAIM_"+("UNSUPPORTED" if binding.get("support")=="unsupported" else "UNCERTAIN"))
            key=fingerprint([POLICY,qa.get("answer",""),i])
            entry={**unit,"claim_id":key,"claim_text":unit["answer_span"],"evidence_refs":quotes,
                   "support_status":"supported" if not errors else ("unsupported" if "CLAIM_UNSUPPORTED" in errors else "uncertain"),
                   "exact_quote_match":integrity,"reason_codes":sorted(errors or {binding.get("reason_code","DIRECT_SUPPORT")}),
                   "validation_method":validation_method}
            covered.setdefault(i,[]).append(entry)
    claims=[]
    for unit in units:
        options=covered.get(unit["unit"],[])
        if not options:
            claims.append({**unit,"claim_id":fingerprint([POLICY,qa.get("answer",""),unit["unit"]]),
                           "claim_text":unit["answer_span"],"evidence_refs":[],"exact_quote_match":False,
                           "support_status":"uncertain","reason_codes":["UNCOVERED_ANSWER_FACT"],"validation_method":validation_method})
            reasons.add("UNCOVERED_ANSWER_FACT")
            continue
        # Conflicting readings cannot be masked by another optimistic binding.
        unsafe=[entry for entry in options if entry["support_status"]!="supported"]
        entry=(unsafe or options)[0]
        claims.append(entry)
        if unsafe:
            reasons.update(code for item in unsafe for code in item["reason_codes"])
    if not conditions_complete:
        reasons.add("CONDITIONS_UNCONFIRMED")
    if not units:
        reasons.add("ANSWER_EMPTY")
    status="admitted" if not reasons else ("needs_topic_review" if "NEEDS_TOPIC_REVIEW" in reasons else "needs_review")
    return {"policy":POLICY,"status":status,"reasons":sorted(reasons),"claims":claims,"extraneous_claims":extraneous,
            "answer_units":len(units),"covered_answer_units":len(covered),
            "supported_answer_units":sum(c["support_status"]=="supported" for c in claims),
            "exact_quote_answer_units":sum(c["exact_quote_match"] for c in claims)}


@lru_cache(maxsize=3)
def policy_index(snapshot):
    return EvidenceIndex(snapshot)

def locate_exact_quote(index, ref, quote):
    """Locate a legacy whitespace/NFKC-normalized quote without widening its range."""
    exact=resolve_ref(index,ref)
    source=exact["text"]
    normalized=[]
    origins=[]
    for i,char in enumerate(source):
        for part in unicodedata.normalize("NFKC",char):
            normalized.append(part)
            origins.append(i)
    tokens=re.findall(r"\S+",unicodedata.normalize("NFKC",quote))
    if not tokens:
        return None
    found=re.search(r"\s+".join(re.escape(token) for token in tokens),"".join(normalized))
    if not found:
        return None
    record=index.evidence[exact["evidence_id"]]
    return span_ref(index.make_ref(record,exact["char_start"]+origins[found.start()],
                                  exact["char_start"]+origins[found.end()-1]+1))


def production_gate(index, qa, refs, screening):
    """Revalidate a production ledger row using only its own persisted screening."""
    policy_support=bool(screening) and all(screening.get(k) is True for k in
                       ("supported","conditions_complete","numerics_correct","clear_and_distinct"))
    bindings=[]
    for claim in qa.get("key_claims",[]):
        slot=claim.get("evidence_slot")
        try:
            exact=locate_exact_quote(index,refs[slot-1],claim["quote"]) if type(slot) is int and 1<=slot<=len(refs) else None
        except (KeyError, TypeError, ValueError):
            exact=None
        bindings.append({"claim":claim.get("claim",""),"support":"supported" if policy_support else "uncertain",
                         "quotes":[exact] if exact else []})
    return evaluate(index,qa,refs,bindings,validation_method="production_gate_rechecked",
                    conditions_complete=policy_support)


def revision_gate(index, qa):
    """Check original source ownership and the actual bound quotes of a revision."""
    claims=qa.get("claim_evidence",[])
    refs=[r for c in claims for r in c.get("quotes",[])]
    original={(r["version_id"],r["artifact_sha256"]) for r in qa.get("original_evidence",[])}
    result=evaluate(index,qa,refs,claims,validation_method="revision_gate_rechecked",
                    conditions_complete=bool(qa.get("screen",{}).get("condition_completeness") or
                                            qa.get("validation_status")=="deterministic_source_alignment"))
    if not original or any((r["version_id"],r["artifact_sha256"]) not in original for r in refs):
        result["reasons"].append("OUT_OF_CONTEXT_EVIDENCE")
        result["status"]="needs_review"
    return result

def body_fragments(index, ref):
    """Keep clean neighboring body ranges when a proposed passage straddles a non-body block."""
    reasons=admission_preflight(index,{},[ref])
    if not reasons:
        return [ref]
    if reasons & {"NEEDS_TOPIC_REVIEW","EVIDENCE_PROVENANCE_MISMATCH","QUOTE_TEXT_MISMATCH"}:
        return []
    exact=resolve_ref(index,ref)
    record=index.evidence[exact["evidence_id"]]
    if record["evidence_scope"]!="pdf_text":
        return []
    text=record["text"]
    cursor,end=exact["char_start"],exact["char_end"]
    fragments=[]
    ranges=sorted((a,b) for a,b,_ in non_body_spans(text) if a<end and cursor<b)
    if not ranges:
        return []
    for left,right in [*ranges,(end,end)]:
        if left>cursor:
            raw=text[cursor:left]
            start=cursor+len(raw)-len(raw.lstrip())
            stop=cursor+len(raw.rstrip())
            if stop-start>=80:
                part={**ref,**index.make_ref(record,start,stop)}
                if not admission_preflight(index,{},[part]):
                    fragments.append(part)
        cursor=max(cursor,right)
        if cursor>=end:
            break
    return fragments
