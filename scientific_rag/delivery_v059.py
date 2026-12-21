"""Optional candidate protocol. No model calls, scoring or inferred citations."""
import os
import re
from copy import deepcopy
from jsonschema import validate

def enabled():
    return os.environ.get("QRESEARCH_DELIVERY_V059") == "1"

VERSION = re.compile(r"\d{4}\.\d{4,5}v[1-9]\d*")
PREFIX = re.compile(r"^arXiv\s*:\s*(\d{4}\.\d{4,5}v[1-9]\d*)\s*的\s*", re.I)
TAIL = re.compile(r"[，,]\s*(E\d+(?:\s*[,，]\s*E\d+)*)\s*([。.]?)$")

def safe_tail(question,registry,row,front):
    from .router import explicit_papers
    bound={s["version_id"] for e in registry if e["citation_id"] in row["evidence"] for s in e["sources"]}
    return (len(bound)==1 and explicit_papers(question)==list(bound)
                    and re.search(r"[\u3400-\u9fff]{2,}",front)
                    and not re.search(r"[=<>≤≥∑∫]|(?:变量|能级|分量|标记|参数|向量|序列|编号|符号|记为|分别为|取值|包括|例如|定义为|依次为)",front))


def normalize(question, draft, registry, schema, result, versions=()):
    from .answer import ResponseError
    from .router import explicit_papers, unversioned_papers
    audit = result["protocol_audit"] = {"original": deepcopy(draft), "changes": []}
    validate(draft, schema)
    clean = deepcopy(draft)
    sources = {e["citation_id"]:{s["version_id"] for s in e["sources"]} for e in registry}
    for unit, row in enumerate(clean["claims"], 1):
        ids, text = row["evidence"], row["text"]
        if not ids or any(not sources.get(i) for i in ids):
            raise ResponseError("invalid_citation_id", "Unknown evidence")
        bound = set().union(*(sources[i] for i in ids))
        if versions:
            expected = versions[("A","B").index(row["paper"])]
            if bound != {expected} or set(VERSION.findall(text)) - bound:
                raise ResponseError("comparison_source_mismatch", "Evidence or version conflicts with declared side")
            continue
        if set(row) != {"text","evidence"}:
            continue
        prefix = PREFIX.match(text)
        if prefix:
            version = prefix[1]
            if (explicit_papers(question) != [version] or unversioned_papers(question)
                    or bound != {version} or VERSION.findall(text) != [version]):
                raise ResponseError("version_binding_conflict", "Version is not unambiguous in both question and evidence")
            text = text[prefix.end():]
        suffix = TAIL.search(text)
        if suffix:
            if re.findall(r"E\d+",suffix[1]) != ids:
                raise ResponseError("inline_binding_mismatch", "Trailing evidence differs from structured binding")
            # A bare E label may be a physical variable. Require an explicit paper
            # context, and reject equation-like/prose fragments lacking a predicate.
            front = text[:suffix.start()]
            if safe_tail(question,registry,row,front):
                text = front + suffix[2]
        if text != row["text"]:
            audit["changes"].append(dict(unit=unit,original=row["text"],normalized=text,evidence=ids))
            row["text"] = text
    validate(clean, schema)
    audit["normalized"] = deepcopy(clean)
    return clean

def general_theory(question):
    return (not re.search(r'论文|文献|原文|实验|来源|引用|算法性能|研究结果|研究进展|paper|source|article|protocol|study',question,re.I)
            and re.search(r'推导|证明|什么条件|何种条件|充分条件|必要条件|为什么|为何',question)
            and re.search(r'定理|函数|矩阵|概率|约束|最优|不等式|向量|维数|积分|导数|方程|数列|极限',question))

def project(raw, published):
    """Copy only published scientific content. The raw gate stays in the receipt."""
    from .verification import DEPENDENT
    out = dict(published)
    status = out["status"]
    verified = raw.get("verification") or {}
    claims = (raw.get("candidate") or {}).get("claims",[])
    out.update(refusal_kind=raw.get("refusal_kind"), refusal_explanation=raw.get("refusal_explanation"),
               claims=[], verification_results=verified, reason=out.get("reason"))
    if raw.get("layer")=="A" and status=="refused" and out["refusal_kind"]=="insufficient_information_explained" and out["refusal_explanation"]:
        out["answer"]=out["refusal_explanation"]
    if status in ("answer","partial") and raw.get("layer")=="C":
        if status=="partial":
            ok = (claims and not DEPENDENT.match(claims[0]["text"])
                  and raw.get("verification_status")=="model_verified" and verified.get("status")=="admitted"
                  and len(verified.get("claims",[]))==len(claims)
                  and all(v["support_status"]=="supported" for v in verified["claims"])
                  and all(c["ok"] for c in verified["condition_checks"]))
            if not ok:
                return dict(status="needs_review",reason="partial_not_independent",claims=[],answer="",citations=[],
                            verification_results=verified,verification_status="requires_review",review_status="unreviewed",
                            refusal_kind=None,refusal_explanation=None)
        out["claims"]=claims
    return out
