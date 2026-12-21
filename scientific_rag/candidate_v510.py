"""Opt-in protocol or aware (same protocol plus an ordered P0 subset)."""
import os
import re
from .query_rewrite import QueryRewriter

def mode():
    return os.getenv("QRESEARCH_V510", "")

def enabled():
    return mode() in {"protocol", "aware"}

RELATION = """
逐项独立比对主体、被描述的物理量、动作和结果。对公式逐一核对左侧定义对象、符号、条件、单位和适用范围；
相同符号、主题或数量级不能替代同一关系。断句或缺失主语不能证明归属。区分不同对象的操作步骤。
缺条件须标 condition=missing，关系错配用 conflict，缺证据用 missing，不能确定用 uncertain。"""

ID = re.compile(r"(?<![\w.])(?:arxiv\s*:\s*)?(\d{4}\.\d{4,5}v[1-9]\d*)(?![A-Za-z0-9_]|\.\d)",re.I|re.ASCII)

def checked_text(row, registry, question=""):
    """Identity mask for the reference scanner only. Never edit a claim."""
    from .answer import ResponseError
    from .router import explicit_papers, unversioned_papers
    refs = {i["citation_id"]:{s["version_id"] for s in i["sources"]} for i in registry}
    ids = row["evidence"]
    if not ids or not all(refs.get(i) for i in ids):
        raise ResponseError("invalid_citation_id","Missing source")
    bound = set.union(*(refs[i] for i in ids))
    versions = set(explicit_papers(question))
    works = set(unversioned_papers(question))
    names = {v.lower() for v in ID.findall(row["text"])}
    if ((names and (names != bound or len(bound)!=1))
            or ((versions or works) and any(v not in versions and v.split("v")[0] not in works for v in bound))):
        raise ResponseError("version_binding_conflict","Source outside scope or mixed attribution")
    masked = ID.sub(" ",row["text"])
    if re.search(r"\d{4}\.\d{4,5}v\d|arxiv\s*:|\bE\d{2,}\b", masked,re.I|re.ASCII):
        raise ResponseError("invalid_candidate_claim","Unbound inline identity or evidence")
    return masked

def normalize(question, draft, registry, schema, result, versions=()):
    from . import delivery_v059 as legacy
    from .answer import ResponseError
    from copy import deepcopy
    from jsonschema import validate
    validate(draft,schema)
    clean=deepcopy(draft)
    audit=result["protocol_audit"]={"original":deepcopy(draft),"changes":[]}
    for n,row in enumerate(clean["claims"],1):
        text=row["text"]
        # Reuse only the legacy trailing-label check, without dropping source identity.
        suffix=legacy.TAIL.search(text)
        if suffix and set(row)=={"text","evidence"}:
            if re.findall(r"E\d+",suffix[1]) != row["evidence"]:
                raise ResponseError("inline_binding_mismatch","Different evidence IDs")
            front=text[:suffix.start()]
            if legacy.safe_tail(question,registry,row,front):
                row["text"]=front+suffix[2]
                audit["changes"].append({"unit":n,"removed":suffix[1]})
        checked_text(row,registry,question)
        if versions:
            side=versions[("A","B").index(row["paper"])]
            checked_text(row,registry,"arXiv:"+side)
    validate(clean,schema)
    audit["normalized"]=deepcopy(clean)
    return clean

FACETS = {
    "实验|硬件|设备": r"experiment|hardware|processor|device|implement|platform",
    "机制|方法|如何|怎样":r"method|algorithm|protocol|approach|procedure|using|construct|reformulat",
    "条件|要求|假设":r"require|assum|provided|whenever|condition|suffic|at most|at least",
    "误差|精度":r"error|accuracy|precision",
    "复杂度|数量|副本|开销":r"copies|copy|complexity|cost|number of|scales",
    "模拟|控制":r"simulat|control",
    "定义|表示|含义":r"defined|denote|means|called",
    "参数|训练|学习":r"parameter|train|learning",
    "构造|码族":r"construct|family|codes",
}
CONDITION=re.compile(r"\b(if|only|when|assum\w*|provided|unless|under|where|given|requires?|for all|whenever|subject to)\b",re.I)

def select(question, order, audit):
    terms=set(re.findall('[a-z]{3,}'," ".join(QueryRewriter().queries(question)).lower()))
    terms-=set("arxiv the and for how what are does that this from with using quantum".split())
    facets=[v for k,v in FACETS.items() if re.search(k,question)]
    rows=[]
    for i,(hit,g) in enumerate(order):
        text=" ".join(r["text"] for r in g).strip()
        matches=sorted(terms.intersection(re.findall('[a-z]{3,}',text.lower())))
        signals=[f for f in facets if re.search(f,text,re.I)]
        fragment=len(text.split())<5 or bool(re.search(r"[=≥≤+\-√<>]$|^(?:and|which|where|within)\b",text))
        rows.append(dict(i=i,hit=hit,g=g,matches=matches,signals=signals,fragment=fragment,
                         condition=bool(CONDITION.search(text)),score=3*len(matches)+2*len(signals)-2*fragment))
    keep={}
    for version in {r['hit']['version_id'] for r in rows}:
        group=[r for r in rows if r['hit']['version_id']==version]
        ranked=sorted(group,key=lambda r:(-r['score'],r['i']))
        reserve={r['i'] for r in ranked[:3]}
        for r in ranked:
            if r['score']>=2 or r['i'] in reserve or ranked[0]['score']<=0:
                keep[r['i']]='direct' if r['score']>=2 else 'scope_reserve'
        for f in facets:
            best=next((r for r in ranked if f in r['signals']),None)
            if best: keep[best['i']]='facet_reserve'
    def loc(r):
        a=r['g'][0]
        return a['version_id'],a['page_number'],a['char_start']
    sequence=sorted(rows,key=loc)
    for n,r in enumerate(sequence):
        if r['i'] not in keep or keep[r['i']]=='context':continue
        for b in sequence[max(n-2,0):n]+sequence[n+1:n+3]:
            if loc(b)[:2]!=loc(r)[:2]:continue
            left,right=sorted((b,r),key=loc)
            gap=loc(right)[2]-left['g'][-1]['char_end']
            if 0<=gap<=120 and (r['condition'] or b['condition'] or r['fragment'] or b['fragment']
                                 or not left['g'][-1]['text'].rstrip().endswith(('.','?','!'))):
                keep.setdefault(b['i'],'context')
    for r in rows:
        if audit is not None:
            audit(r['hit'],r['g'],'selection',reason=keep.get(r['i'],'weak_or_fragment'),
                  **{k:r[k] for k in ('score','matches','signals','fragment','condition','i')})
    return [order[i] for i in sorted(keep,key=lambda i:(-rows[i]['score'],i))]
