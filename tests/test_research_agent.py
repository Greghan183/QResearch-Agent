from pathlib import Path
from types import SimpleNamespace

import pytest

from ingestion.corpus_snapshot import NAMES, publish
from ingestion.evidence import canonical_text
from ingestion.parsers.schema import fingerprint
from ingestion.storage import write_jsonl
from llm_client import ModelError
from qa_generation.evidence_context import EvidenceIndex
from scientific_rag.answer import INPUT
from scientific_rag.chunks import build_chunks
from scientific_rag.research_agent import RecordedModel, arguments, release_result
from scientific_rag.research_tools import LiteratureTools
from test_scientific_rag import FixtureCounter

A, B, C = "2410.12551v1", "2112.03708v1", "2408.13687v1"


@pytest.fixture
def literature(tmp_path):
    data = {name: [] for name in NAMES}
    texts = [
        "The decoder uses repeated syndrome measurement to identify faults in a surface code.",
        "The protocol uses translation equivariance when the local structure of the code is regular.",
    ]
    titles = ("A Surface Code Study", "A Spatial Decoder Method", "Catalog Only")
    for i, (version, title) in enumerate(zip((A, B, C), titles, strict=True)):
        work, source = f"work-{i}", f"pdf-{i}"
        sha = str(i+1)*64
        url = f"https://arxiv.org/abs/{version}"
        data["works.jsonl"].append({"work_id":work,"title":title,"arxiv_base_id":version.rsplit("v",1)[0],
                                    "authors":[f"Author {i}"],"topics":["surface code"]})
        data["versions.jsonl"].append({"work_id":work,"version_id":version,"pdf_sha256":sha if i<2 else None})
        if i == 2:
            continue
        text = texts[i]
        data["sources.jsonl"].append({"artifact_id":source,"version_id":version,"artifact_sha256":sha,
                                      "source_url":url,"provider":"arxiv_pdf"})
        data["paper_manifest.jsonl"].append({"version_id":version,"pdf_sha256":sha,"processed_pages":[1],
                                           "admitted_pages":1,"pdf_pages":1,"source_url":url})
        data["evidence.jsonl"].append({"text":text,"raw_latex":None,"page_number":1,"evidence_id":f"p{i}",
            "artifact_id":source,"version_id":version,"work_id":work,"bbox":None,"review_status":"unreviewed",
            "evidence_scope":"pdf_text","formula_risk":False,"quality_status":"accepted","allowed_usage":["ordinary_text"],
            "normalized_content_hash":fingerprint([canonical_text(text),None])})
    snap,_=publish(tmp_path/"data","fixture",data,{}, {})
    index = EvidenceIndex(snap)
    counter = FixtureCounter()
    chunks = [r for r,_ in build_chunks(index,counter,target=32,overlap=4,maximum=120)]
    calls = []

    def retrieve(question, *, filters, **kwargs):
        calls.append((question,filters))
        return [{**r,"rank":1,"score":1.0} for r in chunks if not filters or r["version_id"]==filters["version_id"]]

    path = tmp_path/"gold.jsonl"
    qa = {"qa_id":"gold-test","question":"What do syndrome measurements detect?","answer":"They identify faults.",
          "topic":"QEC","validation_status":"admitted","human_review_status":"accepted","admission":{"tier":"Gold"},
          "evidence_refs":[next(r for r in chunks if r["version_id"] == A)["refs"][0]]}
    write_jsonl(path,[qa,{**qa,"qa_id":"bronze-test","admission":{"tier":"Bronze"}}])
    tool = LiteratureTools(index,catalog={r["chunk_id"]:r for r in chunks},dense=SimpleNamespace(retrieve=retrieve),
                           count=counter,query_cache=tmp_path,gold=path)
    return tool, calls


def test_catalog_and_exact_page(literature):
    tool,_=literature
    assert tool.search_papers("arXiv:"+C)["matches"][0]["fulltext_status"]=="metadata_only"
    assert tool.search_papers("Author 1")["matches"][0]["version_id"]==B
    assert tool.read_paper(C)["status"]=="metadata_only"
    assert len(tool.read_paper(A,limit=1)["passages"])==1
    page=tool.inspect_source(A,1,0,20)
    assert page["excerpt"]["source"]["char_end"]==20
    assert page["pdf_url"].endswith("v1#page=1")
    assert page["math_formula_verified"] is False
    with pytest.raises(ValueError,match="outside"):
        tool.inspect_source(A,2)


def test_gold_does_not_include_bronze(literature):
    tool,_=literature
    result=tool.search_qa("syndrome measurements")
    assert [r["qa_id"] for r in result["matches"]]==["gold-test"]
    assert result["matches"][0]["evidence"][0]["source"]["version_id"]==A


def test_paper_comparison_keeps_scope_and_budget(literature):
    tool,calls=literature
    result=tool.compare_papers("比较两篇论文的方法和局限。",[A,B],["method","limitations"])
    assert {filters["version_id"] for _,filters in calls}=={A,B}
    assert result["input_tokens"]<=INPUT-768
    assert {source["version_id"] for entry in result["registry"] for source in entry["sources"]}=={A,B}
    assert all(row["dimensions"]["limitations"]["status"]=="insufficient_in_selected_evidence"
               for row in result["per_paper"])
    with pytest.raises(ValueError,match="distinct"):
        tool.compare_papers("compare",[A,A])


def test_comparison_marks_missing_paper(literature):
    tool,_=literature
    result=tool.compare_papers("比较两篇论文的方法。",[A,C],["method"])
    assert {r["version_id"]:r["status"] for r in result["per_paper"]}=={A:"evidence_ready",C:"no_admissible_evidence"}
    raw={"answer":"重复测量用于识别故障。","status":"answer","citations":[],
         "verification_status":"model_verified","review_status":"model_screened",
         "evidence_registry":result["registry"],
         "candidate":{"claims":[{"unit":1,"text":"重复测量用于识别故障。","evidence":["E01"]}]}}
    assert release_result(raw,[A,C])["sources_without_final_citation"]==[C]
    assert release_result(raw,[A,C])["status"]=="partial"


def test_release_guards_known_scope_and_term_errors(literature):
    tool,_=literature
    result=tool.compare_papers("比较方法。",[A,B],["method"])
    slots={e["sources"][0]["version_id"]:e["citation_id"] for e in result["registry"]}
    for ids, text, expected in (
        ([slots[A],slots[B]],"混合两种来源的做法。","MIXED_OR_WRONG_PAPER_SCOPE"),
        ([slots[B]],"研究使用平移不变性。","TRANSLATION_EQUIVARIANCE_MISMATCH"),
        ([slots[A]],"A Spatial Decoder Method 描述了一种译码方法。","NAMED_PAPER_CITATION_CONFLICT"),
    ):
        raw={"answer":text,"status":"answer","citations":[],"verification_status":"model_verified",
             "review_status":"model_screened","evidence_registry":result["registry"],
             "candidate":{"claims":[{"unit":1,"text":text,"evidence":ids}]}}
        assert release_result(raw,[A,B])["guard_flags"]==[{"unit":1,"reason":expected}]


def test_default_cli_is_offline_and_model_requests_bounded(tmp_path):
    assert arguments(["ask","test","--paper",A]).live is False
    assert arguments(["ask","test","--paper",A,"--live"]).live is True
    client=SimpleNamespace(model_name="local",http=None,structured=lambda *a,**k: {"text":"{}"})
    ledger={"maximum":2,"requests":[]}
    wrapped=RecordedModel(client,"test",ledger,tmp_path/"ledger.json")
    for _ in range(2):
        wrapped.structured([],{},seed=30)
    assert [r["stage"] for r in ledger["requests"]]==["generation","verification"]
    with pytest.raises(ModelError,match="budget exhausted"):
        wrapped.structured([],{})

