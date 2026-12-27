from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ingestion.parser_runner import read_json, write_json
from llm_client import ModelError
from web_demo import backend


@pytest.fixture
def workspace(tmp_path):
    work = {"title": "A paper", "authors": ["Author Name"]}
    index = SimpleNamespace(snapshot="test-snapshot", papers={"2604.27824v1": {}},
                            versions={version: {"work_id": "work"} for version in ("2604.27824v1", "2604.27824v2")},
                            works={"work": work}, evidence={"ev": {"artifact_id": "pdf", "work_id": "work"}},
                            sources={"pdf": {"source_license": "unknown", "license_reference": None,
                                              "license_status": "unknown"}})
    source = {"title": work["title"], "version_id": "2604.27824v1", "evidence_id": "ev", "page_number": 1,
              "char_start": 2, "char_end": 18, "url": "https://arxiv.org/pdf/2604.27824v1#page=1"}
    assembled = {"status": "evidence_ready", "hits": [{"version_id": source["version_id"]}],
                 "registry": [{"citation_id": "E01", "text": "An actual excerpt", "sources": [source],
                               "math_status": "ordinary_text"}], "packed_hits": []}
    gold = tmp_path / "gold.jsonl"
    gold.write_text('{"admission":{"tier":"gold"},"human_review_status":"accepted","validation_status":"admitted"}\n'
                    '{"admission":{"tier":"bronze"},"human_review_status":"accepted","validation_status":"admitted"}\n',
                    encoding="utf-8")
    captured = []

    def retrieve(question, version):
        captured.append((question, version))
        return assembled

    client = SimpleNamespace(count=lambda *_args, **_kwargs: SimpleNamespace(count=5))
    tools = SimpleNamespace(index=index, gold=gold, retrieve_evidence=retrieve,
                            dense=SimpleNamespace(client=client, collection=backend.COLLECTION))
    return backend.ResearchWorkspace(tools, tmp_path / "receipts"), captured


@pytest.mark.parametrize("version, message", [("2604.27824", "带版本号"), ("9999.99999v1", "没有"),
                                                ("2604.27824v2", "尚未入库")])
def test_exact_version_rejected_before_retrieval(workspace, version, message):
    demo, captured = workspace
    with pytest.raises(backend.QueryError, match=message):
        demo.ask("question", version)
    assert not captured


def test_offline_results_hide_unlicensed_text_and_record_no_model_requests(workspace, monkeypatch):
    demo, captured = workspace
    monkeypatch.setattr(backend, "recorded_model", lambda *_args: pytest.fail("offline query called the model"))
    assert demo.stats == {"papers": 1, "chunks": 5, "gold": 1}
    result = demo.ask(" question ", "arXiv:2604.27824v1")
    assert captured == [("question", "2604.27824v1")]
    assert result["model_requests"] == 0 and result["answer"] is None
    entry = result["tool_output"]["registry"][0]
    assert entry["text"] is None and not entry["cited"]
    assert entry["sources"][0]["char_start"] == 2
    assert read_json(Path(result["artifact"]))["tool_output"]["registry"][0]["text"] == "An actual excerpt"


def test_model_unavailable_preserves_retrieval(workspace, monkeypatch):
    demo, _ = workspace

    @contextmanager
    def unavailable(*_args):
        raise ModelError("Ollama unavailable")
        yield

    monkeypatch.setattr(backend, "recorded_model", unavailable)
    result = demo.ask("question", live=True)
    assert result["error"]["reason"] == "Ollama unavailable"
    assert result["tool_output"]["hits"] and result["model_requests"] == 0


def test_catalog_search_for_exact_version_skips_qa_retrieval(workspace):
    demo, retrieval_calls = workspace
    matches = [{"version_id": "2604.27824v1", "title": "A paper"}]

    def search(query, *, limit):
        assert (query, limit) == ("2604.27824v1", 6)
        return {"query": query, "matches": matches}

    demo.tools.search_papers = search
    result = demo.search_papers(" 2604.27824v1 ")
    assert result["task"] == "find" and result["tool_output"]["matches"] == matches
    assert result["model_requests"] == 0 and retrieval_calls == []
    assert read_json(Path(result["artifact"])) == result


def test_live_view_uses_only_published_answer_and_citations(workspace, monkeypatch):
    demo, _ = workspace
    demo.tools.index.sources["pdf"] = {"source_license": "cc-by-4.0", "license_status": "documented",
                                       "license_reference": "https://creativecommons.org/licenses/by/4.0/"}

    @contextmanager
    def model(work, task):
        assert task == "ask"
        yield {"requests": [{"stage": "generation"}, {"stage": "verification"}]}, None

    def invoke(_assembled, _tools, _model, versions, *, require_all_papers):
        assert versions == ["2604.27824v1"] and not require_all_papers
        return {"published": {"status": "answer", "answer": "Published", "citations": [{"citation_id": "E01"}]},
                "raw_gate": {"candidate": {"private": "raw internal result"}}}

    monkeypatch.setattr(backend, "recorded_model", model)
    monkeypatch.setattr(backend, "invoke", invoke)
    result = demo.ask("question", live=True)
    assert result["answer"]["answer"] == "Published" and result["model_requests"] == 2
    item = result["tool_output"]["registry"][0]
    assert item["text"] == "An actual excerpt" and item["cited"]
    assert "research_result" not in result
    assert read_json(Path(result["artifact"]))["research_result"]["raw_gate"]["candidate"]["private"] == "raw internal result"


def test_workspace_rejects_other_collection(tmp_path, monkeypatch):
    index = tmp_path / "index"
    (index / "qdrant").mkdir(parents=True)
    write_json(index / "index_manifest.json", {"snapshot_id": backend.SNAPSHOT, "collection": "old-index"})
    write_json(tmp_path / "index_quality.json", {"status": "INDEX_VERIFIED", "union_snapshot": {"id": backend.SNAPSHOT}})
    monkeypatch.setattr(backend, "CAMPAIGN", tmp_path)
    with pytest.raises(ValueError, match="索引身份不一致"), backend.open_workspace():
        pytest.fail("an unexpected collection was opened")


@pytest.mark.parametrize("status, expected", [
    ("answer", "完整回答已通过自动核验"), ("partial", "部分回答已通过自动核验"),
    ("pending_subset_verification", "候选子集待重新核验"), ("refused", "未发布科研回答"),
    ("error", "模型草稿的论断或引用格式不符合要求，尚未进入科学核验"),
])
def test_web_renders_publication_status_without_unpublished_text(status, expected):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    is_pending = status == "pending_subset_verification"
    result = {"answer": {"status": status, "verification_status": "model_verified", "answer": "Visible only after release",
                         "reason": "citation_verification_failed", "claim_issues": [
                             {"unit": 2, "reason": "MIXED_OR_WRONG_PAPER_SCOPE", "evidence": ["E37", "E40"]}]},
              "inputs": {"paper": None, "live": True}, "elapsed_seconds": 1, "model_requests": 2,
              "artifact": "ask-test/tool_call.json", "independent_scientific_review": "pending"}
    if is_pending:
        result["subset_recheck"] = {"status": "pending", "required_model_requests": 1, "units": [1, 3, 4]}
    if status == "error":
        result["answer"].update(reason="invalid_candidate_claim", verification_status="unverified")
    app = AppTest.from_string("import json\nfrom web_demo.app import render_result\n"
                              f"render_result(json.loads({json.dumps(result, ensure_ascii=False)!r}))").run()
    assert not app.exception
    assert expected in " ".join(node.proto.body for node in app.get("html"))
    details = next(node for node in app.expander if node.label == "核验详情")
    detail_html = " ".join(node.proto.body for node in details.get("html"))
    assert "独立人工科学审核待完成" in detail_html
    if status == "error":
        assert "核验状态 · 尚未核验" in detail_html
        assert "错误码 · invalid_candidate_claim" in detail_html
    assert "第 2 条论断" in " ".join(node.proto.body for node in app.get("html"))
    assert "MIXED_OR_WRONG_PAPER_SCOPE" in " ".join(node.proto.body for node in app.get("html"))
    assert "E37、E40" in " ".join(node.proto.body for node in app.get("html"))
    assert any(item.value == "Visible only after release" for item in app.markdown) == (status in {"answer", "partial"})
