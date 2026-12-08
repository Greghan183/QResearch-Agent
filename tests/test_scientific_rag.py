"""RAG source integrity, refusal, budget and local-index regression tests."""

from collections import Counter
from contextlib import redirect_stderr
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import httpx

from ingestion.corpus_snapshot import NAMES, publish
from ingestion.evidence import canonical_text
from ingestion.parser_runner import read_json
from ingestion.parsers.schema import fingerprint
from llm_client import OllamaClient
from qa_generation.evidence_context import EvidenceIndex
from scientific_rag.answer import answer, citation, context_documents, INPUT, messages, tokens
from scientific_rag.benchmark import retrieval_scores
from scientific_rag.diagnostics import replay_hits
from scientific_rag.chunks import TokenCounter, export_chunks, load_chunks
from scientific_rag.dense import (DenseIndex, SIZE, build_index, encode_cached,
                                  open_qdrant, point_id, valid_vector)

VERSION = "2410.12551v1"
PDF = "a" * 64
SOURCE = "https://arxiv.org/abs/" + VERSION


def snapshot(root, texts=None, title="A Surface Code Study"):
    data = {name: [] for name in NAMES}
    data["works.jsonl"] = [{"work_id": "work", "title": title}]
    data["versions.jsonl"] = [{"version_id": VERSION, "work_id": "work", "pdf_sha256": PDF}]
    data["sources.jsonl"] = [{"artifact_id": "pdf", "version_id": VERSION,
                              "source_url": SOURCE, "artifact_sha256": PDF}]
    data["paper_manifest.jsonl"] = [{"version_id": VERSION, "pdf_sha256": PDF,
                                     "processed_pages": [1, 2], "source_url": SOURCE}]
    texts = texts or [
        "Theorem 1. Repeated syndrome measurements identify faults in the surface code\n",
        "provided that the readout model stays fixed.\n\n"
        "Independent measurements are collected on separate rounds.\n\n"
        "Acknowledgments\nThe authors would like to thank the sponsor.\n",
    ]
    for page, text in enumerate(texts, 1):
        data["evidence.jsonl"].append({
            "text": text, "raw_latex": None, "page_number": page, "evidence_id": f"page-{page}",
            "artifact_id": "pdf", "version_id": VERSION, "work_id": "work", "bbox": None,
            "review_status": "unreviewed", "evidence_scope": "pdf_text", "formula_risk": page == 1,
            "quality_status": "accepted", "allowed_usage": ["ordinary_text"],
            "normalized_content_hash": fingerprint([canonical_text(text), None]),
        })
    data["evidence.jsonl"].append({"evidence_id": "abstract", "evidence_scope": "abstract"})
    return publish(root, "fixture", data, {}, {})[0]


class FixtureCounter(TokenCounter):
    def __init__(self):
        super().__init__()
        self.identity = {"mode": "tokenizer", "sha256": "test-only"}


class MockEncoder:
    batch_size = 8
    identity = {"model": "fixture", "dimensions": SIZE}

    def __init__(self):
        self.stats = Counter()

    def encode(self, texts):
        self.stats["texts"] += len(texts)
        return [[1.0] + [0.0] * (SIZE - 1) for _ in texts]


def protocol_fixture(payload, messages, schema):
    """Express established mock receipts in the new wire format."""
    props = schema["properties"]
    if "evidence_signal" in props and "status" in payload:
        return {"answer": payload["answer"], "evidence_signal": "content",
                "evidence_slots": [1], "limitations": []}
    if "claims" not in props or "conditions" not in payload:
        return payload
    evidence = json.loads(messages[1]["content"])["evidence_slots"]
    claims = []
    for row in payload["claims"]:
        bound = row["slots"]
        complete = payload["conditions"] == "complete"
        condition = {"state": "not_applicable" if complete else "uncertain",
                     "text": "" if complete else "实验条件未确认", "answer_excerpt": "",
                     "slots": [] if complete else (bound or [1])}
        quote = evidence[str(bound[0])][:35].rstrip() if bound and row["support"] == "s" else ""
        claims.append({**row, "quote": quote, "condition": condition})
    result = {"claims": claims}
    if "coverage" in props:
        result["coverage"] = "complete"
        if "partial_plan" in payload:
            result["partial_plan"] = payload["partial_plan"]
    return result


class MockModel:
    def __init__(self, replies):
        self.replies = iter(replies)

    def structured(self, prompt, schema, **kwargs):
        return {"text": json.dumps(protocol_fixture(next(self.replies), prompt, schema)), "done": True, "done_reason": "stop",
                "input_tokens": 42, "output_tokens": 10, "elapsed_seconds": 0.001}


class ScientificRAGTests(unittest.TestCase):
    def setUp(self):
        stack = TemporaryDirectory()
        self.addCleanup(stack.cleanup)
        base = Path(stack.name)
        self.root = base / "run"
        self.index = EvidenceIndex(snapshot(base / "frozen"))
        self.report = export_chunks(self.index, self.root, TokenCounter(), target=32, overlap=4, maximum=120)
        _, self.rows = load_chunks(self.root, self.index)
        self.hits = [dict(row, rank=n) for n, row in enumerate(self.rows.values(), 1)]

    def test_theorem_spans_both_physical_pages_without_non_body(self):
        row = next(row for row in self.rows.values() if row["contains_theorem"])
        self.assertEqual(row["page_numbers"], [1, 2])
        self.assertEqual(row["unit_sizes"][0], 2)
        self.assertEqual(row["math_status"], "unverified_math_risk")
        self.assertIn("provided that", row["text"])
        self.assertNotIn("sponsor", " ".join(r["text"] for r in self.rows.values()))
        self.assertNotIn("abstract", row["evidence_ids"])
        self.assertEqual(export_chunks(self.index, self.root, TokenCounter(), target=32, overlap=4, maximum=120),
                         self.report)

    def test_chunk_checksum_and_citations(self):
        row = self.hits[0]
        first, second = (citation(self.index, ref) for ref in row["refs"][:2])
        self.assertEqual([first["page_number"], second["page_number"]], [1, 2])
        self.assertEqual(second["evidence_id"], "page-2")
        self.assertTrue(second["url"].endswith(f"/pdf/{VERSION}#page=2"))
        with (self.root / "chunks.jsonl").open("ab") as out:
            out.write(b"\n")
        with self.assertRaisesRegex(ValueError, "manifest"):
            load_chunks(self.root, self.index)

    def test_budget_and_duplicate_evidence(self):
        count = FixtureCounter()
        docs = context_documents("表面码如何识别故障？", [*self.hits, *self.hits], count)
        self.assertEqual(len(docs), len(self.hits))
        self.assertLessEqual(tokens(count, messages("表面码如何识别故障？", docs)), INPUT)
        with self.assertRaisesRegex(ValueError, "budget"):
            context_documents("量" * 7000, self.hits, count)

    def test_answer_with_bound_citations_or_fail_closed(self):
        count = FixtureCounter()
        question = "如何识别故障？"
        draft = {"status": "answer", "answer": "重复测量可识别故障"}
        verify = {"conditions": "complete", "claims": [
            {"unit": 1, "slots": [1], "support": "s", "reason_code": "DIRECT"},
        ]}
        prediction = answer(self.index, question, self.hits, count, MockModel([draft, verify]))
        self.assertEqual(prediction["status"], "answer", prediction)
        self.assertEqual(prediction["review_status"], "model_screened")
        self.assertEqual({row["page_number"] for row in prediction["citations"]}, {1, 2})
        missing = answer(self.index, question, [], count, MockModel([]))
        self.assertEqual((missing["status"], missing["calls"], missing["citations"]), ("refused", [], []))
        invented = {"status": "answer", "answer": "参见论文 9999.12345v5 第99页"}
        result = answer(self.index, question, self.hits, count, MockModel([invented]))
        self.assertEqual((result["status"], result["citations"]), ("refused", []))
        verify["conditions"] = "uncertain"
        rejected = answer(self.index, question, self.hits, count, MockModel([draft, verify]))
        self.assertEqual(rejected["status"], "refused")

    def test_seventeen_unit_verifier_reserves_more_than_400_tokens(self):
        question = "如何识别故障？"
        draft = {"status": "answer", "answer": "。".join(["重复测量可识别故障"] * 17)}
        verdict = {"conditions": "complete", "claims": [
            {"unit": unit, "slots": [1], "support": "s", "reason_code": "DIRECT"}
            for unit in range(1, 18)
        ]}
        requests = []

        def reply(request):
            requested = json.loads(request.content)
            requests.append(requested)
            first = len(requests) == 1
            output = protocol_fixture(draft if first else verdict, requested["messages"], requested["format"])
            n = 100 if first else 520
            return httpx.Response(200, json={"model": "qwen3.5:9b", "done": True, "done_reason": "stop",
                                            "message": {"content": json.dumps(output)},
                                            "prompt_eval_count": 70, "eval_count": n})

        with OllamaClient(transport=httpx.MockTransport(reply)) as model:
            prediction = answer(self.index, question, self.hits, FixtureCounter(), model)
        self.assertEqual(prediction["status"], "answer", prediction.get("error"))
        self.assertEqual(prediction["verification"]["supported_units"], 17)
        self.assertEqual([r["options"]["num_predict"] for r in requests], [400, 880])
        self.assertEqual({r["options"]["num_ctx"] for r in requests}, {4096})
        self.assertEqual({x["page_number"] for x in prediction["citations"]}, {1, 2})
        self.assertTrue(all(call["http_status"] == 200 for call in prediction["calls"]))

    def test_verifier_truncation_is_not_an_evidence_refusal(self):
        draft = {"status": "partial", "answer": "重复测量可识别故障"}
        responses = [
            {"message": {"content": json.dumps(protocol_fixture(draft, None, {"properties": {"evidence_signal": {}}}))},
             "done_reason": "stop", "eval_count": 5},
            {"message": {"content": '{"claims": ['}, "done_reason": "length", "eval_count": 400},
        ]

        def reply(request):
            return httpx.Response(200, json={"done": True, "prompt_eval_count": 100, **responses.pop(0)})

        log = StringIO()
        with redirect_stderr(log), OllamaClient(transport=httpx.MockTransport(reply)) as model:
            result = answer(self.index, "如何识别故障？", self.hits, FixtureCounter(), model, debug=True)
        self.assertEqual((result["status"], result["reason"]), ("error", "response_truncated"))
        self.assertEqual((result["error"]["stage"], result["error"]["role"]), ("parsing", "verify"))
        self.assertTrue(result["error"]["truncated"])
        self.assertEqual(result["error"]["output_tokens"], 400)
        self.assertFalse(result["citations"])
        self.assertIn("Traceback", log.getvalue())
        self.assertNotIn('{"claims": [', log.getvalue())

    def test_transport_and_schema_diagnostics_do_not_print_response_bodies(self):
        private = "DO-NOT-LOG-RAW-MODEL-RESPONSE"
        log = StringIO()
        responses = [
            httpx.Response(503, json={"error": private}),
            httpx.Response(200, json={"message": {"content": json.dumps({"evidence_signal": private, "answer": "", "evidence_slots": [], "limitations": []})},
                                      "done": True, "done_reason": "stop", "prompt_eval_count": 20,
                                      "eval_count": 6}),
        ]
        with redirect_stderr(log), OllamaClient(transport=httpx.MockTransport(lambda _: responses.pop(0))) as model:
            runtime = answer(self.index, "如何识别故障？", self.hits, FixtureCounter(), model, debug=True)
            schema = answer(self.index, "如何识别故障？", self.hits, FixtureCounter(), model, debug=True)
        self.assertEqual((runtime["reason"], runtime["error"]["stage"], runtime["error"]["http_status"]),
                         ("model_runtime_error", "generation", 503))
        self.assertEqual(runtime["error"]["original_type"], "HTTPStatusError")
        self.assertEqual(runtime["error"]["url"], "http://127.0.0.1:11434/api/chat")
        self.assertEqual((schema["reason"], schema["error"]["http_status"]), ("structured_output_error", 200))
        self.assertEqual(schema["error"]["schema_validation"]["keyword"], "enum")
        self.assertEqual(schema["error"]["schema_validation"]["path"], ["evidence_signal"])
        self.assertNotIn(private, log.getvalue())
        self.assertNotIn(private, json.dumps(schema["error"]))

    def test_replay_validates_catalog_and_never_uses_changed_excerpt(self):
        original = [{**row, "score": 0.7} for row in self.hits]
        self.assertEqual(replay_hits({"hits": original}, self.rows), original)
        changed = [*original]
        changed[0] = {**changed[0], "text": "mismatched"}
        with self.assertRaisesRegex(ValueError, "verified chunk catalog"):
            replay_hits({"hits": changed}, self.rows)

    def test_vector_checks_and_cache_reuse(self):
        first = MockEncoder()
        value = encode_cached(self.root, first, ["probe", "probe"])
        self.assertEqual(first.stats["texts"], 1)
        second = MockEncoder()
        self.assertEqual(encode_cached(self.root, second, ["probe"]), value[:1])
        self.assertEqual(second.stats["texts"], 0)
        for invalid in ([1.0], [0.0] * SIZE, [float("nan")] * SIZE):
            with self.assertRaises(ValueError):
                valid_vector(invalid)

    def test_retrieval_metrics_are_label_bound(self):
        rows = [{"question_id": "q", "hits": [{"rank": 2, "evidence_ids": ["page-1"]}]}]
        self.assertIsNone(retrieval_scores(rows, {})["MRR"])
        self.assertEqual(retrieval_scores(rows, {"q": ["page-1", "page-2"]})["Recall@K"], 0.5)
        self.assertEqual(retrieval_scores(rows, {"q": ["page-1"]})["MRR"], 0.5)

    @unittest.skipUnless(find_spec("qdrant_client"), "qdrant-client is required for actual local storage")
    def test_qdrant_reopen_query_dedup_and_incremental(self):
        encoder = MockEncoder()
        self.assertEqual(build_index(self.root, encoder, self.report, self.rows)["points"], len(self.rows))
        self.assertEqual(build_index(self.root, encoder, self.report, self.rows)["last_build"]["upserted"], 0)
        with open_qdrant(self.root) as client:
            index = DenseIndex(self.root, client, encoder, self.report, self.rows)
            self.assertEqual(index.verify_offline()["points"], len(self.rows))
            self.assertTrue(index.retrieve("probe", filters={"version_id": VERSION}))
            self.assertFalse(index.retrieve("probe", filters={"version_id": "missing"}))
        first_key = next(iter(self.rows))
        reduced = {first_key: self.rows[first_key]}
        report = {**self.report, "chunks_sha256": "modified-catalog-fixture"}
        result = build_index(self.root, encoder, report, reduced)
        self.assertEqual(result["last_build"]["removed"], len(self.rows) - 1)
        with open_qdrant(self.root) as client:
            index = DenseIndex(self.root, client, encoder, report, reduced)
            self.assertEqual(list(index.expected), [point_id(first_key)])
            self.assertEqual(read_json(self.root / "index_manifest.json")["points"], 1)
