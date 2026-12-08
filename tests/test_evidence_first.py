import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ingestion.storage import write_jsonl
from scientific_rag.answer import INPUT, tokens
from scientific_rag.evidence_first import evidence_registry, generation_prompt, run_evidence_first
from scientific_rag.evidence_first_recheck import archive_inputs, recheck
from test_scientific_rag import FixtureCounter, MockModel
import test_scientific_rag as fixtures


class EvidenceFirstTests(unittest.TestCase):
    def setUp(self):
        fixture = fixtures.ScientificRAGTests("test_answer_with_bound_citations_or_fail_closed")
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.index, self.hits = fixture.index, fixture.hits
        self.count = FixtureCounter()

    def run_layer(self, layer, responses, *, question="如何识别故障？", hits=None):
        return run_evidence_first(self.index, question, self.hits if hits is None else hits,
                                  self.count, MockModel(responses), layer=layer)

    def test_registry_preserves_rank_and_cross_page_offsets(self):
        a, skipped = evidence_registry(self.index, "如何识别故障？", self.hits + self.hits, self.count)
        b, _ = evidence_registry(self.index, "如何识别故障？", self.hits, self.count)
        self.assertEqual(a, b)
        self.assertEqual(skipped["duplicate"], sum(len(hit["unit_sizes"]) for hit in self.hits))
        self.assertEqual(a[0]["citation_id"], "E01")
        self.assertEqual([source["page_number"] for source in a[0]["sources"]], [1, 2])
        for record in a[0]["sources"]:
            self.assertGreater(record["char_end"], record["char_start"])
            self.assertTrue(record["url"].endswith(f'#page={record["page_number"]}'))
            self.assertTrue(record["pdf_sha256"])
        self.assertLessEqual(tokens(self.count, generation_prompt("如何识别故障？", a)), INPUT - 768)

    def test_layers_are_independent_and_c_keeps_unverified_generation(self):
        baseline = self.run_layer("A", [{"status": "answer", "answer": "重复测量可识别故障。"}])
        self.assertEqual((baseline["layer"], baseline["verification_status"], baseline["citations"]),
                         ("A", "unverified", []))
        generation = {"claims": [{"text": "重复测量可识别故障。", "evidence": ["E01"]}]}
        candidate = self.run_layer("B", [generation])
        self.assertEqual((candidate["status"], candidate["verification_status"], candidate["citations"]),
                         ("candidate", "unverified", []))
        self.assertNotIn("answer", candidate)
        self.assertEqual([call["role"] for call in candidate["calls"]], ["generate"])

        class InspectModel(MockModel):
            def structured(self, prompt, schema, **kwargs):
                if "coverage" in schema["properties"]:
                    body = json.loads(prompt[1]["content"])
                    assert set(body["evidence"]) == {"E01"}
                    assert body["evidence"]["E01"]["paper"]
                    assert body["claims"][0]["evidence"] == ["E01"]
                    assert set(schema["properties"]["claims"]["items"]["properties"]) == {
                        "unit", "relation", "support", "condition",
                    }
                return super().structured(prompt, schema, **kwargs)

        receipt = {"coverage": "complete", "claims": [
            {"unit": 1, "support": "direct", "relation": "entailed", "condition": "not_applicable"},
        ]}
        result = run_evidence_first(self.index, "如何识别故障？", self.hits, self.count,
                                    InspectModel([generation, receipt]), layer="C")
        self.assertEqual((result["status"], result["verification_status"], result["review_status"]),
                         ("answer", "model_verified", "model_screened"))
        self.assertEqual(result["candidate"], candidate["candidate"])
        self.assertEqual(result["citations"], candidate["candidate"]["citations"])
        self.assertIn("[E01]", result["answer"])

    def test_bad_ids_and_source_tampering_fail_closed(self):
        for claim in ({"text": "重复测量可识别故障。", "evidence": ["E99"]},
                      {"text": "重复测量可识别故障。[E01]", "evidence": ["E01"]},
                      {"text": "重复测量可识别故障。该设备由验证者控制。", "evidence": ["E01"]}):
            with self.subTest(claim=claim):
                result = self.run_layer("B", [{"claims": [claim]}])
                self.assertEqual((result["status"], result["citations"]), ("error", []))
        hit = self.hits[0]
        forged = {**hit, "refs": [{**r, "text": "forged source"} for r in hit["refs"]]}
        result = self.run_layer("C", [], hits=[forged])
        self.assertEqual((result["status"], result["calls"], result["citations"]), ("refused", [], []))
        self.assertIn("QUOTE_TEXT_MISMATCH", result["registry_skipped"])

    def test_conflict_numeric_and_missing_conditions_are_not_published(self):
        cases = [
            ("在对抗场景下，验证者控制制备设备。", "conflict", "complete", "CLAIM_UNSUPPORTED"),
            ("重复测量49轮可识别故障。", "direct", "not_applicable", "NUMERIC_EVIDENCE_MISMATCH"),
            ("重复测量可识别故障。", "direct", "missing", "CONDITIONS_UNCONFIRMED"),
            ("只在固定读出模型下才能识别故障。", "direct", "not_applicable", "CONDITIONS_UNCONFIRMED"),
        ]
        for text, support, condition, problem in cases:
            with self.subTest(problem=problem):
                gen = {"claims": [{"text": text, "evidence": ["E01"]}]}
                receipt = {"coverage": "complete", "claims": [
                    {"unit": 1, "support": support, "relation": "conflict" if support == "conflict" else "entailed",
                    "condition": condition},
                ]}
                result = self.run_layer("C", [gen, receipt])
                self.assertEqual((result["status"], result["verification_status"], result["citations"]),
                                 ("refused", "unverified", []))
                self.assertIn(problem, result["verification"]["reasons"])
                self.assertTrue(result["candidate"]["citations"])

    def test_empty_out_of_domain_and_supported_partial(self):
        empty = self.run_layer("C", [{"claims": []}], question="该年的股票指数收盘点位是多少？")
        self.assertEqual((empty["status"], empty["reason"], empty["citations"]),
                         ("refused", "insufficient_evidence_candidate", []))
        self.assertEqual([call["role"] for call in empty["calls"]], ["generate"])
        gen = {"claims": [{"text": "重复测量可识别故障。", "evidence": ["E01"]}]}
        receipt = {"coverage": "partial", "claims": [
            {"unit": 1, "support": "direct", "relation": "entailed", "condition": "not_applicable"},
        ]}
        partial = self.run_layer("C", [gen, receipt])
        self.assertEqual((partial["status"], partial["verification_status"]), ("partial", "model_verified"))

    def test_verification_requires_every_unit_once(self):
        gen = {"claims": [{"text": "重复测量可识别故障。", "evidence": ["E01"]},
                          {"text": "读出模型保持固定。", "evidence": ["E01"]}]}
        vote = {"unit": 1, "support": "direct", "relation": "entailed", "condition": "not_applicable"}
        result = self.run_layer("C", [gen, {"coverage": "complete", "claims": [vote, vote]}])
        self.assertEqual((result["status"], result["reason"], result["citations"]),
                         ("error", "verifier_coverage_error", []))
        self.assertEqual(len(result["candidate"]["claims"]), 2)

    def test_critical_relation_failure_overrules_direct_vote(self):
        gen = {"claims": [
            {"text": "供应商控制测量设备。", "evidence": ["E01"]},
            {"text": "重复测量可识别故障。", "evidence": ["E01"]},
        ]}
        common = {"support": "direct", "condition": "complete"}
        for relation, issue in (
            ("missing", "CLAIM_UNSUPPORTED"), ("conflict", "CLAIM_UNSUPPORTED"),
            ("uncertain", "CLAIM_UNCERTAIN"),
        ):
            with self.subTest(relation=relation):
                receipt = {"coverage": "complete", "claims": [
                    {"unit": 1, "relation": relation, **common},
                    {"unit": 2, "relation": "entailed", **common},
                ]}
                result = self.run_layer("C", [gen, receipt])
                self.assertEqual((result["status"], result["reason"], result["citations"]),
                                 ("refused", "citation_verification_failed", []))
                findings = result["verification"]
                self.assertEqual(findings["supported_units"], 1)
                self.assertIn(issue, findings["reasons"])
                self.assertIn(f"RELATION_{relation.upper()}", findings["reasons"])
                self.assertEqual(findings["claims"][0]["model_support"], "direct")
                self.assertEqual(findings["claims"][0]["relation"], relation)

    def test_verifier_schema_requires_relation_even_for_direct(self):
        gen = {"claims": [{"text": "供应商控制测量设备。", "evidence": ["E01"]}]}
        old = {"coverage": "complete", "claims": [
            {"unit": 1, "support": "direct", "condition": "complete"},
        ]}
        result = self.run_layer("C", [gen, old])
        self.assertEqual((result["status"], result["reason"], result["citations"]),
                         ("error", "structured_output_error", []))
        self.assertEqual(result["error"]["schema_validation"]["keyword"], "required")

    def test_archive_recheck_sends_only_one_verifier_and_preserves_input(self):
        question = "如何识别故障？"
        model_id = {"model": "qwen3.5:9b", "model_revision": "test-only"}
        gen = {"claims": [{"text": "重复测量可识别故障。", "evidence": ["E01"]}]}
        receipt = {"coverage": "complete", "claims": [
            {"unit": 1, "support": "direct", "relation": "entailed", "condition": "not_applicable"},
        ]}
        original = self.run_layer("C", [gen, receipt])
        catalog = {hit["chunk_id"]: hit for hit in self.hits}
        posts = []

        class Client(MockModel):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def identity(self):
                return model_id

            def structured(self, prompt, schema, **kwargs):
                self_body = json.loads(prompt[1]["content"])
                posts.append(self_body)
                assert "coverage" in schema["properties"]
                return super().structured(prompt, schema, **kwargs)

        with TemporaryDirectory() as directory:
            source, output = [Path(directory) / name for name in ("ask_C_fixture.jsonl", "recheck.json")]
            row = {"question": question, "snapshot_id": self.index.snapshot,
                   "hits": list(catalog), "model": model_id, "prediction": original}
            write_jsonl(source, [row])
            before = source.read_bytes()
            with patch("scientific_rag.evidence_first_recheck.OllamaClient", return_value=Client([receipt])) as client:
                result, cached = recheck(source, output, self.index, catalog, self.count)
                self.assertFalse(cached)
                repeated, cached = recheck(source, output, self.index, catalog, self.count)
                self.assertTrue(cached)
                self.assertEqual(repeated, result)
                client.assert_called_once()
            self.assertEqual(source.read_bytes(), before)
            out = result["prediction"]
            self.assertEqual(out["status"], "answer")
            self.assertEqual(out["candidate"], original["candidate"])
            self.assertEqual([call["role"] for call in out["calls"]], ["verify"])
            self.assertEqual(len(posts), 1)
            self.assertEqual(list(posts[0]["evidence"]), ["E01"])
            row["prediction"]["evidence_registry"][0]["text"] = "Forged"
            write_jsonl(source, [row])
            with self.assertRaisesRegex(ValueError, "registry differs"):
                archive_inputs(source, self.index, catalog, self.count)
            with self.assertRaisesRegex(ValueError, "archive differs"):
                recheck(source, output, self.index, catalog, self.count)
