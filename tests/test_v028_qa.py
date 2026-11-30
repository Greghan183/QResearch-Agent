import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import httpx

from ingestion.campaign_quality import qsv_scope, validate_campaign
from ingestion.parsers.schema import fingerprint
from ingestion.task_queue import TaskQueue
from llm_client import ModelError, OllamaClient
from qa_generation.evidence_selector import source_valid, work_split
from qa_generation.pipeline import BudgetExceeded, budget, read_reviews, request, review_binding
from qa_generation.quality import (DRAFT, INDEXED_DRAFT, bind_quotes, deduplicate, parse_response,
                                   numbers, validate)


def source(evidence="e1", review="unreviewed"):
    return {"evidence_id": evidence, "kind": "research_method", "text": "The decoder rejects two events when the wait is 3 ms.",
            "review_status": review}


def draft():
    return {"question": "该解码器在什么时间条件下拒绝事件？", "answer": "等待时间为3 ms时拒绝事件。",
            "answerable": True, "difficulty": "intermediate", "question_type": "algorithm_description",
            "mathematical_conditions": [], "refusal_reason": "", "key_claims": [
                {"claim": "等待时间为3 ms时拒绝事件。", "evidence_slot": 1,
                 "quote": "The decoder rejects two events when the wait is 3 ms."}]}


class DeterministicQualityTests(unittest.TestCase):
    def test_schema_rejects_invalid_json_schema_and_duplicate_keys(self):
        with self.assertRaises(ValueError):
            parse_response({"text":'{"answer": "first", "answer": "second"}',"done":True}, DRAFT)
        with self.assertRaises(Exception) as error:
            parse_response({"text":"{}","done":True}, DRAFT)
        self.assertEqual(type(error.exception).__name__, "ValidationError")
        with self.assertRaises(ValueError):
            parse_response({"text":json.dumps(draft()),"done":True,"done_reason":"length"}, DRAFT)

    def test_exact_evidence_and_index_binding(self):
        sample = draft()
        sample["key_claims"][0].pop("quote")
        sample["key_claims"][0]["quote_slot"] = 1
        parsed = parse_response({"text":json.dumps(sample),"done":True}, INDEXED_DRAFT)
        self.assertEqual(validate(bind_quotes(parsed, [source()]), [source()], []), [])
        sample["key_claims"][0]["quote_slot"] = 2
        with self.assertRaisesRegex(ValueError, "Unknown quote"):
            bind_quotes(sample, [source()])

    def test_numbers_units_math_and_protected_questions(self):
        item = draft()
        item["answer"] = "等待时间为3 μs时拒绝事件。"
        self.assertIn("answer_numeric_or_unit", validate(item, [source()], []))
        self.assertEqual(numbers("3 μs 与 2 GHz"), {"3μs","2ghz"})
        item["mathematical_conditions"] = ["t<3"]
        self.assertIn("unverified_math", validate(item, [source()], []))
        self.assertNotIn("unverified_math", validate(item, [source(review="verified")], []))
        protected = [{"question":item["question"],"reference_answer":"一条不同参考答案"}]
        self.assertIn("baseline_overlap", validate(item, [source()], protected))

    def test_cross_paper_requires_both_sources(self):
        item = draft()
        other = {**source("e2"),"text":"The comparison method uses repeated calibrations."}
        self.assertIn("missing_source_relation",validate(item,[source(),other],[]))
        item["key_claims"].append({"claim":"对照方法重复校准量子比特。","evidence_slot":2,"quote":other["text"]})
        self.assertNotIn("missing_source_relation",validate(item,[source(),other],[]))
        item["key_claims"][1]["quote"] = "The decoder rejects two events"
        self.assertIn("quote_not_grounded",validate(item,[source(),other],[]))

    def test_dedup_and_condition_preservation(self):
        one = {**draft(),"qa_id":"one","evidence_ids":["e1"]}
        exact = {**one,"qa_id":"duplicate","question":one["question"]+"？"}
        near = {**one,"qa_id":"near","question":"解码器在什么时间条件下会拒绝事件？"}
        different = {**one,"qa_id":"different","answer":"等待时间为5 ms时拒绝事件。"}
        accepted, rejected, signals = deduplicate([one, exact, near, different])
        self.assertEqual([r["qa_id"] for r in accepted],["one","different"])
        self.assertEqual({r["qa_id"] for r in rejected},{"duplicate","near"})
        self.assertEqual(signals.get("exact"),1)

    def test_group_work_alias_and_source_origin(self):
        works = [
            {"work_id":"one","arxiv_base_id":"2410.12551","normalized_doi":"10.1/example","title":"QSV"},
            {"work_id":"other","arxiv_base_id":"2410.12405","normalized_doi":"10.1/example","title":"Revised QSV"},
        ]
        result, ids = work_split(works,[{"source":"https://arxiv.org/abs/2410.12551v1"}], 28)
        self.assertEqual(result,{"one":"held_out","other":"held_out"})
        self.assertEqual(ids,["2410.12551"])
        valid = {"source_url":"https://arxiv.org/abs/2410.12551v1","version_id":"2410.12551v1",
                 "artifact_sha256":"0"*64}
        self.assertTrue(source_valid(valid))
        self.assertFalse(source_valid({**valid,"version_id":"2410.12551v2"}))
        self.assertFalse(source_valid({**valid,"source_url":"https://example.org/abs/2410.12551v1"}))


class DurableInferenceTests(unittest.TestCase):
    def test_real_http_contract_with_mocked_response_and_loopback_check(self):
        def reply(req):
            self.assertTrue(str(req.url).startswith("http://127.0.0.1:11434/"))
            if req.url.path == "/api/version":
                return httpx.Response(200,json={"version":"1.2.3"})
            if req.url.path == "/api/tags":
                return httpx.Response(200,json={"models":[{"name":"qwen3.5:9b","digest":"a"*64,"size":4}]})
            config = json.loads(req.content)
            self.assertFalse(config["think"])
            self.assertEqual(config["format"], DRAFT)
            return httpx.Response(200,json={"message":{"content":json.dumps(draft())},"done":True,
                                           "model":"qwen3.5:9b","prompt_eval_count":12,"eval_count":3})
        with OllamaClient(transport=httpx.MockTransport(reply)) as client:
            self.assertEqual(client.identity()["model_revision"],"a"*64)
            raw = client.structured([],DRAFT,seed=1,context=4096,output_tokens=32)
            self.assertEqual(raw["input_tokens"],12)
            self.assertEqual(parse_response(raw,DRAFT),draft())
        with self.assertRaisesRegex(ValueError,"loopback"):
            OllamaClient(endpoint="http://test.example:11434")
        with self.assertRaisesRegex(ValueError,"locally installed"):
            OllamaClient(model_name="test:cloud")

    def test_timeout_and_no_redirect(self):
        def timeout(req):
            raise httpx.ReadTimeout("fixture",request=req)
        for handler in (timeout, lambda _r: httpx.Response(307, headers={"Location":"https://example.org/"})):
            with OllamaClient(transport=httpx.MockTransport(handler)) as client:
                with self.assertRaises(ModelError):
                    client.identity()

    def test_budget_is_atomic_and_retry_is_bounded(self):
        with TemporaryDirectory() as temp, TaskQueue(Path(temp)/"t.db", now=lambda:10) as queue:
            budget(queue,{"max_calls":2,"max_tokens":10},7)
            with self.assertRaises(BudgetExceeded):
                budget(queue,{"max_calls":2,"max_tokens":10},7)
            self.assertEqual(queue.used("qa_calls_reserved"),1)
            self.assertEqual(queue.used("qa_token_ceiling_reserved"),7)
            task = queue.add("GENERATE_GROUNDED_QA","input","conf",max_attempts=1)
            item = queue.claim("worker",task_id=task)
            self.assertEqual(queue.finish(item,"RETRYABLE_FAILED"),"PERMANENT_FAILED")
            self.assertIsNone(queue.claim("worker",task_id=task))

    def test_recover_raw_response_without_call_and_reject_modified_receipt(self):
        class Fake:
            calls = 0
            def structured(self,*_,**__):
                self.calls += 1
                return {"text":"ok"}
        client = Fake()
        with TemporaryDirectory() as temp, TaskQueue(Path(temp)/"t.db") as queue:
            root = Path(temp)
            task = queue.add("GENERATE_GROUNDED_QA","input","conf")
            item = queue.claim("worker",task_id=task)
            setup = {"max_calls":1,"max_tokens":10000,"context":100,"seed":4}
            self.assertEqual(request(root,queue,setup,client,item,"draft",[],DRAFT,32),{"text":"ok"})
            self.assertEqual(request(root,queue,setup,None,item,"draft",[],DRAFT,32),{"text":"ok"})
            self.assertEqual(client.calls,1)
            receipt = next(root.glob("raw/*/draft.json"))
            tampered = json.loads(receipt.read_text())
            tampered["response"]["text"] = "new"
            receipt.write_text(json.dumps(tampered))
            with self.assertRaisesRegex(ValueError,"integrity"):
                request(root,queue,setup,None,item,"draft",[],DRAFT,32)

    def test_review_checksum_is_bound_to_current_content(self):
        row = {**draft(),"qa_id":"qa-1"}
        edit = {**row,"question":"编辑后的问题是否仍适用？"}
        review = {"qa_id":"qa-1","binding_sha256":review_binding(row),"decision":"correct",
                  "evidence_supported":True,"reviewer":"fixture-reviewer"}
        with TemporaryDirectory() as temp:
            path = Path(temp)/"r.jsonl"
            path.write_text(json.dumps(review)+"\n",encoding="utf-8")
            self.assertEqual(read_reviews(path,{"qa-1":row})["qa-1"],review)
            with self.assertRaisesRegex(ValueError,"bind"):
                read_reviews(path,{"qa-1":edit})


class CorpusStageTests(unittest.TestCase):
    def test_qsv_and_qec_overlap_requires_direct_evidence(self):
        self.assertEqual(qsv_scope({"topic_scores":{"state_verification":8}}),"STATE_VERIFICATION")
        direct = {"topic_scores":{"qsv":8},"matches":{"qsv":{"title":["subspace verification"]}}}
        self.assertEqual(qsv_scope(direct),"QSV_CORE")
        self.assertEqual(qsv_scope({**direct,"topic_scores":{"qsv":8,"stabilizer":7}}),"QEC_QSV_INTERSECTION")

    def test_extended_limits_require_a_separate_stage(self):
        from types import SimpleNamespace
        with self.assertRaisesRegex(ValueError,"distinct campaign"):
            validate_campaign(SimpleNamespace(root=Path("historical"),seed_snapshot=None), [])
