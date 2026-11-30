"""Regression assertions over real archived QA and local region/claim fixtures."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ingestion.parsers.schema import fingerprint
from ingestion.task_queue import TaskQueue
from qa_generation.admission import (admission_preflight, answer_units, body_fragments, evaluate, policy_index,
                                    quote_support_risks, reference_reasons, region_reasons, span_ref)
from qa_generation.compare_feedback import arm, comparison_gate
from qa_generation.pipeline import current_qa_checks
from qa_generation.quality import attach, concise_draft
from qa_generation.review_feedback import AB_SNAPSHOT
from qa_generation.validation_fix import (ARCHIVE, archived, body_slots, compact_bindings, offline_rows,
                                          same_passage)


class LocalAdmissionRules(unittest.TestCase):
    def test_inline_citations_and_appendix_survive_bibliography(self):
        text=("We measured logical faults [7] under independently drawn noise.\n\n"
              "[1] J. Author. Surface code. Physical Review A, 10(1):1020, 2021.\n"
              "[2] A. Author. Quantum codes. PRX Quantum, 2(2):0500, 2022.\n\n"
              "Appendix A. Results\nThe appendix derives the scaling law under a stated assumption.")
        self.assertEqual(region_reasons(text,0,text.index("\n")),set())
        self.assertIn("REFERENCE_POLLUTION",region_reasons(text,text.index("Surface"),text.index("Appendix")))
        self.assertEqual(region_reasons(text,text.index("The appendix"),len(text)),set())

    def test_inline_acknowledgments_funding_and_toc_are_local(self):
        text=("The protocol uses repeated syndrome measurements.\n"
              "Acknowledgments. The authors would like to thank the team.\nThis work was funded by a grant.\n"
              "Appendix A. Method\nThe decoder is measured using two channels.\n"
              "Table of Contents\nIntroduction ........ 2")
        self.assertNotIn("ACKNOWLEDGEMENT_POLLUTION",region_reasons(text,0,text.index("\n")))
        self.assertIn("ACKNOWLEDGEMENT_POLLUTION",region_reasons(text,text.index("This work"),text.index("Appendix")))
        self.assertEqual(region_reasons(text,text.index("The decoder"),text.index("Table of Contents")),set())
        self.assertIn("TOC_POLLUTION",region_reasons(text,text.index("Introduction"),len(text)))

    def test_mixed_passage_preserves_clean_neighboring_offsets(self):
        first="We measured the logical error probability with independently seeded readout noise and a fixed syndrome schedule."
        second="The appendix explains the implementation of syndrome extraction and how readout errors were handled in the experiment."
        text=first+"\nAcknowledgments. The authors would like to thank a sponsor.\nAppendix A. Methods\n"+second

        class MixedPage:
            evidence={"page":{"evidence_scope":"pdf_text","text":text}}
            works={"work":{"title":"Example paper"}}

            def resolve(self, ref):
                self.assert_consistent(ref)
                return ref

            def assert_consistent(self, ref):
                if ref["text"]!=text[ref["char_start"]:ref["char_end"]]:
                    raise ValueError("Inconsistent exact text")

            def make_ref(self, record, start, end):
                return {"evidence_id":"page","work_id":"work","char_start":start,"char_end":end,
                        "text":text[start:end]}

        index=MixedPage()
        ref=index.make_ref(index.evidence["page"],0,len(text))
        fragments=body_fragments(index,ref)
        self.assertEqual(len(fragments),2)
        self.assertEqual(fragments[0]["text"],first)
        self.assertIn(second,fragments[1]["text"])
        self.assertFalse(any("acknowledgments" in x["text"].lower() for x in fragments))

    def test_quantity_units_are_verified(self):
        unit=answer_units("等待 3 微秒。")[0]
        self.assertIn("NUMERIC_UNIT_MISMATCH",quote_support_risks(unit,[{"text":"The delay is 3 ms."}]))
        self.assertNotIn("NUMERIC_UNIT_MISMATCH",quote_support_risks(unit,[{"text":"The delay is 3 microseconds."}]))

    def test_exact_answer_ranges_and_unique_output_ids(self):
        answer="将校验更新按层索引并随机化层更新顺序，且无需后处理。"
        units=answer_units(answer)
        self.assertEqual(len(units),3)
        self.assertTrue(all(answer[u["answer_char_start"]:u["answer_char_end"]]==u["answer_span"] for u in units))
        slot=[[{"text":"No post-processing."}]]
        one={"unit":1,"slots":[1],"support":"s","reason_code":"DIRECT"}
        with self.assertRaisesRegex(ValueError,"Duplicate answer"):
            compact_bindings({"claims":[one,one]},units,slot)
        with self.assertRaisesRegex(ValueError,"outside verifier"):
            compact_bindings({"claims":[{**one,"slots":[3]}]},units,slot)


@unittest.skipUnless((ARCHIVE/"qa_comparison_samples.jsonl").is_file(),"V0.2.9 archived experiment is required")
class ActualCandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index=policy_index(AB_SNAPSHOT.resolve())
        rows,cls.plan=archived()
        cls.pairs={r["group_id"]:r for r in rows}
        cls.results={(r["group_id"],r["arm"]):r["admission"] for r in offline_rows(cls.index,rows,cls.plan)}

    def case(self,number,tag="B"):
        return self.results[(f"pair-{number:02d}",tag)]

    def test_funding_and_reference_positive_looking_candidates_are_isolated(self):
        for n,code in ((10,"ACKNOWLEDGEMENT_POLLUTION"),(11,"REFERENCE_POLLUTION"),(29,"ACKNOWLEDGEMENT_POLLUTION")):
            with self.subTest(n=n):
                result=self.case(n)
                self.assertNotEqual(result["status"],"admitted")
                self.assertIn(code,result["reasons"])

    def test_cryptographic_leakage_review_is_distinct_from_physical_leakage(self):
        self.assertEqual(self.case(22)["status"],"needs_topic_review")
        normal=self.plan["pair-03"]["legacy"]
        other={"question":"如何处理量子比特泄漏？","answer":"需要考虑量子态。"}
        self.assertNotIn("NEEDS_TOPIC_REVIEW",admission_preflight(self.index,other,[normal]))

    def test_comparison_must_gate_candidate_before_model_and_when_resumed(self):
        sample=self.plan["pair-11"]
        old=self.pairs["pair-11"]["arms"]["B"]
        blocked=arm(None,None,None,None,"B",sample,self.index,[])
        self.assertIn("REFERENCE_POLLUTION",blocked["flags"])
        replayed=comparison_gate(self.index,sample,"B",old)
        self.assertEqual(old["status"],"admitted")
        self.assertEqual(replayed["status"],"not_admitted")
        self.assertIn("REFERENCE_POLLUTION",replayed["admission"]["reasons"])
        self.assertTrue(comparison_gate(self.index,sample,"A",old)["experiment_only"])

    def test_specific_claims_and_uncovered_claims_are_separate(self):
        old=self.case(1)
        self.assertIn("CLAIM_QUOTE_MISMATCH",old["reasons"])
        missing=next(c for c in old["claims"] if "无需后处理" in c["answer_span"])
        self.assertEqual(missing["reason_codes"],["UNCOVERED_ANSWER_FACT"])
        self.assertIn("UNCOVERED_ANSWER_FACT",self.case(16)["reasons"])
        self.assertIn("MATH_OBJECT_MISMATCH",self.case(16)["reasons"])

    def test_extraneous_claim_advice_does_not_count_as_a_supported_fact(self):
        result=self.case(27)
        self.assertTrue(any("LLR" in r["claim"] for r in result["extraneous_claims"]))
        self.assertEqual(result["answer_units"],len(result["claims"]))
        self.assertTrue(all("LLR" not in r["answer_span"] for r in result["claims"]))
        self.assertTrue(any("Classical shadows" in r["claim"] for r in self.case(2)["extraneous_claims"]))

    def test_snr_excerpt_gets_a_new_id_hash_and_source_range(self):
        old=self.case(18)
        self.assertIn("TRUNCATED_QUOTE",old["reasons"])
        sample=self.plan["pair-18"]
        anchors=body_slots(self.index,sample,same_passage(self.index,sample))
        full=next(r for g in anchors for r in g if "SNR is smaller than 1" in r["text"])
        self.assertNotEqual(full["evidence_id"],sample["anchor"]["evidence_id"])
        self.assertNotEqual(full["content_hash"],sample["anchor"]["content_hash"])
        self.assertEqual(full["parent_evidence_id"],sample["anchor"]["evidence_id"])
        self.assertEqual(reference_reasons(self.index,full),set())
        self.assertIn("EVIDENCE_PROVENANCE_MISMATCH",reference_reasons(self.index,{**full,"char_end":full["char_end"]-1}))

    def test_scope_and_modality_checks_hold_real_historical_failures(self):
        for n,code in ((6,"NECESSITY_OVERGENERALIZATION"),(15,"UNSUPPORTED_MECHANISM"),
                       (19,"SCOPE_OVERGENERALIZATION"),(26,"APPROXIMATION_OVERGENERALIZATION")):
            with self.subTest(n=n):
                self.assertIn(code,self.case(n)["reasons"])

    def test_math_sources_without_manual_verification_stay_blocked(self):
        ref=self.plan["pair-03"]["legacy"]
        qa={"question":"什么条件成立？","answer":"设 ε≤0.1。"}
        self.assertIn("UNVERIFIED_MATH",admission_preflight(self.index,qa,[ref]))

    def test_positive_body_receipt_can_admit_under_current_deterministic_policy(self):
        self.assertEqual(self.case(3)["status"],"admitted")
        qa=self.pairs["pair-03"]["arms"]["B"]
        ref=self.plan["pair-03"]["anchor"]
        out=evaluate(self.index,qa,[ref],[],validation_method="fixture")
        self.assertEqual(out["status"],"needs_review")
        self.assertIn("UNCOVERED_ANSWER_FACT",out["reasons"])

    def test_resume_rechecks_production_ledger_before_export(self):
        sample=self.plan["pair-11"]
        ref=sample["legacy"]
        qa=self.pairs["pair-11"]["arms"]["B"]
        draft=concise_draft({"question":qa["question"],"answer":qa["answer"]},ref)
        record=attach(draft,[ref],self.index.snapshot,{"model":"fixture","model_revision":"a"*64},"conf",0)
        screen={name:True for name in ("supported","conditions_complete","numerics_correct","clear_and_distinct")}
        with TemporaryDirectory() as sandbox:
            root=Path(sandbox)
            with TaskQueue(root/"tasks.db") as queue:
                key=queue.add("GENERATE_GROUNDED_QA","fixture","fixture")
                task=queue.claim("fixture",task_id=key)
                queue.finish(task,"SUCCEEDED",result={"qa":record,"screen":screen,"verified_artifact":fingerprint(record)})
            accepted,rejected,_,_=current_qa_checks(root,{"snapshot_path":str(AB_SNAPSHOT)},[[ref]],[])
            self.assertEqual(accepted,[])
            self.assertIn("REFERENCE_POLLUTION",rejected[0]["flags"])
