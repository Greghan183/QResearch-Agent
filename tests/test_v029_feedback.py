import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ingestion.storage import write_jsonl
from qa_generation.evidence_context import EvidenceIndex, anchor_text, section_flags, span_segments
from qa_generation.quality_feedback import bind_claims, classification, content_flags, dedup_signal
from qa_generation.review_feedback import PILOT_DS, PILOT_SNAPSHOT, pilot, read_jsonl, validate_reviews
from qa_generation.review_page import json_for_script, prepare_blind
from qa_generation.revise_feedback import historical_signals, prepare


class EvidenceQualityTests(unittest.TestCase):
    def test_bibliography_same_page_keeps_body_and_appendix(self):
        text = ("We show a mechanism with the discussion in [2].\nReferences\n[1] J. Smith, Phys. Rev. A (2024).\n"
                "Appendix A. Additional results\nThis appendix derives the physical mechanism.")
        self.assertEqual(section_flags(text,0,text.index("References")),set())
        start=text.index("[1]")
        self.assertEqual(section_flags(text,start,text.index("Appendix")),{"REFERENCE_POLLUTION"})
        self.assertEqual(section_flags(text,text.index("This appendix"),len(text)),set())

    def test_reference_abbreviation_does_not_split_method_claim(self):
        text=("Quantum gates may use process tomography (e.g. Ref. [3]) or gate set tomography. "
              "Multi-component effects can use a different method.")
        results=[text[a:b] for a,b in span_segments(text)]
        self.assertEqual(len(results),2)
        self.assertIn("Ref. [3]) or gate set tomography.",results[0])

    def test_distinguishes_difficulty_and_preserves_different_conditions(self):
        self.assertEqual(classification("什么是稳定子码？","用稳定子来定义。"),("concept_definition","beginner"))
        self.assertEqual(classification("ε 表示哪个参数？","公式在该条件下适用。")[1],"advanced")
        self.assertIsNone(dedup_signal({"question":"码距是多少？","answer":"在方案 A 中为 3。"},
                                       {"question":"码距是多少？","answer":"在方案 A 中为 5。"}))

    def test_tautology_and_modality_are_content_based(self):
        self.assertIn("QUESTION_ANSWER_TAUTOLOGY",content_flags(
            "如何通过横向门执行测量与逻辑门操作？","通过横向门执行测量与逻辑门操作。",[]))
        self.assertIn("MODALITY_ERROR",content_flags("该模型的系统错误如何变化？",
            "系统误差必然超过给出的界限。",["The error may exceed the indicated bound."]))

    def test_multiple_claim_anchors_remain_separate_and_out_of_range_is_rejected(self):
        screen={"claims":[{"claim":"量子位执行局部测量。","anchors":[1,2],"support":"supported","reason":"direct"}]}
        anchors=[[{"text":"Local measurements on a qubit","page_number":3}],
                 [{"text":"are used for the local procedure.","page_number":4}]]
        self.assertEqual([q["page_number"] for q in bind_claims(screen,anchors)[0]["quotes"]],[3,4])
        screen["claims"][0]["anchors"]=[3]
        with self.assertRaisesRegex(ValueError,"unknown anchor"):
            bind_claims(screen,anchors)

    def test_blind_export_does_not_embed_answer_key_or_markup(self):
        pair={"group_id":"pair-01","common_passage":"</script><text>",
              "evidence":{"version_id":"1234","page_number":1,"source_url":"https://arxiv.org","content_hash":"x"},
              "arms":{"A":{"question":"a","answer":"a","status":"admitted"},
                      "B":{"question":"b","answer":"b","status":"not_admitted"}}}
        visible,key=prepare_blind([pair])
        self.assertNotIn("left_pipeline",json.dumps(visible))
        self.assertNotIn("admitted",json.dumps(visible))
        self.assertNotIn("</script>",json_for_script(visible))
        self.assertEqual({key[0]["left_pipeline"],key[0]["right_pipeline"]},{"A","B"})


@unittest.skipUnless((PILOT_DS/"qa_dataset_manifest.json").is_file(),"frozen local V0.2.8 pilot is required")
class HistoricalPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original,cls.samples=pilot(PILOT_DS)
        cls.index=EvidenceIndex(PILOT_SNAPSHOT)
        cls.run_root=Path("local-runs/campaign-v029")

    def find(self, predicate):
        return next(r for r in self.original.values() if predicate(r))

    def test_real_bibliography_quote_and_real_table_are_detected(self):
        citation=self.find(lambda r:"Martin-Delgado" in r["question"] and "Homologi" in r["key_claims"][0]["quote"])
        self.assertIn("REFERENCE_POLLUTION",historical_signals(citation,self.index))
        table=self.find(lambda r:"Readout linewidth" in r["key_claims"][0]["quote"])
        self.assertIn("TABLE_STRUCTURE_LOSS",historical_signals(table,self.index))

    def test_real_missing_quantifier_and_distance_sign(self):
        complete=self.find(lambda r:"for all j" in r["key_claims"][0]["quote"] and "始终通过" in r["question"])
        self.assertIn("QUANTIFIER_ERROR",historical_signals(complete,self.index))
        misread=self.find(lambda r:"距离 -3 网格" in r["question"])
        self.assertIn("NUMERIC_ERROR",historical_signals(misread,self.index))

    def test_evidence_only_rebinding_keeps_original_text_and_uses_two_method_quotes(self):
        original=self.find(lambda r:"单个量子门和多个组件间" in r["question"])
        sample=self.samples[original["qa_id"]]
        item={"revision_kind":"revise_evidence","criteria_status":{"evidence_support":"missing"},
              "original_review":{"decision":"revise","review_order":sample["review_order"],
                                 "binding_sha256":sample["binding_sha256"]}}
        rebuilt=prepare(original,item,self.index,[])
        self.assertEqual(rebuilt["question"],original["question"])
        self.assertEqual(rebuilt["answer"],original["answer"])
        self.assertEqual(rebuilt["human_review_status"],"pending_reconfirmation")
        self.assertEqual(rebuilt["status"],"auto_admitted")
        claims=rebuilt["claim_evidence"]
        self.assertEqual(len(claims),2)
        self.assertIn("quantum process tomography",anchor_text(claims[0]["quotes"]))
        self.assertIn("randomized benchmarking",anchor_text(claims[1]["quotes"]))
        self.assertIn("CLAIM_QUOTE_MISMATCH",historical_signals(original,self.index))

    def test_real_review_keeps_missing_metrics_and_requires_binding(self):
        report_path=self.run_root/"human_review_import_report.json"
        if not report_path.is_file():
            self.skipTest("no imported user feedback on this machine")
        source=Path(json.loads(report_path.read_text(encoding="utf-8"))["source_path"])
        imported,report,consistency=validate_reviews(source,PILOT_DS)
        self.assertEqual((report["criteria_complete"],report["criteria_missing_records"],report["reviewer_missing"]),(10,90,100))
        self.assertEqual(consistency["binding_matches"],100)
        fast=next(x for x in imported if x["original_review"]["decision"]=="uncertain"
                  and x["original_review"]["revised_question"])
        self.assertEqual(fast["revision_kind"],None)
        with TemporaryDirectory() as tmp:
            bad=Path(tmp)/"bad.jsonl"
            raw=read_jsonl(source)
            raw[0]["binding_sha256"]="0"*64
            write_jsonl(bad,raw)
            with self.assertRaisesRegex(ValueError,"not bound"):
                validate_reviews(bad,PILOT_DS)
