"""Offline regression for the complete claim-binding wire contract."""

from copy import deepcopy
import json
from unittest import TestCase
from unittest.mock import patch

from jsonschema import Draft202012Validator

from qa_generation.validation_fix import compact_bindings, verify_generated, verifier_schema

MODEL = "qwen3.5:9b"
UNITS = [{"unit": i, "answer_span": str(i)} for i in range(1, 5)]
SLOTS = [[{"text": "fixture"}]]


def claim(unit, slots=None):
    return {"unit": unit, "slots": [1] if slots is None else slots, "support": "s", "reason_code": "DIRECT"}


def receipt(claims, conditions="complete"):
    return {"model": MODEL, "done": True, "done_reason": "stop",
            "text": json.dumps({"claims": claims, "conditions": conditions})}


class CompleteBindingsTest(TestCase):
    def test_wire_enforces_expected_count(self):
        checker = Draft202012Validator(verifier_schema(4, 1, require_complete=True))
        for n in (0, 1, 2, 3, 5):
            with self.subTest(n=n):
                self.assertFalse(checker.is_valid({"claims": [claim(1)]*n, "conditions":"complete"}))
        self.assertTrue(checker.is_valid({"claims": [claim(x) for x in (4, 1, 3, 2)], "conditions":"complete"}))

    def test_missing_id_fails_binding(self):
        with self.assertRaisesRegex(ValueError, "Missing answer units"):
            compact_bindings({"claims":[claim(3), claim(4)]}, UNITS, SLOTS, require_complete=True)

    def test_duplicate_extra_out_of_range_and_bad_slots_fail(self):
        variants = ([claim(1),claim(1),claim(3),claim(4)], [claim(i) for i in range(1,6)],
                    [claim(0),claim(2),claim(3),claim(4)], [claim(1,[2]),claim(2),claim(3),claim(4)],
                    [claim(1,[]),claim(2),claim(3),claim(4)])
        for bindings in variants:
            with self.subTest(bindings=bindings), self.assertRaises(ValueError):
                compact_bindings({"claims":bindings}, UNITS, SLOTS, require_complete=True)

    def test_incremental_rag_contract_still_allows_a_partial_round(self):
        response={"claims":[claim(1),claim(4)],"conditions":"complete"}
        self.assertTrue(Draft202012Validator(verifier_schema(4,1)).is_valid(response))
        self.assertEqual([item["unit"] for item in compact_bindings(response,UNITS,SLOTS)],[1,4])

    def verify(self, first, repair):
        observed = []
        replies = iter([first,repair])
        def send(_root,_queue,_settings,_client,_item,name,messages,schema,_tokens):
            observed.append((name, json.loads(messages[1]["content"])["answer_units"],schema))
            return next(replies)
        def outcome(_index,_qa,_refs,bindings,*,validation_method,conditions_complete):
            reasons = []
            if len(bindings)<len(UNITS): reasons.append("UNCOVERED_ANSWER_FACT")
            if not conditions_complete: reasons.append("CONDITIONS_UNCONFIRMED")
            return {"reasons":reasons,"status":"needs_review" if reasons else "admitted"}
        with (patch("qa_generation.validation_fix.answer_units",return_value=deepcopy(UNITS)),
              patch("qa_generation.validation_fix.body_slots",return_value=SLOTS),
              patch("qa_generation.validation_fix.admission_preflight",return_value=set()),
              patch("qa_generation.validation_fix.evaluate",side_effect=outcome)):
            result = verify_generated(None,None,{},None,{},{"question":"question","answer":"answer"},
                                      [{"text":"fixture"}],None,MODEL,request_fn=send)
        self.assertEqual([x[0] for x in observed],["screen","screen_repair"])
        self.assertTrue(all(set(x[1])=={"1","2","3","4"} and x[2]["properties"]["claims"]["minItems"]==4 for x in observed))
        return result

    def test_incomplete_repair_reported_as_protocol_failure(self):
        result=self.verify(receipt([claim(1,[]),claim(2),claim(3),claim(4)]),receipt([claim(3),claim(4)]))
        self.assertEqual(result["status"],"needs_review")
        self.assertIn("PROTOCOL_FAILURE",result["reasons"])

    def test_complete_repair_does_not_override_uncertain_conditions(self):
        result=self.verify(receipt([claim(1)]),receipt([claim(i) for i in range(1,5)],"uncertain"))
        self.assertEqual(result["reasons"],["CONDITIONS_UNCONFIRMED"])
        self.assertEqual(result["status"],"needs_review")
