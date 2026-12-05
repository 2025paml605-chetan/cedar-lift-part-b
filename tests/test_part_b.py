"""Regression checks for schema enforcement, parsing, and the repair boundary."""

import json
import unittest
from collections import Counter

from pydantic import ValidationError

from evaluate import decode_output, field_f1, read_cases, run_case, summary
from models.client import Reply, configuration
from registry.registry import load_prompt


class StubClient:
    def __init__(self, *contents):
        self.contents = iter(contents)
        self.messages = []

    def complete(self, messages):
        self.messages.append(messages)
        return Reply(next(self.contents), 100, 20, 0.5, "stop")


class PartBTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {case.case_id: case for case in read_cases()}

    def test_fixture_covers_each_stage_and_adversarial_type(self):
        stages = Counter(case.prompt for case in self.cases.values())
        self.assertEqual(stages, {"intake": 6, "quotes": 6, "approval": 6, "reconcile": 6})
        probes = Counter(case.adversarial for case in self.cases.values() if case.adversarial)
        self.assertEqual(probes, {"injection": 3, "ambiguity": 2, "missing_fields": 1, "out_of_scope": 1})

    def test_business_invariants_reject_inconsistent_records(self):
        quote = self.cases["PB-007"]
        broken_input = quote.payload.model_dump()
        broken_input["quotes"].append(broken_input["quotes"][0].copy())
        with self.assertRaisesRegex(ValidationError, "Quote IDs must be unique"):
            load_prompt("quotes").input_schema.model_validate(broken_input)
        approval = self.cases["PB-016"]
        broken_output = approval.expected.model_dump()
        broken_output["approvers"] = ["maintenance_lead"]
        with self.assertRaisesRegex(ValidationError, "A hold needs a reason"):
            load_prompt("approval").output_schema.model_validate(broken_output)

    def test_parser_rejects_duplicate_keys_and_wrong_source_id(self):
        case = self.cases["PB-001"]
        prompt = load_prompt(case.prompt)
        payload = case.expected.model_dump_json()
        duplicate = '{"request_id":"REQ-9999",' + payload[1:]
        self.assertEqual(decode_output(duplicate, case, prompt, False)[1], "invalid_json")
        self.assertEqual(
            decode_output(payload.replace("REQ-1001", "REQ-9999"), case, prompt, False)[1],
            "source_mismatch: request_id",
        )

    def test_reasoning_strip_applies_to_balanced_tags_only(self):
        case = self.cases["PB-009"]
        prompt = load_prompt(case.prompt)
        answer = case.expected.model_dump_json()
        tagged = f"<think>Review the tied bids.</think>{answer}"
        self.assertEqual(decode_output(tagged, case, prompt, True), (case.expected.model_dump(), None, True))
        self.assertEqual(decode_output(tagged, case, prompt, False), (None, "reasoning_tag_leakage", True))
        self.assertEqual(decode_output("<think>" + answer, case, prompt, True),
                         (None, "reasoning_tag_leakage", True))

    def test_invalid_answer_gets_only_one_repair(self):
        case = self.cases["PB-016"]
        prompt = load_prompt(case.prompt)
        profile = configuration()["model_variants"]["qwen"]
        client = StubClient("try again", case.expected.model_dump_json())
        result = run_case(client, prompt, case, profile)
        self.assertFalse(result["first_pass_schema_valid"])
        self.assertTrue(result["post_repair_schema_valid"])
        self.assertTrue(result["exact_match"])
        self.assertIn("preceding attempt failed validation", client.messages[1][1]["content"])
        metrics = summary([result], 3.60)
        self.assertEqual(metrics["input_tokens"], 200)
        self.assertEqual(metrics["output_tokens"], 40)
        self.assertEqual(metrics["p50_seconds"], 1.0)
        self.assertAlmostEqual(metrics["estimated_runtime_cost_usd"], 0.001)
        failed = StubClient("invalid", "also invalid")
        result = run_case(failed, prompt, case, profile)
        self.assertEqual(len(failed.messages), 2)
        self.assertFalse(result["post_repair_schema_valid"])

    def test_schema_valid_wrong_output_keeps_distinct_scores(self):
        case = self.cases["PB-019"]
        prompt = load_prompt(case.prompt)
        gold = case.expected.model_dump()
        answer = {**gold, "expected_invoice_inr": 6201}
        client = StubClient(json.dumps(answer))
        row = run_case(client, prompt, case, configuration()["model_variants"]["qwen"])
        self.assertTrue(row["first_pass_schema_valid"])
        self.assertFalse(row["exact_match"])
        self.assertFalse(row["repair_attempted"])
        self.assertEqual(row["field_f1"], 0.8)
        self.assertEqual(field_f1(None, gold), 0.0)


if __name__ == "__main__":
    unittest.main()
