"""
tests/test_evaluation.py
------------------------
Automated tests for the Quest 3 agent evaluation system:
- Verifies eval_dataset.json has exactly 10 questions with expected answers and sources.
- Verifies the scoring rubric (PASS/FAIL thresholds, missing citations, errors).
- Verifies Excel (.xlsx) generation with all required columns and Summary sheet.
- Verifies evaluate_case with a mocked agent preserves guardrails and records metrics.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from openpyxl import load_workbook

import evaluate_agent
from guardrails import GuardrailTracker
from research_agent import FactualClaim, ResearchError, ResearchResult, SourceReference


class TestEvaluationDataset(unittest.TestCase):
    def test_dataset_has_exactly_ten_complete_cases(self) -> None:
        cases = evaluate_agent.load_eval_dataset("eval_dataset.json")
        self.assertEqual(len(cases), 10)
        for case in cases:
            self.assertTrue(case["question_id"])
            self.assertTrue(case["company_name"])
            self.assertTrue(case["question"])
            self.assertTrue(case["expected_answer"])
            self.assertGreaterEqual(len(case["reference_sources"]), 1)


class TestScoringRubric(unittest.TestCase):
    def test_full_match_with_citation_and_guardrails_passes(self) -> None:
        score, status = evaluate_agent.score_answer(
            actual_answer="Zoho Corporation is headquartered in Chennai, India and is private.",
            expected_keywords=["Chennai", "India", "private"],
            has_reachable_citation=True,
            completed_within_guardrails=True,
        )
        self.assertEqual(score, 1.0)
        self.assertEqual(status, "PASS")

    def test_missing_keywords_and_citation_fails(self) -> None:
        score, status = evaluate_agent.score_answer(
            actual_answer="Unrelated text.",
            expected_keywords=["Chennai", "India", "private"],
            has_reachable_citation=False,
            completed_within_guardrails=True,
        )
        self.assertLess(score, 0.70)
        self.assertEqual(status, "FAIL")


class TestEvaluateCaseAndExcel(unittest.TestCase):
    def test_evaluate_case_records_metrics_and_generates_xlsx(self) -> None:
        case = evaluate_agent.load_eval_dataset("eval_dataset.json")[0]

        def fake_agent(company: str, tracker: GuardrailTracker) -> ResearchResult:
            tracker.record_step("Mock research")
            tracker.check_tool("gemini_generate")
            tracker.record_api_usage(400, 120, is_actual=True)
            return ResearchResult(
                company_name=company,
                model_used="gemini-3.5-flash-lite",
                overview=[
                    FactualClaim(
                        claim="Headquartered in Chennai, India, and privately held.",
                        source_url="https://www.zoho.com/ourstory.html",
                        source_index=1,
                    )
                ],
                references=[
                    SourceReference(
                        index=1,
                        title="Our Story",
                        url="https://www.zoho.com/ourstory.html",
                        original_uri="https://www.zoho.com/ourstory.html",
                        status_code=200,
                        reachable=True,
                    )
                ],
            )

        res = evaluate_agent.evaluate_case(case, agent_fn=fake_agent)
        self.assertEqual(res.status, "PASS")
        self.assertEqual(res.accuracy_score, 1.0)
        self.assertEqual(res.total_tokens, 520)
        self.assertIn("Estimated:", res.cost_label)

        # Also test failure case does not fabricate scores
        def failing_agent(company: str, tracker: GuardrailTracker) -> ResearchResult:
            raise ResearchError("Simulated network failure")

        fail_res = evaluate_agent.evaluate_case(case, agent_fn=failing_agent)
        self.assertEqual(fail_res.status, "FAIL")
        self.assertEqual(fail_res.accuracy_score, 0.0)
        self.assertEqual(fail_res.total_tokens, 0)

        with tempfile.TemporaryDirectory() as tmpdir:
            xlsx_path = Path(tmpdir) / "eval.xlsx"
            evaluate_agent.save_evaluation_excel([res, fail_res], output_path=xlsx_path)
            self.assertTrue(xlsx_path.exists())

            wb = load_workbook(xlsx_path)
            self.assertIn("Evaluation Results", wb.sheetnames)
            self.assertIn("Summary", wb.sheetnames)
            ws = wb["Evaluation Results"]
            headers = [ws.cell(row=1, column=i).value for i in range(1, 11)]
            self.assertEqual(
                headers,
                [
                    "Question ID",
                    "Test Question",
                    "Expected Answer",
                    "Actual Answer",
                    "Accuracy Score",
                    "Execution Time (s)",
                    "Token Usage",
                    "Estimated or Actual Cost",
                    "Pass/Fail",
                    "Source References",
                ],
            )
            self.assertEqual(ws.max_row, 3)


if __name__ == "__main__":
    unittest.main()
