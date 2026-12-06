"""
evaluate_agent.py
-----------------
Evaluates the Business Research Agent against a 10-question dataset
(`eval_dataset.json`), measuring per-question and overall accuracy, execution
time, token usage, and estimated API cost, and exports results to
`reports/evaluation_results.xlsx`.

Scoring Rubric (0.00 - 1.00, PASS >= 0.70):
  1. Fact / Keyword Match (60%): Fraction of expected key facts present in the
     agent's extracted answer for the target field.
  2. Citation / Grounding Check (20%): 0.20 if at least one reachable retrieved
     source reference backs the run; 0.00 otherwise.
  3. Guardrail & Structure Compliance (20%): 0.20 if the run completed within
     step/cost guardrails and produced a non-empty answer; 0.00 otherwise.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from guardrails import GuardrailError, GuardrailTracker
from research_agent import ResearchError, ResearchResult, research_company

PASS_THRESHOLD = 0.70


@dataclass
class EvalCaseResult:
    """Recorded evaluation outcome for a single test question."""

    question_id: str
    question: str
    expected_answer: str
    actual_answer: str
    accuracy_score: float
    execution_time_s: float
    token_usage_label: str
    total_tokens: int
    estimated_cost_usd: float
    cost_label: str
    status: str  # "PASS" or "FAIL"
    source_references: str


def load_eval_dataset(path: str | Path = "eval_dataset.json") -> list[dict[str, Any]]:
    """Load and validate the 10-question evaluation dataset."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or len(data) != 10:
        raise ValueError(f"Expected exactly 10 test cases in {path}, found {len(data)}.")
    return data


def extract_answer_for_field(result: ResearchResult, target_field: str) -> str:
    """Extract the relevant text from ResearchResult for a given target_field."""
    if target_field == "overview":
        return " | ".join(f"{c.claim} [{c.source_url}]" for c in result.overview)
    if target_field == "products_and_services":
        return " | ".join(f"{c.claim} [{c.source_url}]" for c in result.products_and_services)
    if target_field == "target_customers":
        return " | ".join(f"{c.claim} [{c.source_url}]" for c in result.target_customers)
    if target_field == "online_presence":
        p = result.online_presence or {}
        return ", ".join(f"{k}: {v}" for k, v in p.items() if v)
    return " | ".join(f"{c.claim}" for c in result.overview)


def score_answer(
    actual_answer: str,
    expected_keywords: list[str],
    has_reachable_citation: bool,
    completed_within_guardrails: bool,
) -> tuple[float, str]:
    """
    Score an agent answer from 0.00 to 1.00 using the transparent 3-part rubric.
    Returns (score, "PASS" | "FAIL").
    """
    if not actual_answer.strip() or not completed_within_guardrails:
        return 0.0, "FAIL"

    low = actual_answer.lower()
    if expected_keywords:
        matched = sum(1 for kw in expected_keywords if kw.lower() in low)
        keyword_score = 0.60 * (matched / len(expected_keywords))
    else:
        keyword_score = 0.60

    citation_score = 0.20 if has_reachable_citation else 0.0
    compliance_score = 0.20 if completed_within_guardrails else 0.0

    total = round(keyword_score + citation_score + compliance_score, 4)
    status = "PASS" if total >= PASS_THRESHOLD else "FAIL"
    return total, status


def evaluate_case(
    case: dict[str, Any],
    agent_fn: Callable[..., ResearchResult] = research_company,
) -> EvalCaseResult:
    """Run the actual agent on a single test case and record all metrics."""
    qid = case["question_id"]
    company = case["company_name"]
    target_field = case["target_field"]
    question = case["question"]
    expected_answer = case["expected_answer"]
    expected_keywords = list(case.get("expected_keywords", []))

    tracker = GuardrailTracker()
    start = time.perf_counter()

    try:
        result = agent_fn(company, tracker=tracker)
        elapsed = round(time.perf_counter() - start, 2)
        actual_answer = extract_answer_for_field(result, target_field)
        has_citation = any(ref.reachable for ref in result.references)
        score, status = score_answer(
            actual_answer=actual_answer,
            expected_keywords=expected_keywords,
            has_reachable_citation=has_citation,
            completed_within_guardrails=True,
        )
        refs_str = "; ".join(ref.url for ref in result.references) or "None retrieved"
    except (GuardrailError, ResearchError, Exception) as exc:
        elapsed = round(time.perf_counter() - start, 2)
        actual_answer = f"ERROR: {exc}"
        score = 0.0
        status = "FAIL"
        refs_str = "None (run failed)"

    total_tokens = tracker.input_tokens_used + tracker.output_tokens_used
    if total_tokens > 0:
        token_origin = "Actual" if tracker.tokens_are_actual else "Estimated"
        token_label = (
            f"{total_tokens} ({tracker.input_tokens_used} in / "
            f"{tracker.output_tokens_used} out; {token_origin})"
        )
        cost_label = f"Estimated: ${tracker.estimated_cost_usd:.6f}"
    else:
        token_label = "0 (no API call completed)"
        cost_label = "Unavailable ($0.000000; no API call completed)"

    return EvalCaseResult(
        question_id=qid,
        question=question,
        expected_answer=expected_answer,
        actual_answer=actual_answer,
        accuracy_score=score,
        execution_time_s=elapsed,
        token_usage_label=token_label,
        total_tokens=total_tokens,
        estimated_cost_usd=tracker.estimated_cost_usd,
        cost_label=cost_label,
        status=status,
        source_references=refs_str,
    )


def save_evaluation_excel(
    results: list[EvalCaseResult],
    output_path: str | Path = "reports/evaluation_results.xlsx",
) -> Path:
    """Write per-question results and overall summary to an .xlsx workbook."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "Evaluation Results"

    headers = [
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
    ]
    ws.append(headers)

    header_fill = PatternFill(start_color="142D5A", end_color="142D5A", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True)
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    pass_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    fail_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")

    for row in results:
        ws.append(
            [
                row.question_id,
                row.question,
                row.expected_answer,
                row.actual_answer,
                row.accuracy_score,
                row.execution_time_s,
                row.token_usage_label,
                row.cost_label,
                row.status,
                row.source_references,
            ]
        )
        last_row = ws.max_row
        for cell in ws[last_row]:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
        status_cell = ws.cell(row=last_row, column=9)
        status_cell.fill = pass_fill if row.status == "PASS" else fail_fill
        status_cell.font = Font(bold=True)

    col_widths = [12, 38, 42, 48, 15, 18, 30, 28, 12, 45]
    for idx, width in enumerate(col_widths, start=1):
        col_letter = ws.cell(row=1, column=idx).column_letter
        ws.column_dimensions[col_letter].width = width

    # Summary sheet
    summary_ws = wb.create_sheet(title="Summary")
    total_cases = len(results)
    passed = sum(1 for r in results if r.status == "PASS")
    failed = total_cases - passed
    overall_acc = (sum(r.accuracy_score for r in results) / total_cases) if total_cases else 0.0
    total_time = round(sum(r.execution_time_s for r in results), 2)
    avg_time = round(total_time / total_cases, 2) if total_cases else 0.0
    total_tokens = sum(r.total_tokens for r in results)
    total_cost = sum(r.estimated_cost_usd for r in results)

    summary_rows = [
        ["Metric", "Value"],
        ["Total Test Questions", total_cases],
        ["Passed (Score >= 0.70)", passed],
        ["Failed (Score < 0.70)", failed],
        ["Overall Accuracy", f"{overall_acc * 100:.1f}% ({overall_acc:.4f})"],
        ["Total Execution Time (s)", total_time],
        ["Average Execution Time per Task (s)", avg_time],
        ["Total Tokens Recorded", total_tokens],
        ["Total Estimated API Cost (USD)", f"Estimated: ${total_cost:.6f}"],
        [
            "Cost Disclaimer",
            "Costs are estimates computed from token usage and configured per-1M token rates; "
            "exact provider billing data is not returned by generate_content.",
        ],
        [
            "Scoring Method",
            "Weighted rubric (0.00-1.00): 60% expected fact/keyword match + "
            "20% reachable source citation + 20% guardrail compliance. Pass >= 0.70.",
        ],
    ]
    for s_row in summary_rows:
        summary_ws.append(s_row)

    for cell in summary_ws[1]:
        cell.fill = header_fill
        cell.font = header_font
    summary_ws.column_dimensions["A"].width = 36
    summary_ws.column_dimensions["B"].width = 75
    for r_idx in range(2, summary_ws.max_row + 1):
        summary_ws.cell(row=r_idx, column=2).alignment = Alignment(wrap_text=True)

    wb.save(out)
    return out


def run_evaluation(
    dataset_path: str | Path = "eval_dataset.json",
    output_path: str | Path = "reports/evaluation_results.xlsx",
    delay_between_cases_s: float = 1.5,
) -> tuple[list[EvalCaseResult], Path]:
    """Run all 10 evaluation test cases and export the Excel report."""
    cases = load_eval_dataset(dataset_path)
    results: list[EvalCaseResult] = []

    print(f"=== Running Agent Evaluation ({len(cases)} test cases) ===")
    for idx, case in enumerate(cases, start=1):
        print(f"[{idx}/{len(cases)}] {case['question_id']}: {case['question']}")
        res = evaluate_case(case)
        results.append(res)
        print(
            f"    -> {res.status} | Score: {res.accuracy_score:.2f} | "
            f"Time: {res.execution_time_s:.2f}s | {res.cost_label}"
        )
        if idx < len(cases) and delay_between_cases_s > 0:
            time.sleep(delay_between_cases_s)

    xlsx_path = save_evaluation_excel(results, output_path=output_path)

    overall = (sum(r.accuracy_score for r in results) / len(results)) * 100
    passed = sum(1 for r in results if r.status == "PASS")
    print("\n=== Evaluation Summary ===")
    print(f"Passed: {passed}/{len(results)} | Overall Accuracy: {overall:.1f}%")
    print(f"Excel report saved to: {xlsx_path}")
    return results, xlsx_path


if __name__ == "__main__":
    run_evaluation()
