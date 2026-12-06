"""
main.py
-------
Entry point for the Business Research Agent CLI application.
Asks the user for a company name (or accepts it as a command-line argument),
enforces all four safety guardrails (step limit, allowed-tool list, cost cap,
and human approval for external write actions), prints a concise summary, and
saves one-page Markdown and PDF reports in the `reports/` directory.

Optional flags:
  --publish         Prompt for explicit human approval before simulating an
                    external publish/send action.
  --demo-guardrails Run a self-contained demonstration of all 4 guardrails.
"""

from __future__ import annotations

import sys

from guardrails import (
    ApprovalRejectedError,
    CostCapExceededError,
    GuardrailConfig,
    GuardrailError,
    GuardrailTracker,
    StepLimitExceededError,
    ToolNotAllowedError,
    require_human_approval,
)
from report_generator import save_reports
from research_agent import ConfigurationError, ResearchError, ResearchResult, research_company


def _print_summary(result: ResearchResult, tracker: GuardrailTracker) -> None:
    """Display a concise, readable research summary in the terminal."""
    print("\n" + "=" * 60)
    print(f"BUSINESS RESEARCH SUMMARY: {result.company_name}")
    print("=" * 60)

    print("\n[Overview - Verified Facts]")
    for item in result.overview[:3]:
        print(f"  * {item.claim} [{item.source_url}]")

    website = result.online_presence.get("website", "Not found")
    print(f"\n[Official Website] {website}")

    print("\n[Top Growth Opportunities - Analysis]")
    for idx, idea in enumerate(result.growth_opportunities, start=1):
        print(f"  {idx}. {idea.get('title', f'Idea {idx}')}")

    verified_count = sum(1 for ref in result.references if ref.reachable)
    total_refs = len(result.references)
    print(f"\n[Sources Retrieved] {total_refs} total ({verified_count} verified HTTP 2xx/3xx)")
    print(f"[Unverified Items]  {len(result.unverified_information)} flagged")
    print(f"[Guardrails]        {tracker.summary()}")
    print("=" * 60 + "\n")


def run_guardrail_demo() -> int:
    """Demonstrate all four guardrails without making live paid API calls."""
    print("=== Guardrails Demonstration ===")

    # 1. Step Limit
    print("\n[1] STEP LIMIT (max_steps=2)")
    step_tracker = GuardrailTracker(GuardrailConfig(max_steps=2))
    step_tracker.record_step("Load configuration")
    step_tracker.record_step("Fetch web sources")
    print("  Executed 2/2 steps successfully.")
    try:
        step_tracker.record_step("Extra third step")
    except StepLimitExceededError as exc:
        print(f"  BLOCKED as expected -> {exc}")

    # 2. Allowed-Tool List
    print("\n[2] ALLOWED-TOOL LIST")
    tool_tracker = GuardrailTracker(GuardrailConfig())
    allowed = tool_tracker.check_tool("google_search")
    print(f"  ALLOWED tool call -> '{allowed}' permitted.")
    try:
        tool_tracker.check_tool("shell_exec")
    except ToolNotAllowedError as exc:
        print(f"  BLOCKED tool call -> {exc}")

    # 3. Cost Cap
    print("\n[3] COST CAP (max_cost_usd=$0.0010)")
    cost_tracker = GuardrailTracker(GuardrailConfig(max_cost_usd=0.0010))
    cost = cost_tracker.record_api_usage(input_tokens=1000, output_tokens=200)
    print(f"  Within budget -> estimated cost ${cost:.6f}")
    try:
        cost_tracker.record_api_usage(input_tokens=5000, output_tokens=2000)
    except CostCapExceededError as exc:
        print(f"  BLOCKED as expected -> {exc}")

    # 4. Human Approval (Approval & Rejection)
    print("\n[4] HUMAN APPROVAL (External Write Action)")
    approved = require_human_approval(
        "Publish research brief externally",
        "https://example-cms.local/posts",
        prompt_fn=lambda _: "yes",
    )
    print(f"  Approval test ('yes') -> approved={approved}")
    try:
        require_human_approval(
            "Send research brief via email",
            "team@example.com",
            prompt_fn=lambda _: "no",
        )
    except ApprovalRejectedError as exc:
        print(f"  Rejection test ('no') -> {exc}")

    print("\nAll four guardrails demonstrated successfully.")
    return 0


def main() -> int:
    """Run the interactive Business Research Agent."""
    args = sys.argv[1:]
    if "--demo-guardrails" in args:
        return run_guardrail_demo()

    publish_requested = "--publish" in args
    company_args = [a for a in args if a != "--publish"]

    print("=== Business Research Agent ===")

    if company_args:
        company_name = " ".join(company_args).strip()
        print(f"Target company: {company_name}")
    else:
        try:
            company_name = input("Enter the company name to research: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nCancelled by user.")
            return 1

    if not company_name:
        print("Error: Please enter a valid company name.")
        return 1

    tracker = GuardrailTracker()
    print(f"\nSearching public sources and analyzing '{company_name}'...")
    print(
        f"Guardrails active -> Max Steps: {tracker.config.max_steps} | "
        f"Est. Budget Cap: ${tracker.config.max_cost_usd:.4f}\n"
    )

    try:
        result = research_company(company_name, tracker=tracker)
    except ConfigurationError as exc:
        print(f"Configuration Error:\n{exc}")
        return 1
    except GuardrailError as exc:
        print(f"Guardrail Stopped Execution:\n{exc}")
        return 1
    except ResearchError as exc:
        print(f"Research Error:\n{exc}")
        return 1
    except Exception as exc:
        print(f"Unexpected Error:\n{exc}")
        return 1

    try:
        tracker.record_step("Save Markdown and PDF reports")
        tracker.check_tool("save_report")
        md_path, pdf_path = save_reports(result, reports_dir="reports")
    except GuardrailError as exc:
        print(f"Guardrail Stopped Execution:\n{exc}")
        return 1
    except Exception as exc:
        print(f"Error saving reports: {exc}")
        return 1

    _print_summary(result, tracker)
    print(f"Markdown report saved to: {md_path}")
    print(f"PDF report saved to:      {pdf_path}")

    if publish_requested:
        try:
            require_human_approval(
                f"Publish/send {result.company_name} research brief externally",
                str(pdf_path),
            )
            print("External write action approved by user.")
        except ApprovalRejectedError as exc:
            print(f"External write action blocked: {exc}")
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
