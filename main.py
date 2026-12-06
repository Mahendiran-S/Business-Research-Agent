"""
main.py
-------
Entry point for the Business Research Agent CLI application.
Asks the user for a company name (or accepts it as a command-line argument),
runs web-grounded research via Gemini, prints a concise summary, and saves
one-page Markdown and PDF reports in the `reports/` directory.
"""

from __future__ import annotations

import sys

from report_generator import save_reports
from research_agent import ConfigurationError, ResearchError, ResearchResult, research_company


def _print_summary(result: ResearchResult) -> None:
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
    print("=" * 60 + "\n")


def main() -> int:
    """Run the interactive Business Research Agent."""
    print("=== Business Research Agent ===")

    # Allow passing the company name as a CLI argument or entering it interactively
    if len(sys.argv) > 1:
        company_name = " ".join(sys.argv[1:]).strip()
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

    print(f"\nSearching public sources and analyzing '{company_name}'...")
    print("This may take 10-20 seconds while Google Search sources are retrieved and verified.\n")

    try:
        result = research_company(company_name)
    except ConfigurationError as exc:
        print(f"Configuration Error:\n{exc}")
        return 1
    except ResearchError as exc:
        print(f"Research Error:\n{exc}")
        return 1
    except Exception as exc:
        print(f"Unexpected Error:\n{exc}")
        return 1

    _print_summary(result)

    try:
        md_path, pdf_path = save_reports(result, reports_dir="reports")
        print(f"Markdown report saved to: {md_path}")
        print(f"PDF report saved to:      {pdf_path}")
    except Exception as exc:
        print(f"Error saving reports: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
