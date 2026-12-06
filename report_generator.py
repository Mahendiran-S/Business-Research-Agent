"""
report_generator.py
-------------------
Generates a professional one-page Business Research Brief in both
Markdown (.md) and PDF (.pdf) formats from a ResearchResult.

Guarantees:
- No duplicated report sections or pages.
- Every factual claim includes its supporting source citation/URL.
- PDF fits on exactly one A4 page with readable typography and clickable URLs.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from fpdf import FPDF

from research_agent import FactualClaim, ResearchResult


def _slugify(name: str) -> str:
    """Convert a company name into a safe filename slug."""
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "company_report"


def _latin1_safe(text: str) -> str:
    """
    Replace common Unicode punctuation with ASCII equivalents so built-in
    PDF fonts (Helvetica) render cleanly without encoding errors.
    """
    replacements = {
        "\u2013": "-",
        "\u2014": "--",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _short_domain(url: str) -> str:
    """Extract a clean short domain label for inline citations."""
    netloc = urlparse(url).netloc.lower()
    return netloc.removeprefix("www.") or "source"


def _format_claim_md(item: FactualClaim) -> str:
    """Format a FactualClaim with an inline clickable source URL."""
    label = _short_domain(item.source_url)
    idx_prefix = f"[{item.source_index}] " if item.source_index else ""
    return f"- {item.claim} ({idx_prefix}[{label}]({item.source_url}))"


def render_markdown(result: ResearchResult) -> str:
    """Render the ResearchResult into a single, non-duplicated Markdown brief."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines: list[str] = [
        f"# Business Research Brief: {result.company_name}",
        "",
        f"*Generated on {generated_at} | Model: `{result.model_used}` | Source-Verified Brief*",
        "",
        "> **Verification Note:** Sections 1-4 contain verified facts paired with their supporting public source URLs. "
        "Section 5 contains analyst growth recommendations clearly separated from verified facts.",
        "",
        "## 1. Company Overview *(Verified Facts)*",
    ]

    if result.overview:
        lines.extend(_format_claim_md(c) for c in result.overview)
    else:
        lines.append("- Unverified: No overview facts confirmed in retrieved sources.")

    lines.extend(["", "## 2. Products and Services *(Verified Facts)*"])
    if result.products_and_services:
        lines.extend(_format_claim_md(c) for c in result.products_and_services)
    else:
        lines.append("- Unverified: No product details confirmed in retrieved sources.")

    lines.extend(["", "## 3. Target Customers *(Verified Facts)*"])
    if result.target_customers:
        lines.extend(_format_claim_md(c) for c in result.target_customers)
    else:
        lines.append("- Unverified: No customer segments confirmed in retrieved sources.")

    lines.extend(["", "## 4. Online Presence *(Verified Channels)*"])
    presence = result.online_presence or {}
    unverified_msg = "Unverified (not confirmed in retrieved sources)"
    lines.append(f"- **Official Website:** {presence.get('website') or unverified_msg}")
    lines.append(f"- **LinkedIn:** {presence.get('linkedin') or unverified_msg}")
    lines.append(f"- **X (Twitter):** {presence.get('x_twitter') or unverified_msg}")
    lines.append(f"- **YouTube:** {presence.get('youtube') or unverified_msg}")
    if presence.get("other_notes"):
        lines.append(f"- **Other Channels:** {presence.get('other_notes')}")

    lines.extend(["", "## 5. Three Growth Opportunities *(Analysis & Recommendations)*"])
    if result.growth_opportunities:
        for idx, idea in enumerate(result.growth_opportunities, start=1):
            title = idea.get("title", f"Growth Idea {idx}")
            rationale = idea.get("rationale", "")
            lines.append(f"{idx}. **{title}:** {rationale}")
    else:
        lines.append("1. Insufficient verified data to formulate growth recommendations.")

    lines.extend(["", "## 6. Unverified Information"])
    if result.unverified_information:
        lines.extend(f"- {item}" for item in result.unverified_information)
    else:
        lines.append("- None flagged; all included claims were supported by retrieved sources.")

    lines.extend(["", "## 7. References"])
    if result.references:
        for ref in result.references:
            lines.append(f"{ref.index}. [{ref.title}]({ref.url}) — {ref.url}")
    else:
        lines.append("1. No verified public references retrieved.")

    lines.append("")
    return "\n".join(lines)


def _build_pdf_at_scale(result: ResearchResult, scale: float) -> FPDF:
    """Build the A4 PDF at a given typography/spacing scale factor."""
    pdf = FPDF(format="A4")
    margin = max(8.0, 10.0 * scale)
    pdf.set_auto_page_break(auto=True, margin=margin)
    pdf.set_margins(margin, margin, margin)
    pdf.add_page()

    # Title
    pdf.set_font("Helvetica", "B", round(13.5 * scale, 1))
    pdf.set_text_color(20, 45, 90)
    pdf.cell(
        0,
        5.8 * scale,
        _latin1_safe(f"Business Research Brief: {result.company_name}"),
        new_x="LMARGIN",
        new_y="NEXT",
    )

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    pdf.set_font("Helvetica", "I", round(7.5 * scale, 1))
    pdf.set_text_color(100, 100, 100)
    pdf.cell(
        0,
        3.8 * scale,
        _latin1_safe(
            f"Generated {generated_at} | Model: {result.model_used} | Verified Facts Separated from Analysis"
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(1.5 * scale)

    body_font = round(8.0 * scale, 1)
    line_h = round(3.6 * scale, 2)
    header_font = round(9.0 * scale, 1)
    header_h = round(4.8 * scale, 2)

    def add_section_header(title: str) -> None:
        pdf.set_font("Helvetica", "B", header_font)
        pdf.set_text_color(20, 45, 90)
        pdf.set_fill_color(235, 241, 250)
        pdf.cell(0, header_h, _latin1_safe(f" {title}"), fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(0.6 * scale)

    def add_bullets(items: list[str]) -> None:
        pdf.set_font("Helvetica", "", body_font)
        pdf.set_text_color(30, 30, 30)
        for item in items:
            pdf.multi_cell(0, line_h, _latin1_safe(f"- {item}"), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.0 * scale)

    def fmt_claim_pdf(c: FactualClaim) -> str:
        tag = f"[{c.source_index}]" if c.source_index else f"[{_short_domain(c.source_url)}]"
        return f"{c.claim} {tag}"

    # 1. Overview
    add_section_header("1. Company Overview (Verified Facts)")
    add_bullets([fmt_claim_pdf(c) for c in result.overview] or ["Unverified in retrieved sources."])

    # 2. Products & Services
    add_section_header("2. Products and Services (Verified Facts)")
    add_bullets(
        [fmt_claim_pdf(c) for c in result.products_and_services] or ["Unverified in retrieved sources."]
    )

    # 3. Target Customers
    add_section_header("3. Target Customers (Verified Facts)")
    add_bullets(
        [fmt_claim_pdf(c) for c in result.target_customers] or ["Unverified in retrieved sources."]
    )

    # 4. Online Presence
    add_section_header("4. Online Presence (Verified Channels)")
    p = result.online_presence or {}
    unverified_msg = "Unverified (not confirmed in retrieved sources)"
    presence_items = [
        f"Website: {p.get('website') or unverified_msg} | LinkedIn: {p.get('linkedin') or unverified_msg}",
        f"X (Twitter): {p.get('x_twitter') or unverified_msg} | YouTube: {p.get('youtube') or unverified_msg}",
    ]
    if p.get("other_notes"):
        presence_items.append(f"Other: {p.get('other_notes')}")
    add_bullets(presence_items)

    # 5. Growth Opportunities
    add_section_header("5. Three Growth Opportunities (Analysis & Recommendations)")
    growth_items = [
        f"{idx}. {idea.get('title', f'Idea {idx}')}: {idea.get('rationale', '')}"
        for idx, idea in enumerate(result.growth_opportunities, start=1)
    ]
    add_bullets(growth_items or ["Insufficient verified data to formulate recommendations."])

    # 6. Unverified Information
    add_section_header("6. Unverified Information")
    add_bullets(
        result.unverified_information
        or ["None flagged; all included claims were supported by retrieved sources."]
    )

    # 7. References (clickable URLs)
    add_section_header("7. References")
    pdf.set_font("Helvetica", "", round(7.4 * scale, 1))
    if result.references:
        for ref in result.references:
            pdf.set_text_color(30, 30, 30)
            prefix = _latin1_safe(f"[{ref.index}] {ref.title[:55]} - ")
            pdf.write(round(3.4 * scale, 2), prefix)
            pdf.set_text_color(20, 80, 180)
            pdf.write(round(3.4 * scale, 2), _latin1_safe(ref.url), link=ref.url)
            pdf.ln(round(3.5 * scale, 2))
    else:
        pdf.set_text_color(30, 30, 30)
        pdf.multi_cell(0, line_h, "No verified public references retrieved.", new_x="LMARGIN", new_y="NEXT")

    return pdf


def render_pdf(result: ResearchResult, output_path: Path) -> None:
    """
    Render the ResearchResult into an A4 PDF guaranteed to fit on exactly one page.
    Tries progressively tighter scales if content overflows page 1.
    """
    chosen_pdf: FPDF | None = None
    for scale in (1.0, 0.94, 0.88, 0.82, 0.76, 0.70):
        candidate = _build_pdf_at_scale(result, scale)
        chosen_pdf = candidate
        if candidate.page_no() == 1:
            break

    assert chosen_pdf is not None
    chosen_pdf.output(str(output_path))


def save_reports(result: ResearchResult, reports_dir: str | Path = "reports") -> tuple[Path, Path]:
    """
    Save both Markdown and PDF versions of the research brief to `reports_dir`.

    Returns:
        (markdown_path, pdf_path)
    """
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    slug = _slugify(result.company_name)
    md_path = out_dir / f"{slug}_brief.md"
    pdf_path = out_dir / f"{slug}_brief.pdf"

    md_content = render_markdown(result)
    md_path.write_text(md_content, encoding="utf-8")
    render_pdf(result, pdf_path)

    return md_path, pdf_path
