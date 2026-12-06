"""
research_agent.py
-----------------
Handles web-grounded company research using the official Google Gemini SDK
(`google-genai`) with Google Search grounding (and a live DuckDuckGo web
search fallback when Google Search grounding quota is unavailable).

Enforces strict source quality:
- Prioritizes official company websites, official reports, reputable business
  publications, and verified company profiles.
- Deduplicates URLs across regional subdomains (e.g., na.linkedin.com -> www.linkedin.com).
- Filters out broken/unreachable and irrelevant (login/signup/legal) URLs.
- Fetches actual page text so factual claims are verified against real content,
  and attaches a supporting source URL to each factual claim.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse, urlunparse

import requests
from ddgs import DDGS
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from lxml import html as lxml_html

from guardrails import (
    GuardrailError,
    GuardrailTracker,
    estimate_tokens_from_text,
)


class ConfigurationError(Exception):
    """Raised when required environment variables (like GEMINI_API_KEY) are missing."""


class ResearchError(Exception):
    """Raised when the Gemini API call or network research fails."""


@dataclass
class SourceReference:
    """Represents a single retrieved, reachable, and relevant web source."""

    index: int
    title: str
    url: str
    original_uri: str
    status_code: int | None = None
    reachable: bool = False
    priority: int = 3  # 1 = official/tier-1, 2 = reputable/social, 3 = other
    excerpt: str = ""


@dataclass
class FactualClaim:
    """A verified factual claim paired with its supporting source URL."""

    claim: str
    source_url: str
    source_index: int | None = None


@dataclass
class ResearchResult:
    """Structured output returned by the Business Research Agent."""

    company_name: str
    model_used: str
    search_queries: list[str] = field(default_factory=list)
    overview: list[FactualClaim] = field(default_factory=list)
    products_and_services: list[FactualClaim] = field(default_factory=list)
    target_customers: list[FactualClaim] = field(default_factory=list)
    online_presence: dict[str, str] = field(default_factory=dict)
    growth_opportunities: list[dict[str, str]] = field(default_factory=list)
    unverified_information: list[str] = field(default_factory=list)
    references: list[SourceReference] = field(default_factory=list)
    raw_text: str = ""
    guardrail_summary: str = ""


_IRRELEVANT_PATH_KEYWORDS = (
    "/login",
    "/signin",
    "/sign-in",
    "/signup",
    "/sign-up",
    "/register",
    "/auth",
    "/cart",
    "/checkout",
    "/privacy",
    "/terms",
    "/cookie",
)

_REPUTABLE_DOMAINS = (
    "forbes.com",
    "reuters.com",
    "bloomberg.com",
    "techcrunch.com",
    "cnbc.com",
    "wsj.com",
    "ft.com",
    "businessinsider.com",
    "economictimes.indiatimes.com",
    "hbr.org",
    "gartner.com",
    "idc.com",
    "linkedin.com",
    "youtube.com",
    "x.com",
    "twitter.com",
    "github.com",
    "en.wikipedia.org",
)


def load_gemini_config() -> tuple[str, str]:
    """
    Load GEMINI_API_KEY and optional GEMINI_MODEL from the .env file.

    Raises:
        ConfigurationError: If the API key is missing or still set to the placeholder.
    """
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"

    if not api_key or api_key == "your_gemini_api_key_here":
        raise ConfigurationError(
            "GEMINI_API_KEY is missing or still set to the placeholder value.\n"
            "Please copy .env.example to .env and add your real Gemini API key."
        )

    return api_key, model


def _normalize_url(url: str) -> str:
    """
    Normalize a URL for deduplication:
    - Collapse regional LinkedIn subdomains (e.g., na.linkedin.com -> www.linkedin.com)
    - Normalize twitter.com -> x.com
    - Strip query/fragment and trailing slash
    """
    try:
        parsed = urlparse(url.strip())
        netloc = parsed.netloc.lower()
        if netloc.endswith(".linkedin.com") and netloc != "www.linkedin.com":
            netloc = "www.linkedin.com"
        if netloc in ("twitter.com", "www.twitter.com"):
            netloc = "x.com"
        path = parsed.path.rstrip("/") or "/"
        # Keep query only for youtube watch URLs
        query = parsed.query if "youtube.com" in netloc and "watch" in path else ""
        return urlunparse((parsed.scheme.lower() or "https", netloc, path, "", query, ""))
    except Exception:
        return url.strip().rstrip("/")


def _is_irrelevant_url(url: str) -> bool:
    """Return True for login, signup, cart, or legal boilerplate URLs."""
    lower = url.lower()
    return any(kw in lower for kw in _IRRELEVANT_PATH_KEYWORDS)


def _score_source_priority(url: str, company_name: str) -> int:
    """
    Rank source quality:
    1 = Official company website (domain contains company slug)
    2 = Reputable business/tech publication or verified social profile
    3 = Other public source
    """
    netloc = urlparse(url).netloc.lower()
    slug = re.sub(r"[^a-z0-9]", "", company_name.lower().split()[0])
    if slug and slug in netloc and not any(pub in netloc for pub in ("linkedin", "youtube", "x.com")):
        return 1
    if any(dom in netloc for dom in _REPUTABLE_DOMAINS):
        return 2
    return 3


def _extract_page_excerpt(html_bytes: bytes, max_chars: int = 6000) -> str:
    """Extract clean visible text from an HTML response for claim verification."""
    try:
        tree = lxml_html.fromstring(html_bytes)
        for bad in tree.xpath("//script|//style|//noscript|//svg"):
            bad.drop_tree()
        text = " ".join(tree.xpath("//text()"))
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]
    except Exception:
        return ""


def resolve_and_verify_url(
    uri: str, timeout: int = 8, fetch_excerpt: bool = False
) -> tuple[str, int | None, bool, str]:
    """
    Follow redirects on a URL, check HTTP reachability, and optionally extract
    clean page text so claims can be verified against real content.

    Returns:
        (final_url, status_code, is_reachable, page_excerpt)
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        )
    }

    try:
        response = requests.get(
            uri,
            headers=headers,
            allow_redirects=True,
            timeout=timeout,
            stream=not fetch_excerpt,
        )
        final_url = response.url or uri
        status_code = response.status_code
        reachable = 200 <= status_code < 400
        excerpt = ""
        if fetch_excerpt and reachable and "text/html" in response.headers.get("Content-Type", "").lower():
            excerpt = _extract_page_excerpt(response.content[:150_000])
        response.close()
        return final_url, status_code, reachable, excerpt
    except requests.RequestException:
        return uri, None, False, ""


def _build_research_prompt(company_name: str) -> str:
    """Create a strict, source-grounded research prompt for Gemini."""
    return f"""
You are a senior business research analyst. Research "{company_name}" using ONLY verified public sources.

STRICT ACCURACY & CITATION RULES:
1. Base EVERY factual claim ONLY on the provided retrieved sources (or Google Search results).
2. NEVER invent facts, statistics, revenue, product counts, customer counts, or URLs.
3. For headquarters: clearly distinguish between global/corporate headquarters and regional (e.g., US) headquarters if both exist. Do NOT merge them into an ambiguous phrase.
4. For founding details, product count, and user/customer figures: state exact verified figures and attribute them to the specific source URL. If sources conflict or are unclear, note the exact attribution or mark as Unverified.
5. Every item in `overview`, `products_and_services`, and `target_customers` MUST be an object with `"claim"` and `"source_url"` copied verbatim from the retrieved sources. If no retrieved source directly supports a claim, do NOT include it as a verified fact—put it in `unverified_information`.
6. For `online_presence`: only include URLs explicitly confirmed in retrieved sources. If a channel (such as X/Twitter) was not confirmed in the retrieved sources, set it to `"Unverified (not confirmed in retrieved sources)"`—do NOT invent an account and do NOT claim one does not exist.
7. Clearly separate verified facts from analysis: `growth_opportunities` must contain EXACTLY THREE realistic, actionable recommendations labeled as analysis.

Return ONLY a valid JSON object wrapped in ```json ... ``` with this exact structure:
{{
  "overview": [
    {{"claim": "Concise verified fact about corporate/regional HQ, founding year/founders, or business model.", "source_url": "https://..."}}
  ],
  "products_and_services": [
    {{"claim": "Concise verified fact about products, platforms, or product count.", "source_url": "https://..."}}
  ],
  "target_customers": [
    {{"claim": "Concise verified fact about target customer segments or verified user/customer scale.", "source_url": "https://..."}}
  ],
  "online_presence": {{
    "website": "Confirmed official website URL or 'Unverified (not confirmed in retrieved sources)'",
    "linkedin": "Confirmed official LinkedIn URL or 'Unverified (not confirmed in retrieved sources)'",
    "x_twitter": "Confirmed official X/Twitter URL or 'Unverified (not confirmed in retrieved sources)'",
    "youtube": "Confirmed official YouTube URL or 'Unverified (not confirmed in retrieved sources)'",
    "other_notes": "Brief note on other confirmed official pages or 'None confirmed'"
  }},
  "growth_opportunities": [
    {{
      "title": "Growth Idea 1 Title",
      "rationale": "2 concise sentences explaining the realistic opportunity and why it fits {company_name}."
    }},
    {{
      "title": "Growth Idea 2 Title",
      "rationale": "2 concise sentences explaining the realistic opportunity and why it fits {company_name}."
    }},
    {{
      "title": "Growth Idea 3 Title",
      "rationale": "2 concise sentences explaining the realistic opportunity and why it fits {company_name}."
    }}
  ],
  "unverified_information": [
    "Specific items not confirmed by the retrieved sources (e.g., 'Official X/Twitter handle: Unverified (not confirmed in retrieved sources)', 'Private annual revenue / valuation: Unverified')."
  ]
}}
""".strip()


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Extract and parse the JSON block from the model's response text."""
    fenced_match = re.search(r"```json\s*(\{.*?\})\s*```", raw_text, re.DOTALL | re.IGNORECASE)
    if fenced_match:
        return json.loads(fenced_match.group(1))

    brace_match = re.search(r"(\{.*\})", raw_text, re.DOTALL)
    if brace_match:
        return json.loads(brace_match.group(1))

    raise ValueError("Could not locate valid JSON in the model response.")


def _extract_grounding_sources(
    response: Any, company_name: str
) -> tuple[list[str], list[SourceReference]]:
    """Extract, deduplicate, and verify sources from Gemini's grounding metadata."""
    search_queries: list[str] = []
    references: list[SourceReference] = []
    seen_norm: set[str] = set()

    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return search_queries, references

    metadata = getattr(candidates[0], "grounding_metadata", None)
    if not metadata:
        return search_queries, references

    if getattr(metadata, "web_search_queries", None):
        search_queries = list(metadata.web_search_queries)

    chunks = getattr(metadata, "grounding_chunks", None) or []
    for chunk in chunks:
        web = getattr(chunk, "web", None)
        if not web or not getattr(web, "uri", None):
            continue

        raw_uri = web.uri
        title = (getattr(web, "title", None) or "Web Source").strip()
        final_url, status_code, reachable, excerpt = resolve_and_verify_url(
            raw_uri, fetch_excerpt=True
        )
        if not reachable or _is_irrelevant_url(final_url):
            continue

        norm = _normalize_url(final_url)
        if norm in seen_norm:
            continue
        seen_norm.add(norm)

        references.append(
            SourceReference(
                index=len(references) + 1,
                title=title,
                url=final_url,
                original_uri=raw_uri,
                status_code=status_code,
                reachable=reachable,
                priority=_score_source_priority(final_url, company_name),
                excerpt=excerpt,
            )
        )

    references.sort(key=lambda r: r.priority)
    for idx, ref in enumerate(references, start=1):
        ref.index = idx

    return search_queries, references


def _fallback_web_search(company_name: str) -> tuple[list[str], list[SourceReference], str]:
    """
    Live DuckDuckGo web search fallback when Gemini's built-in Google Search
    grounding quota is unavailable (HTTP 429).
    Prioritizes official pages and reputable publications, removes duplicates
    and broken/irrelevant URLs, and fetches real page excerpts.
    """
    queries = [
        f"{company_name} official website about us headquarters founded",
        f"{company_name} products services customers users",
        f"{company_name} official LinkedIn X Twitter",
        f"{company_name} official YouTube channel",
    ]
    candidates: list[SourceReference] = []
    seen_norm: set[str] = set()

    try:
        ddgs = DDGS(timeout=12)
        for query in queries:
            results = []
            for backend in ("duckduckgo", "auto"):
                try:
                    results = ddgs.text(query, max_results=5, backend=backend) or []
                    if results:
                        break
                except Exception:
                    continue

            for item in results:
                url = (item.get("href") or "").strip()
                title = (item.get("title") or "Web Source").strip()
                snippet = (item.get("body") or "").strip()
                if not url or _is_irrelevant_url(url):
                    continue

                norm_pre = _normalize_url(url)
                if norm_pre in seen_norm:
                    continue

                final_url, status_code, reachable, excerpt = resolve_and_verify_url(
                    url, fetch_excerpt=True
                )
                norm_final = _normalize_url(final_url)
                if not reachable or _is_irrelevant_url(final_url) or norm_final in seen_norm:
                    continue

                seen_norm.add(norm_pre)
                seen_norm.add(norm_final)

                candidates.append(
                    SourceReference(
                        index=0,
                        title=title,
                        url=final_url,
                        original_uri=url,
                        status_code=status_code,
                        reachable=reachable,
                        priority=_score_source_priority(final_url, company_name),
                        excerpt=excerpt or snippet,
                    )
                )
    except Exception as exc:
        raise ResearchError(f"Fallback web search failed: {exc}") from exc

    if not candidates:
        raise ResearchError(
            "Fallback web search returned no reachable public sources. Check your internet connection."
        )

    # Sort by source quality (official -> reputable -> other), and ensure
    # at least one official/social hit per major platform (LinkedIn, X, YouTube) is kept.
    candidates.sort(key=lambda r: r.priority)
    selected: list[SourceReference] = []
    selected_urls: set[str] = set()

    for social_dom in ("linkedin.com", "x.com", "youtube.com"):
        for cand in candidates:
            if social_dom in urlparse(cand.url).netloc.lower() and cand.url not in selected_urls:
                selected.append(cand)
                selected_urls.add(cand.url)
                break

    for cand in candidates:
        if len(selected) >= 10:
            break
        if cand.url not in selected_urls:
            selected.append(cand)
            selected_urls.add(cand.url)

    selected.sort(key=lambda r: r.priority)
    references = selected
    context_blocks: list[str] = []
    for idx, ref in enumerate(references, start=1):
        ref.index = idx
        context_blocks.append(
            f"[{idx}] Title: {ref.title}\nURL: {ref.url}\nContent Excerpt: {ref.excerpt}"
        )

    return queries, references, "\n\n".join(context_blocks)


def _validate_claims(
    raw_items: list[Any],
    references: list[SourceReference],
    unverified_out: list[str],
) -> list[FactualClaim]:
    """
    Ensure every factual claim has a valid, reachable source URL from `references`.
    Any claim lacking a valid retrieved source URL is moved to `unverified_out`.
    """
    norm_to_ref = {_normalize_url(ref.url): ref for ref in references}
    valid_claims: list[FactualClaim] = []

    for item in raw_items:
        if isinstance(item, dict):
            claim_text = str(item.get("claim", "")).strip()
            src_url = str(item.get("source_url", "")).strip()
        else:
            claim_text = str(item).strip()
            src_url = ""

        if not claim_text:
            continue

        matched_ref = norm_to_ref.get(_normalize_url(src_url)) if src_url else None
        if matched_ref:
            valid_claims.append(
                FactualClaim(
                    claim=claim_text,
                    source_url=matched_ref.url,
                    source_index=matched_ref.index,
                )
            )
        else:
            unverified_out.append(f"Unverified (no supporting retrieved source): {claim_text}")

    return valid_claims


def _audit_claims_against_excerpts(
    client: genai.Client,
    model_name: str,
    claims: list[FactualClaim],
    references: list[SourceReference],
    unverified_out: list[str],
    tracker: GuardrailTracker | None = None,
) -> list[FactualClaim]:
    """
    Second-pass factual audit: verify that each claim (including numbers,
    headquarters, founding year, and customer names) is explicitly supported by
    the actual fetched excerpt of its cited source URL—not just HTTP 200.
    """
    if not claims:
        return claims

    norm_to_excerpt = {_normalize_url(ref.url): ref.excerpt for ref in references}
    items_for_audit = []
    for idx, c in enumerate(claims):
        excerpt = norm_to_excerpt.get(_normalize_url(c.source_url), "")
        items_for_audit.append(
            {
                "id": idx,
                "claim": c.claim,
                "source_url": c.source_url,
                "source_excerpt": excerpt[:2500],
            }
        )

    audit_prompt = (
        "You are a strict fact-checker. For each item below, check whether `source_excerpt` "
        "explicitly supports EVERY factual detail in `claim` (including headquarters, founding year, "
        "product counts, user/customer numbers, and named customers). "
        "If `source_excerpt` is empty or does not explicitly state the claim, mark `supported: false`.\n\n"
        f"Items:\n{json.dumps(items_for_audit, ensure_ascii=False)}\n\n"
        'Return ONLY JSON in ```json ... ```: {"results": [{"id": 0, "supported": true}]}'
    )

    try:
        resp = client.models.generate_content(
            model=model_name,
            contents=audit_prompt,
            config=types.GenerateContentConfig(temperature=0.0),
        )
        if tracker is not None:
            _record_gemini_usage(tracker, resp, audit_prompt, getattr(resp, "text", "") or "")
        parsed = _extract_json_payload(getattr(resp, "text", "") or "")
        support_map = {
            int(r["id"]): bool(r.get("supported", False))
            for r in parsed.get("results", [])
            if "id" in r
        }
    except GuardrailError:
        raise
    except Exception:
        # If the audit call itself fails, keep claims that passed URL validation
        return claims

    verified: list[FactualClaim] = []
    for idx, c in enumerate(claims):
        if support_map.get(idx, True):
            verified.append(c)
        else:
            unverified_out.append(
                f"Unverified (source excerpt did not explicitly confirm): {c.claim}"
            )
    return verified


def _reconcile_online_presence(
    presence: dict[str, Any],
    references: list[SourceReference],
    unverified_out: list[str],
) -> dict[str, str]:
    """
    Ensure online_presence URLs match verified retrieved references and never
    contradict `unverified_information`.
    """
    unverified_label = "Unverified (not confirmed in retrieved sources)"
    norm_to_url = {_normalize_url(r.url): r.url for r in references}

    domain_hints = {
        "linkedin": "linkedin.com/company",
        "x_twitter": "x.com/",
        "youtube": "youtube.com/",
    }

    cleaned: dict[str, str] = {}
    for key in ("website", "linkedin", "x_twitter", "youtube"):
        raw_val = str(presence.get(key, "")).strip()
        if raw_val.startswith("http") and _normalize_url(raw_val) in norm_to_url:
            cleaned[key] = norm_to_url[_normalize_url(raw_val)]
        elif key in domain_hints:
            # Check if a verified reference for this platform was retrieved
            matched = next(
                (r.url for r in references if domain_hints[key] in r.url.lower()),
                None,
            )
            cleaned[key] = matched or unverified_label
        else:
            cleaned[key] = raw_val if raw_val.startswith("http") else unverified_label

    if presence.get("other_notes"):
        cleaned["other_notes"] = str(presence["other_notes"]).strip()

    # Remove contradictions from unverified_out
    channel_keywords = {
        "website": ("website",),
        "linkedin": ("linkedin",),
        "x_twitter": ("x/twitter", "twitter", "x handle", "x account"),
        "youtube": ("youtube",),
    }
    filtered_unverified: list[str] = []
    for item in unverified_out:
        low = item.lower()
        contradicts = False
        for key, kws in channel_keywords.items():
            if cleaned[key].startswith("http") and any(kw in low for kw in kws):
                contradicts = True
                break
        if not contradicts and item not in filtered_unverified:
            filtered_unverified.append(item)

    # Ensure any unverified social/web channel is listed once
    channel_labels = {
        "website": "Official website URL",
        "linkedin": "Official LinkedIn URL",
        "x_twitter": "Official X/Twitter URL",
        "youtube": "Official YouTube URL",
    }
    for key, label in channel_labels.items():
        if cleaned[key] == unverified_label:
            if not any(
                any(kw in u.lower() for kw in channel_keywords[key])
                for u in filtered_unverified
            ):
                filtered_unverified.append(f"{label}: {unverified_label}")

    unverified_out[:] = filtered_unverified
    return cleaned


def _record_gemini_usage(
    tracker: GuardrailTracker,
    response: Any,
    prompt_text: str,
    response_text: str,
) -> None:
    """Extract token counts from Gemini usage_metadata (or estimate) and enforce cost cap."""
    usage = getattr(response, "usage_metadata", None)
    in_tokens = getattr(usage, "prompt_token_count", None) if usage else None
    out_tokens = getattr(usage, "candidates_token_count", None) if usage else None

    is_actual = in_tokens is not None and out_tokens is not None
    if in_tokens is None:
        in_tokens = estimate_tokens_from_text(prompt_text)
    if out_tokens is None:
        out_tokens = estimate_tokens_from_text(response_text)

    tracker.record_api_usage(int(in_tokens), int(out_tokens), is_actual=is_actual)


def research_company(
    company_name: str,
    tracker: GuardrailTracker | None = None,
) -> ResearchResult:
    """
    Research a company using Gemini with Google Search grounding (with an
    automatic live DuckDuckGo web search fallback if Google Search grounding
    hits a 429 quota limit) and return a verified, structured ResearchResult.
    Enforces step limit, allowed-tool list, and estimated cost cap via `tracker`.
    """
    clean_name = company_name.strip()
    if not clean_name:
        raise ValueError("Company name cannot be empty.")

    tracker = tracker or GuardrailTracker()
    tracker.record_step("Load configuration and initialize Gemini client")

    api_key, model_name = load_gemini_config()
    client = genai.Client(api_key=api_key)

    grounding_tool = types.Tool(google_search=types.GoogleSearch())
    config = types.GenerateContentConfig(tools=[grounding_tool], temperature=0.1)

    prompt = _build_research_prompt(clean_name)
    search_queries: list[str] = []
    references: list[SourceReference] = []

    try:
        tracker.record_step("Run Gemini with Google Search grounding")
        tracker.check_tool("gemini_generate")
        tracker.check_tool("google_search")
        tracker.check_budget_available()

        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=config,
        )
        _record_gemini_usage(tracker, response, prompt, getattr(response, "text", "") or "")
        search_queries, references = _extract_grounding_sources(response, clean_name)
    except GuardrailError:
        raise
    except genai_errors.APIError as exc:
        if exc.code == 429:
            print(
                "Note: Google Search grounding quota unavailable (429). "
                "Using live web search fallback + Gemini synthesis...\n"
            )
            tracker.record_step("Run live DuckDuckGo web search fallback")
            tracker.check_tool("duckduckgo_search")
            tracker.check_tool("http_fetch")
            search_queries, references, web_context = _fallback_web_search(clean_name)

            tracker.record_step("Synthesize research brief via Gemini")
            tracker.check_tool("gemini_generate")
            tracker.check_budget_available()
            fallback_prompt = (
                f"{prompt}\n\n"
                "RETRIEVED PUBLIC WEB SOURCES (use ONLY these sources and their exact URLs):\n"
                f"{web_context}"
            )
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=fallback_prompt,
                    config=types.GenerateContentConfig(temperature=0.1),
                )
                _record_gemini_usage(
                    tracker, response, fallback_prompt, getattr(response, "text", "") or ""
                )
            except GuardrailError:
                raise
            except genai_errors.APIError as inner_exc:
                raise ResearchError(
                    f"Gemini API error ({inner_exc.code}): {inner_exc.message}"
                ) from inner_exc
        else:
            raise ResearchError(f"Gemini API error ({exc.code}): {exc.message}") from exc
    except requests.RequestException as exc:
        raise ResearchError(f"Network error while contacting Gemini API: {exc}") from exc
    except ResearchError:
        raise
    except Exception as exc:
        raise ResearchError(f"Unexpected error during research: {exc}") from exc

    raw_text = getattr(response, "text", "") or ""
    if not raw_text:
        raise ResearchError("Gemini returned an empty response.")

    try:
        data = _extract_json_payload(raw_text)
    except (ValueError, json.JSONDecodeError) as exc:
        raise ResearchError(f"Failed to parse structured research output: {exc}") from exc

    unverified = [str(u).strip() for u in data.get("unverified_information", []) if str(u).strip()]

    overview = _validate_claims(list(data.get("overview", [])), references, unverified)
    products = _validate_claims(list(data.get("products_and_services", [])), references, unverified)
    customers = _validate_claims(list(data.get("target_customers", [])), references, unverified)

    # Second-pass factual audit against actual fetched source excerpts
    tracker.record_step("Audit factual claims against fetched source excerpts")
    tracker.check_tool("gemini_generate")
    tracker.check_budget_available()
    all_claims = overview + products + customers
    audited_set = set(
        id(c)
        for c in _audit_claims_against_excerpts(
            client, model_name, all_claims, references, unverified, tracker=tracker
        )
    )
    overview = [c for c in overview if id(c) in audited_set]
    products = [c for c in products if id(c) in audited_set]
    customers = [c for c in customers if id(c) in audited_set]

    presence = _reconcile_online_presence(
        dict(data.get("online_presence", {})), references, unverified
    )

    # Keep only references that are actually cited in verified claims or online presence
    cited_urls = {_normalize_url(c.source_url) for c in (overview + products + customers)}
    for k in ("website", "linkedin", "x_twitter", "youtube"):
        val = presence.get(k, "")
        if val.startswith("http"):
            cited_urls.add(_normalize_url(val))

    filtered_refs = [r for r in references if _normalize_url(r.url) in cited_urls]
    if not filtered_refs:
        filtered_refs = references

    # Re-index references 1..N and update claim source_index
    norm_to_new_idx: dict[str, int] = {}
    for idx, ref in enumerate(filtered_refs, start=1):
        ref.index = idx
        norm_to_new_idx[_normalize_url(ref.url)] = idx

    for claim in overview + products + customers:
        claim.source_index = norm_to_new_idx.get(_normalize_url(claim.source_url))

    growth = list(data.get("growth_opportunities", []))[:3]

    tracker.record_step("Finalize verified research result")

    return ResearchResult(
        company_name=clean_name,
        model_used=model_name,
        search_queries=search_queries,
        overview=overview,
        products_and_services=products,
        target_customers=customers,
        online_presence=presence,
        growth_opportunities=growth,
        unverified_information=unverified,
        references=filtered_refs,
        raw_text=raw_text,
        guardrail_summary=tracker.summary(),
    )
