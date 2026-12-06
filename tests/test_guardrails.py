"""
tests/test_guardrails.py
------------------------
Automated unit and integration tests for all four guardrails:
1. Step Limit
2. Allowed-Tool List
3. Cost Cap
4. Human Approval
"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from guardrails import (
    ApprovalRejectedError,
    CostCapExceededError,
    GuardrailConfig,
    GuardrailTracker,
    StepLimitExceededError,
    ToolNotAllowedError,
    require_human_approval,
)
import research_agent


class TestStepLimitGuardrail(unittest.TestCase):
    def test_allows_steps_within_limit_and_stops_when_exceeded(self) -> None:
        tracker = GuardrailTracker(GuardrailConfig(max_steps=2))
        self.assertEqual(tracker.record_step("Step one"), 1)
        self.assertEqual(tracker.record_step("Step two"), 2)

        with self.assertRaises(StepLimitExceededError) as ctx:
            tracker.record_step("Step three")

        self.assertIn("2/2", str(ctx.exception))
        self.assertIn("Step limit reached", str(ctx.exception))


class TestAllowedToolListGuardrail(unittest.TestCase):
    def test_allows_listed_tool_and_rejects_unlisted_tool(self) -> None:
        tracker = GuardrailTracker(
            GuardrailConfig(allowed_tools=frozenset({"google_search", "save_report"}))
        )
        self.assertEqual(tracker.check_tool("google_search"), "google_search")
        self.assertIn("google_search", tracker.tools_called)

        with self.assertRaises(ToolNotAllowedError) as ctx:
            tracker.check_tool("shell_exec")

        self.assertIn("Blocked tool 'shell_exec'", str(ctx.exception))


class TestCostCapGuardrail(unittest.TestCase):
    def test_tracks_estimated_cost_and_blocks_when_exceeded(self) -> None:
        tracker = GuardrailTracker(
            GuardrailConfig(
                max_cost_usd=0.0010,
                input_cost_per_1m_tokens=0.15,
                output_cost_per_1m_tokens=0.60,
            )
        )
        # 1000 input ($0.00015) + 500 output ($0.00030) = $0.00045 <= $0.0010
        cost = tracker.record_api_usage(input_tokens=1000, output_tokens=500)
        self.assertLess(cost, 0.0010)
        tracker.check_budget_available()

        # Exceed budget with another large call
        with self.assertRaises(CostCapExceededError) as ctx:
            tracker.record_api_usage(input_tokens=5000, output_tokens=2000)

        self.assertIn("estimate", str(ctx.exception).lower())

        # Subsequent pre-call check also blocks further API calls
        with self.assertRaises(CostCapExceededError):
            tracker.check_budget_available()


class TestHumanApprovalGuardrail(unittest.TestCase):
    def test_explicit_yes_approves_and_rejection_or_empty_blocks(self) -> None:
        self.assertTrue(
            require_human_approval(
                "Publish brief", "https://example.com", prompt_fn=lambda _: "yes"
            )
        )
        self.assertTrue(
            require_human_approval(
                "Publish brief", "https://example.com", prompt_fn=lambda _: "Y"
            )
        )

        for rejected_input in ("no", "n", "", "maybe"):
            with self.assertRaises(ApprovalRejectedError):
                require_human_approval(
                    "Send email",
                    "user@example.com",
                    prompt_fn=lambda _, val=rejected_input: val,
                )

    def test_eof_never_auto_approves(self) -> None:
        def raise_eof(_: str) -> str:
            raise EOFError()

        with self.assertRaises(ApprovalRejectedError):
            require_human_approval("Post update", "social", prompt_fn=raise_eof)


class TestGuardrailConfigFromEnv(unittest.TestCase):
    def test_loads_custom_env_values(self) -> None:
        with patch.dict(
            os.environ,
            {
                "MAX_AGENT_STEPS": "6",
                "MAX_RUN_COST_USD": "0.25",
                "ALLOWED_TOOLS": "google_search,gemini_generate",
            },
            clear=False,
        ):
            cfg = GuardrailConfig.from_env()
            self.assertEqual(cfg.max_steps, 6)
            self.assertAlmostEqual(cfg.max_cost_usd, 0.25)
            self.assertEqual(cfg.allowed_tools, frozenset({"google_search", "gemini_generate"}))


class TestResearchAgentGuardrailIntegration(unittest.TestCase):
    def test_research_company_stops_on_step_limit(self) -> None:
        tracker = GuardrailTracker(GuardrailConfig(max_steps=1))
        with patch("research_agent.load_gemini_config", return_value=("fake-key", "gemini-3.5-flash-lite")), \
             patch("research_agent.genai.Client"):
            with self.assertRaises(StepLimitExceededError):
                research_agent.research_company("Zoho Corporation", tracker=tracker)

    def test_research_company_blocks_disallowed_tool(self) -> None:
        # Remove google_search from allowlist
        tracker = GuardrailTracker(
            GuardrailConfig(max_steps=10, allowed_tools=frozenset({"gemini_generate"}))
        )
        with patch("research_agent.load_gemini_config", return_value=("fake-key", "gemini-3.5-flash-lite")), \
             patch("research_agent.genai.Client"):
            with self.assertRaises(ToolNotAllowedError):
                research_agent.research_company("Zoho Corporation", tracker=tracker)

    def test_research_company_blocks_when_budget_already_exhausted(self) -> None:
        tracker = GuardrailTracker(GuardrailConfig(max_steps=10, max_cost_usd=0.0))
        with patch("research_agent.load_gemini_config", return_value=("fake-key", "gemini-3.5-flash-lite")), \
             patch("research_agent.genai.Client"):
            with self.assertRaises(CostCapExceededError):
                research_agent.research_company("Zoho Corporation", tracker=tracker)

    def test_research_company_succeeds_within_guardrails(self) -> None:
        fake_json = """```json
{
  "overview": [{"claim": "Example Corp is a software company.", "source_url": "https://example.com"}],
  "products_and_services": [{"claim": "Example Cloud suite.", "source_url": "https://example.com"}],
  "target_customers": [{"claim": "SMBs.", "source_url": "https://example.com"}],
  "online_presence": {
    "website": "https://example.com",
    "linkedin": "Unverified (not confirmed in retrieved sources)",
    "x_twitter": "Unverified (not confirmed in retrieved sources)",
    "youtube": "Unverified (not confirmed in retrieved sources)"
  },
  "growth_opportunities": [
    {"title": "Idea 1", "rationale": "R1"},
    {"title": "Idea 2", "rationale": "R2"},
    {"title": "Idea 3", "rationale": "R3"}
  ],
  "unverified_information": []
}
```"""
        fake_audit_json = '```json\n{"results": [{"id": 0, "supported": true}, {"id": 1, "supported": true}, {"id": 2, "supported": true}]}\n```'

        chunk = SimpleNamespace(web=SimpleNamespace(uri="https://example.com", title="Example"))
        metadata = SimpleNamespace(web_search_queries=["Example Corp"], grounding_chunks=[chunk])
        resp1 = SimpleNamespace(
            text=fake_json,
            candidates=[SimpleNamespace(grounding_metadata=metadata)],
            usage_metadata=SimpleNamespace(prompt_token_count=200, candidates_token_count=150),
        )
        resp2 = SimpleNamespace(
            text=fake_audit_json,
            candidates=[],
            usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=50),
        )

        mock_client = SimpleNamespace(
            models=SimpleNamespace(generate_content=unittest.mock.MagicMock(side_effect=[resp1, resp2]))
        )
        tracker = GuardrailTracker(GuardrailConfig(max_steps=10, max_cost_usd=0.10))

        with patch("research_agent.load_gemini_config", return_value=("fake-key", "gemini-3.5-flash-lite")), \
             patch("research_agent.genai.Client", return_value=mock_client), \
             patch("research_agent.resolve_and_verify_url", return_value=("https://example.com", 200, True, "Example Corp software")):
            result = research_agent.research_company("Example Corp", tracker=tracker)

        self.assertEqual(result.company_name, "Example Corp")
        self.assertGreater(tracker.steps_used, 0)
        self.assertLessEqual(tracker.steps_used, 10)
        self.assertGreater(tracker.estimated_cost_usd, 0.0)
        self.assertIn("Steps:", result.guardrail_summary)


if __name__ == "__main__":
    unittest.main()
