"""
guardrails.py
-------------
Safety and governance guardrails for the Business Research Agent:
1. Step Limit: Configurable maximum agent steps per run.
2. Allowed-Tool List: Explicit allowlist of permitted tools.
3. Cost Cap: Configurable maximum estimated API budget (USD) per run.
4. Human Approval: Explicit human confirmation before any external write action.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

from dotenv import load_dotenv

DEFAULT_ALLOWED_TOOLS: tuple[str, ...] = (
    "google_search",
    "duckduckgo_search",
    "http_fetch",
    "gemini_generate",
    "save_report",
)


class GuardrailError(Exception):
    """Base exception raised when any agent guardrail blocks execution."""


class StepLimitExceededError(GuardrailError):
    """Raised when the agent reaches or exceeds MAX_AGENT_STEPS."""


class ToolNotAllowedError(GuardrailError):
    """Raised when the agent attempts to call a tool not on ALLOWED_TOOLS."""


class CostCapExceededError(GuardrailError):
    """Raised when estimated API usage reaches or exceeds MAX_RUN_COST_USD."""


class ApprovalRejectedError(GuardrailError):
    """Raised when a human rejects or fails to confirm an external write action."""


@dataclass
class GuardrailConfig:
    """Configuration for the four agent guardrails, loaded from .env."""

    max_steps: int = 10
    allowed_tools: frozenset[str] = field(
        default_factory=lambda: frozenset(DEFAULT_ALLOWED_TOOLS)
    )
    max_cost_usd: float = 0.10
    # Conservative default estimate per 1M tokens when exact provider billing is unavailable
    input_cost_per_1m_tokens: float = 0.15
    output_cost_per_1m_tokens: float = 0.60

    @classmethod
    def from_env(cls) -> "GuardrailConfig":
        """Load guardrail settings from environment variables / .env with safe defaults."""
        load_dotenv()

        max_steps_raw = os.getenv("MAX_AGENT_STEPS", "10").strip()
        max_cost_raw = os.getenv("MAX_RUN_COST_USD", "0.10").strip()
        tools_raw = os.getenv("ALLOWED_TOOLS", "").strip()

        try:
            max_steps = max(1, int(max_steps_raw))
        except ValueError:
            max_steps = 10

        try:
            max_cost_usd = max(0.0, float(max_cost_raw))
        except ValueError:
            max_cost_usd = 0.10

        if tools_raw:
            allowed_tools = frozenset(
                t.strip().lower() for t in tools_raw.split(",") if t.strip()
            )
        else:
            allowed_tools = frozenset(DEFAULT_ALLOWED_TOOLS)

        return cls(
            max_steps=max_steps,
            allowed_tools=allowed_tools,
            max_cost_usd=max_cost_usd,
        )


@dataclass
class GuardrailTracker:
    """Tracks runtime steps, tool calls, and estimated API cost for a single run."""

    config: GuardrailConfig = field(default_factory=GuardrailConfig.from_env)
    steps_used: int = 0
    step_log: list[str] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)
    input_tokens_used: int = 0
    output_tokens_used: int = 0
    tokens_are_actual: bool = True
    estimated_cost_usd: float = 0.0
    cost_is_estimate: bool = True

    def record_step(self, description: str) -> int:
        """
        Increment the step counter and stop execution if `max_steps` is exceeded.
        """
        if self.steps_used >= self.config.max_steps:
            raise StepLimitExceededError(
                f"Step limit reached: executed {self.steps_used}/{self.config.max_steps} "
                f"allowed steps. Stopped before '{description}'."
            )
        self.steps_used += 1
        self.step_log.append(f"Step {self.steps_used}/{self.config.max_steps}: {description}")
        return self.steps_used

    def check_tool(self, tool_name: str) -> str:
        """
        Verify `tool_name` is on the explicit allowlist before calling it.
        """
        normalized = tool_name.strip().lower()
        if normalized not in self.config.allowed_tools:
            allowed_str = ", ".join(sorted(self.config.allowed_tools))
            raise ToolNotAllowedError(
                f"Blocked tool '{tool_name}': not in allowed-tool list [{allowed_str}]."
            )
        self.tools_called.append(normalized)
        return normalized

    def check_budget_available(self) -> None:
        """Prevent starting a new API call if the estimated budget is already exhausted."""
        if self.estimated_cost_usd >= self.config.max_cost_usd:
            raise CostCapExceededError(
                f"Cost cap reached: estimated usage ${self.estimated_cost_usd:.6f} "
                f">= budget ${self.config.max_cost_usd:.6f} (estimate; exact provider "
                "billing data is not returned by the generate_content API)."
            )

    def record_api_usage(
        self,
        input_tokens: int,
        output_tokens: int,
        is_actual: bool = True,
    ) -> float:
        """
        Record token usage and update estimated USD cost.
        Raises CostCapExceededError if the budget cap is exceeded.
        """
        if not is_actual:
            self.tokens_are_actual = False
        self.input_tokens_used += max(0, input_tokens)
        self.output_tokens_used += max(0, output_tokens)

        added_cost = (
            (max(0, input_tokens) / 1_000_000) * self.config.input_cost_per_1m_tokens
            + (max(0, output_tokens) / 1_000_000) * self.config.output_cost_per_1m_tokens
        )
        self.estimated_cost_usd += added_cost

        if self.estimated_cost_usd > self.config.max_cost_usd:
            raise CostCapExceededError(
                f"Cost cap exceeded: estimated usage ${self.estimated_cost_usd:.6f} "
                f"> budget ${self.config.max_cost_usd:.6f} (estimate; exact provider "
                "billing data is unavailable)."
            )
        return self.estimated_cost_usd

    def summary(self) -> str:
        """Return a human-readable summary of guardrail usage for the run."""
        return (
            f"Steps: {self.steps_used}/{self.config.max_steps} | "
            f"Est. Cost: ${self.estimated_cost_usd:.6f}/${self.config.max_cost_usd:.4f} "
            f"(estimate; tokens: {self.input_tokens_used} in / {self.output_tokens_used} out)"
        )


def estimate_tokens_from_text(text: str) -> int:
    """Fallback token estimator (~4 characters per token) if usage metadata is missing."""
    return max(1, len(text) // 4) if text else 0


def require_human_approval(
    action_description: str,
    target: str,
    prompt_fn: Callable[[str], str] = input,
) -> bool:
    """
    Require explicit human confirmation before any external write, publish,
    send, or posting action. Never auto-approves.

    Args:
        action_description: What external action is being requested.
        target: Destination or artifact involved (e.g., email, webhook, GitHub).
        prompt_fn: Input function (injectable for automated testing).

    Returns:
        True if explicitly approved ('y' or 'yes').

    Raises:
        ApprovalRejectedError: If rejected, empty, or interrupted.
    """
    prompt_text = (
        f"\n[HUMAN APPROVAL REQUIRED]\n"
        f"Action: {action_description}\n"
        f"Target: {target}\n"
        f"Approve this external write action? (type 'yes' or 'y' to confirm): "
    )
    try:
        answer = prompt_fn(prompt_text).strip().lower()
    except (EOFError, KeyboardInterrupt) as exc:
        raise ApprovalRejectedError(
            f"Human approval cancelled/rejected for '{action_description}'."
        ) from exc

    if answer in ("y", "yes"):
        return True

    raise ApprovalRejectedError(
        f"Human approval rejected for '{action_description}' (response: '{answer or 'empty'}')."
    )
