"""Intent router and multi-subagent dispatcher.

Supports optional `BaseLLMProvider` planning (e.g., `GeminiLLMProvider`) with
automatic fallback to deterministic routing. Contains no direct database
operations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .agents.base import AgentResult, BaseSubagent
from .llm import BaseLLMProvider, LLMRoutePlan, VALID_AGENTS, VALID_INTENTS, get_llm_provider
from .types import AgentContext

_ORDER_CODE_RE = re.compile(r"\bORD-[A-Z0-9-]+\b")
_REFUND_CODE_RE = re.compile(r"\bREF-[A-Z0-9-]+\b")
_SKU_CODE_RE = re.compile(r"\bSKU-[A-Z0-9-]+\b")

_POLICY_KEYWORDS = (
    "policy",
    "how long",
    "return rule",
    "return procedure",
    "return window",
    "shipping guideline",
    "delivery guideline",
    "cancellation policy",
    "cancel policy",
    "refund policy",
    "warranty",
    "care instruction",
    "internal sop",
    "escalation",
    "goodwill",
    "staff guideline",
)

_CANCEL_KEYWORDS = ("cancel", "stop order", "abort")
_ACCOUNT_KEYWORDS = ("my account", "my data", "my profile", "my info", "who am i", "my email")
_PRODUCT_KEYWORDS = ("product", "products", "stock", "price", "how much", "catalog", "available")
_TRACK_KEYWORDS = (
    "order",
    "arrive",
    "arrival",
    "eta",
    "timeline",
    "track",
    "where",
    "happened",
    "status",
    "delivery",
)
_REFUND_REQUEST_KEYWORDS = (
    "request a refund",
    "request refund",
    "submit refund",
    "create refund",
    "file a refund",
    "want a refund",
    "need a refund",
    "apply for a refund",
)
_REFUND_ELIGIBILITY_KEYWORDS = (
    "eligible",
    "eligibility",
    "qualify",
    "can i get a refund",
    "can i refund",
)
_FOLLOWUP_TOKENS = ("it", "that", "this")


@dataclass(slots=True)
class RouteDecision:
    """Structured routing output consumed by the Runner."""

    intent: str
    agents: list[str] = field(default_factory=list)
    sub_intents: dict[str, str] = field(default_factory=dict)
    is_confirmation: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
    planner_name: str = "deterministic"


class AgentRouter:
    """Intent classifier supporting optional LLM planning with deterministic fallback."""

    def __init__(
        self,
        llm_provider: BaseLLMProvider | None = None,
        *,
        use_default_llm: bool = True,
    ) -> None:
        if llm_provider is not None:
            self._llm: BaseLLMProvider | None = llm_provider
        elif use_default_llm:
            self._llm = get_llm_provider()
        else:
            self._llm = None
        self.planner_name: str = self._llm.provider_name if self._llm is not None else "deterministic"

    def route(
        self,
        message: str,
        ctx: AgentContext,
        *,
        confirm_action: dict[str, Any] | None = None,
    ) -> RouteDecision:
        if confirm_action is not None:
            return RouteDecision(
                intent="confirm_action",
                agents=[],
                is_confirmation=True,
                extra={"confirm_action": confirm_action},
                planner_name="deterministic",
            )

        text = (message or "").strip()
        if text and self._llm is not None:
            plan = self._llm.plan_route(text, ctx)
            if plan is not None:
                decision = self._decision_from_llm_plan(plan)
                if decision is not None:
                    return decision

        return self._route_deterministic(text, ctx)

    def _decision_from_llm_plan(self, plan: LLMRoutePlan) -> RouteDecision | None:
        if plan.intent not in VALID_INTENTS:
            return None

        agents: list[str] = []
        for agent_name in plan.agents:
            if agent_name in VALID_AGENTS and agent_name not in agents:
                agents.append(agent_name)

        if plan.intent == "fallback_help":
            agents = []
        elif not agents:
            return None

        sub_intents: dict[str, str] = {}
        if "order_agent" in agents:
            sub_intents["order_agent"] = plan.order_sub_intent or (
                plan.intent
                if plan.intent in ("track_order", "cancel_order", "account_summary", "product_lookup")
                else "track_order"
            )
        if "refund_agent" in agents:
            sub_intents["refund_agent"] = plan.refund_sub_intent or (
                plan.intent
                if plan.intent in ("refund_history", "request_refund")
                else "refund_history"
            )
        if "policy_agent" in agents:
            sub_intents["policy_agent"] = "policy_question"

        extra: dict[str, Any] = {}
        if (plan.order_number or "").strip():
            extra["order_number"] = (plan.order_number or "").strip().upper()
        if (plan.request_number or "").strip():
            extra["request_number"] = (plan.request_number or "").strip().upper()
        if (plan.product_query or "").strip():
            extra["query"] = (plan.product_query or "").strip()
        if (plan.refund_amount or "").strip():
            extra["refund_amount"] = (plan.refund_amount or "").strip()
        if (plan.refund_reason or "").strip():
            extra["reason"] = (plan.refund_reason or "").strip()
        if (plan.policy_category or "").strip():
            extra["category"] = (plan.policy_category or "").strip()
        if (plan.policy_query or "").strip():
            extra["policy_query"] = (plan.policy_query or "").strip()

        return RouteDecision(
            intent=plan.intent,
            agents=agents,
            sub_intents=sub_intents,
            extra=extra,
            planner_name=self._llm.provider_name if self._llm is not None else "deterministic",
        )

    def _route_deterministic(self, text: str, ctx: AgentContext) -> RouteDecision:
        lower = text.lower()
        upper = text.upper()

        has_order_id = bool(_ORDER_CODE_RE.search(upper))
        has_refund_id = bool(_REFUND_CODE_RE.search(upper))
        has_sku = bool(_SKU_CODE_RE.search(upper))

        has_policy_signal = any(k in lower for k in _POLICY_KEYWORDS)
        has_cancel_policy_phrase = "cancellation policy" in lower or "cancel policy" in lower
        has_cancel_action = (
            any(k in lower for k in _CANCEL_KEYWORDS)
            and not (has_cancel_policy_phrase and not has_order_id and "and cancel" not in lower)
        )
        has_refund_word = "refund" in lower or "money back" in lower
        has_refund_request = any(k in lower for k in _REFUND_REQUEST_KEYWORDS)
        has_refund_elig = any(k in lower for k in _REFUND_ELIGIBILITY_KEYWORDS)
        has_account = any(k in lower for k in _ACCOUNT_KEYWORDS)
        has_product = has_sku or any(k in lower for k in _PRODUCT_KEYWORDS)
        has_track = has_order_id or any(k in lower for k in _TRACK_KEYWORDS)
        has_followup = bool(ctx.focused_order_number) and any(
            re.search(rf"\b{tok}\b", lower) for tok in _FOLLOWUP_TOKENS
        )

        # 1. Explicit refund ticket lookup (REF-XXXX)
        if has_refund_id:
            agents = ["refund_agent"]
            sub_intents = {"refund_agent": "refund_history"}
            if has_policy_signal:
                agents.append("policy_agent")
                sub_intents["policy_agent"] = "policy_question"
            return RouteDecision(
                intent="refund_history",
                agents=agents,
                sub_intents=sub_intents,
            )

        # 2. Refund request / eligibility (supports multi-agent with Policy Agent)
        if has_refund_request or has_refund_elig:
            agents = ["refund_agent"]
            sub_intents = {
                "refund_agent": "refund_eligibility" if (has_refund_elig and not has_refund_request) else "request_refund"
            }
            if has_policy_signal:
                agents.append("policy_agent")
                sub_intents["policy_agent"] = "policy_question"
            return RouteDecision(
                intent="request_refund",
                agents=agents,
                sub_intents=sub_intents,
            )

        # 3. Order cancellation (supports multi-agent with Policy Agent)
        if has_cancel_action and not has_cancel_policy_phrase:
            agents = ["order_agent"]
            sub_intents = {"order_agent": "cancel_order"}
            if has_policy_signal:
                agents.append("policy_agent")
                sub_intents["policy_agent"] = "policy_question"
            return RouteDecision(
                intent="cancel_order",
                agents=agents,
                sub_intents=sub_intents,
            )

        # 4. Cancellation with explicit policy phrase + order ID (both agents)
        if has_cancel_policy_phrase and has_order_id:
            return RouteDecision(
                intent="cancel_order",
                agents=["order_agent", "policy_agent"],
                sub_intents={
                    "order_agent": "cancel_order",
                    "policy_agent": "policy_question",
                },
            )

        # 5. Pure policy / knowledge question (optionally paired with order/refund)
        if has_policy_signal:
            agents = ["policy_agent"]
            sub_intents = {"policy_agent": "policy_question"}
            if has_order_id:
                agents.insert(0, "order_agent")
                sub_intents["order_agent"] = "track_order"
            return RouteDecision(
                intent="policy_question",
                agents=agents,
                sub_intents=sub_intents,
            )

        # 6. General refund history
        if has_refund_word:
            return RouteDecision(
                intent="refund_history",
                agents=["refund_agent"],
                sub_intents={"refund_agent": "refund_history"},
            )

        # 7. Account summary
        if has_account:
            return RouteDecision(
                intent="account_summary",
                agents=["order_agent"],
                sub_intents={"order_agent": "account_summary"},
            )

        # 8. Product / stock lookup
        if has_product and not has_order_id:
            return RouteDecision(
                intent="product_lookup",
                agents=["order_agent"],
                sub_intents={"order_agent": "product_lookup"},
            )

        # 9. Order tracking or contextual follow-up
        if has_track or has_followup:
            return RouteDecision(
                intent="track_order",
                agents=["order_agent"],
                sub_intents={"order_agent": "track_order"},
            )

        # 10. Unsupported / greeting / ambiguous request
        return RouteDecision(intent="fallback_help", agents=[])

    def dispatch(
        self,
        decision: RouteDecision,
        message: str,
        ctx: AgentContext,
        subagents: dict[str, BaseSubagent],
    ) -> list[AgentResult]:
        """Execute each subagent selected by `decision` in order."""
        results: list[AgentResult] = []
        for agent_name in decision.agents:
            subagent = subagents.get(agent_name)
            if subagent is None:
                continue
            sub_intent = decision.sub_intents.get(agent_name, decision.intent)
            results.append(
                subagent.handle(
                    message,
                    ctx,
                    intent=sub_intent,
                    extra=decision.extra,
                )
            )
        return results
