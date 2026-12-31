"""Policy & Knowledge specialized subagent."""

from __future__ import annotations

from typing import Any

from orders.agent.retriever import BaseKnowledgeRetriever, KeywordPolicyRetriever
from orders.agent.types import AgentContext

from .base import AgentResult, BaseSubagent

_CATEGORY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("cancellations", ("cancel", "cancellation", "abort", "stop order")),
    ("shipping", ("ship", "shipping", "delivery", "deliver", "transit", "express", "dispatch")),
    ("refunds", ("refund", "return", "damaged", "reimburse", "payout", "money back")),
    ("products", ("product", "care", "warranty", "material", "dimension")),
    ("internal", ("internal", "sop", "escalation", "goodwill", "staff guideline")),
)


def _detect_category(lower: str, explicit_category: str | None) -> str | None:
    if explicit_category:
        return explicit_category.strip().lower() or None
    for category, keywords in _CATEGORY_KEYWORDS:
        if any(kw in lower for kw in keywords):
            return category
    return None


class PolicyKnowledgeAgent(BaseSubagent):
    """Answers policy and knowledge questions strictly from indexed documents."""

    name = "policy_agent"
    allowed_tools = frozenset({"search_knowledge_base"})

    def __init__(self, retriever: BaseKnowledgeRetriever | None = None) -> None:
        super().__init__(retriever=retriever if retriever is not None else KeywordPolicyRetriever())

    def handle(
        self,
        message: str,
        ctx: AgentContext,
        *,
        intent: str = "",
        extra: dict[str, Any] | None = None,
    ) -> AgentResult:
        text = (message or "").strip()
        lower = text.lower()
        params = extra or {}

        category = _detect_category(lower, params.get("category"))
        search_query = str(params.get("policy_query") or text).strip()
        hits = self.retrieve_knowledge(query=search_query, category=category, ctx=ctx, limit=3)
        if not hits and search_query != text:
            hits = self.retrieve_knowledge(query=text, category=category, ctx=ctx, limit=3)

        if not hits:
            return AgentResult(
                agent_name=self.name,
                intent=intent or "policy_question",
                ok=True,
                reply=(
                    "I couldn't find a matching indexed policy document in our knowledge base "
                    "for that question. Please contact support for official confirmation."
                ),
                citation="",
            )

        primary = hits[0]
        reply = primary.content_preview
        return AgentResult(
            agent_name=self.name,
            intent=intent or "policy_question",
            ok=True,
            reply=reply,
            citation=primary.citation,
        )
