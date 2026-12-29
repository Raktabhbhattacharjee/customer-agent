"""Shared `BaseSubagent` abstraction and `AgentResult` contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

from orders.agent.retriever import BaseKnowledgeRetriever, PolicyHit
from orders.agent.tools import execute_tool
from orders.agent.types import AgentContext, PendingConfirmation, ToolResult


@dataclass(slots=True)
class AgentResult:
    """Structured result returned by every specialized subagent."""

    agent_name: str
    reply: str = ""
    intent: str = ""
    ok: bool = True
    card: dict[str, Any] | None = None
    citation: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)
    confirmation_required: PendingConfirmation | None = None
    context_data: dict[str, Any] | None = None
    focused_order_number: str | None = None
    tool_results: list[ToolResult] = field(default_factory=list)
    guardrail_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.confirmation_required is not None:
            payload["confirmation_required"] = self.confirmation_required.to_dict()
        return payload


class BaseSubagent(ABC):
    """Consistent interface and permission-scoped tool access for subagents."""

    name: str = "base_subagent"
    allowed_tools: frozenset[str] = frozenset()

    def __init__(self, retriever: BaseKnowledgeRetriever | None = None) -> None:
        self._retriever = retriever

    def can_use_tool(self, tool_name: str) -> bool:
        """Return True if this subagent is permitted to call `tool_name`."""
        return tool_name in self.allowed_tools

    def call_tool(
        self,
        tool_name: str,
        args: dict[str, Any] | None,
        ctx: AgentContext,
        *,
        tool_call_id: str | None = None,
        confirmed: bool = False,
    ) -> ToolResult:
        """Invoke an assigned tool via the shared `TOOL_REGISTRY`."""
        if not self.can_use_tool(tool_name):
            return ToolResult(
                tool_call_id=tool_call_id or "blocked",
                name=tool_name,
                ok=False,
                duration_ms=0,
                summary=f"Subagent '{self.name}' is not permitted to call tool '{tool_name}'.",
                error_code="tool_not_allowed",
            )
        return execute_tool(
            tool_name,
            args,
            ctx,
            tool_call_id=tool_call_id,
            confirmed=confirmed,
            retriever=self._retriever,
        )

    def retrieve_knowledge(
        self,
        query: str,
        category: str | None,
        ctx: AgentContext,
        *,
        limit: int = 3,
    ) -> list[PolicyHit]:
        """Retrieve permitted knowledge documents through the injected retriever."""
        if self._retriever is None:
            raise RuntimeError(
                f"Subagent '{self.name}' has no knowledge retriever configured."
            )
        return self._retriever.retrieve(
            query=query,
            category=category,
            is_staff=ctx.is_staff,
            limit=limit,
        )

    @abstractmethod
    def handle(
        self,
        message: str,
        ctx: AgentContext,
        *,
        intent: str = "",
        extra: dict[str, Any] | None = None,
    ) -> AgentResult:
        """Handle a routed user request and return a structured `AgentResult`."""
