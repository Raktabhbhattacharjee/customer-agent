"""Shared dataclasses and contracts for the SupportDesk agent runtime.

Uses only Python standard-library types so the agent layer remains decoupled
from Django HTTP requests and any future LLM provider or SDK.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class AgentContext:
    """Authenticated user and conversation context passed into the agent runtime."""

    user_id: int
    username: str
    display_name: str
    email: str
    is_staff: bool
    conversation_id: int | None = None
    focused_order_number: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class ToolCall:
    """A single requested invocation of a registered internal tool."""

    id: str
    name: str
    args: dict[str, Any] = field(default_factory=dict)
    is_write: bool = False
    friendly_status: str = ""


@dataclass(slots=True)
class ToolResult:
    """Structured outcome returned by a registered internal tool."""

    tool_call_id: str
    name: str
    ok: bool
    duration_ms: int = 0
    summary: str = ""
    data: dict[str, Any] | list[Any] | None = None
    error_code: str | None = None


@dataclass(slots=True)
class PendingConfirmation:
    """A write action awaiting explicit user confirmation before execution."""

    action_id: str
    tool_name: str
    args: dict[str, Any] = field(default_factory=dict)
    title: str = ""
    description: str = ""
    confirm_label: str = "Confirm"
    cancel_label: str = "Keep as is"
    tone: str = "warning"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AgentEvent:
    """Lifecycle event emitted via the Runner's optional `on_event` callback."""

    event: str
    data: dict[str, Any] = field(default_factory=dict)
    staff_only: bool = False
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AgentRunRecord:
    """In-memory observability record for a single agent execution run."""

    run_id: str
    created_at: str = field(default_factory=utc_now_iso)
    actor_email: str = ""
    actor_name: str = ""
    actor_role: str = "customer"
    planner_name: str = "deterministic"
    conversation_id: int | None = None
    message: str = ""
    intent: str = ""
    agents_invoked: list[str] = field(default_factory=list)
    status: str = "success"
    total_duration_ms: int = 0
    steps: list[dict[str, Any]] = field(default_factory=list)
    guardrail_flags: list[str] = field(default_factory=list)
    citation: str = ""
    reply_preview: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AgentResponse:
    """Internal response contract returned by the Runner to the HTTP boundary."""

    run_id: str
    conversation_id: int | None
    reply: str
    intent: str
    agents_invoked: list[str] = field(default_factory=list)
    status: str = "success"
    card: dict[str, Any] | None = None
    citation: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)
    confirmation_required: PendingConfirmation | dict[str, Any] | None = None
    context: dict[str, Any] | None = None
    focused_order_number: str | None = None
    trace: list[dict[str, Any]] | None = None

    def to_dict(self, *, include_trace: bool = False) -> dict[str, Any]:
        """Serialize response for JSON transport, excluding `trace` by default."""
        confirmation = (
            self.confirmation_required.to_dict()
            if isinstance(self.confirmation_required, PendingConfirmation)
            else self.confirmation_required
        )
        payload: dict[str, Any] = {
            "run_id": self.run_id,
            "conversation_id": self.conversation_id,
            "reply": self.reply,
            "intent": self.intent,
            "agents_invoked": list(self.agents_invoked),
            "status": self.status,
            "card": self.card,
            "citation": self.citation,
            "actions": list(self.actions),
            "confirmation_required": confirmation,
            "context": self.context,
            "focused_order_number": self.focused_order_number,
        }
        if include_trace:
            payload["trace"] = list(self.trace) if self.trace is not None else []
        return payload
