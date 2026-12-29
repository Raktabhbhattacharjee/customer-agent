"""Refund & Resolution specialized subagent."""

from __future__ import annotations

import re
import uuid
from decimal import Decimal, InvalidOperation
from typing import Any

from orders.agent.types import AgentContext, PendingConfirmation, ToolResult

from .base import AgentResult, BaseSubagent

_ORDER_CODE_RE = re.compile(r"\bORD-[A-Z0-9-]+\b")
_REFUND_CODE_RE = re.compile(r"\bREF-[A-Z0-9-]+\b")
_AMOUNT_RE = re.compile(r"(?:\$|usd\s*)(\d+(?:\.\d{1,2})?)", re.IGNORECASE)
_PLAIN_AMOUNT_RE = re.compile(r"\b(\d+(?:\.\d{1,2})?)\b")

_REASON_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("damaged", ("damaged", "broken", "cracked", "defective", "crack")),
    ("wrong_item", ("wrong item", "wrong product", "wrong color", "incorrect item")),
    ("not_as_described", ("not as described", "missing", "different")),
    ("late_delivery", ("late", "delayed", "arrived late")),
    ("changed_mind", ("changed mind", "no longer need", "unwanted")),
)

_REASON_LABELS = {
    "damaged": "Damaged item",
    "wrong_item": "Wrong item received",
    "not_as_described": "Item not as described",
    "late_delivery": "Late delivery",
    "changed_mind": "Changed mind",
    "other": "Other",
}


def _collect_flags(*results: ToolResult) -> list[str]:
    flags: list[str] = []
    for res in results:
        if isinstance(res.data, dict):
            for flag in res.data.get("guardrail_flags", ()):
                if flag not in flags:
                    flags.append(flag)
    return flags


def _detect_reason(lower: str, explicit_reason: str | None) -> str:
    if explicit_reason and explicit_reason in _REASON_LABELS:
        return explicit_reason
    for code, keywords in _REASON_KEYWORDS:
        if any(kw in lower for kw in keywords):
            return code
    return "other"


def _extract_amount(text: str, order_number: str) -> Decimal | None:
    currency_match = _AMOUNT_RE.search(text)
    if currency_match:
        try:
            return Decimal(currency_match.group(1))
        except InvalidOperation:
            return None

    # Ignore digits inside order/refund IDs when checking plain numbers.
    cleaned = _ORDER_CODE_RE.sub("", text.upper())
    cleaned = _REFUND_CODE_RE.sub("", cleaned)
    if order_number:
        cleaned = cleaned.replace(order_number.upper(), "")
    plain_match = _PLAIN_AMOUNT_RE.search(cleaned)
    if plain_match:
        try:
            return Decimal(plain_match.group(1))
        except InvalidOperation:
            return None
    return None


def _is_negative_amount_mention(text: str) -> bool:
    without_ids = _REFUND_CODE_RE.sub("", _ORDER_CODE_RE.sub("", text.upper()))
    return bool(re.search(r"(?:\$\s*-\s*\d+|-\d+(?:\.\d{1,2})?)", without_ids))


class RefundResolutionAgent(BaseSubagent):
    """Handles refund history, ticket lookup, eligibility checks, and refund proposals."""

    name = "refund_agent"
    allowed_tools = frozenset(
        {
            "get_refund_history",
            "get_order_details",
            "create_refund_request",
        }
    )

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

        ref_match = _REFUND_CODE_RE.search(text.upper())
        if ref_match or params.get("request_number"):
            code = str(params.get("request_number") or ref_match.group(0)).strip().upper()
            return self._handle_ticket_lookup(code, ctx)

        resolved_intent = intent or self._infer_intent(lower)
        if resolved_intent == "request_refund":
            return self._handle_refund_request_proposal(text, ctx, params)
        if resolved_intent == "refund_eligibility":
            return self._handle_eligibility_check(text, ctx, params)
        return self._handle_refund_history(text, ctx, params)

    def _infer_intent(self, lower: str) -> str:
        if any(k in lower for k in ("eligible", "eligibility", "qualify", "can i get a refund")):
            return "refund_eligibility"
        if any(
            k in lower
            for k in (
                "request a refund",
                "request refund",
                "submit refund",
                "create refund",
                "file a refund",
                "want a refund",
                "need a refund",
            )
        ):
            return "request_refund"
        return "refund_history"

    def _handle_ticket_lookup(self, request_number: str, ctx: AgentContext) -> AgentResult:
        res = self.call_tool("get_refund_history", {"request_number": request_number}, ctx)
        flags = _collect_flags(res)
        if not res.ok or not isinstance(res.data, dict):
            return AgentResult(
                agent_name=self.name,
                intent="refund_history",
                ok=False,
                reply=res.summary,
                tool_results=[res],
                guardrail_flags=flags,
            )

        refund = res.data["refunds"][0]
        reply = (
            f"{refund['request_number']} on {refund['order_number']}: "
            f"{refund['reason_label']} — amount ${refund['refund_amount']}. "
            f"Status: {refund['status_label']}."
        )
        # Defense-in-depth: tool strips agent_notes for customers, and we also guard here.
        if ctx.is_staff and refund.get("agent_notes"):
            reply += f" Internal note: {refund['agent_notes']}"

        return AgentResult(
            agent_name=self.name,
            intent="refund_history",
            ok=True,
            reply=reply,
            focused_order_number=refund["order_number"],
            tool_results=[res],
            guardrail_flags=flags,
        )

    def _handle_refund_history(
        self,
        text: str,
        ctx: AgentContext,
        params: dict[str, Any],
    ) -> AgentResult:
        order_match = _ORDER_CODE_RE.search(text.upper())
        order_number = str(params.get("order_number") or (order_match.group(0) if order_match else "")).strip().upper()
        args: dict[str, Any] = {}
        if order_number:
            args["order_number"] = order_number

        res = self.call_tool("get_refund_history", args, ctx)
        flags = _collect_flags(res)
        if not res.ok or not isinstance(res.data, dict):
            return AgentResult(
                agent_name=self.name,
                intent="refund_history",
                ok=False,
                reply=res.summary,
                tool_results=[res],
                guardrail_flags=flags,
            )

        refunds = res.data["refunds"]
        if not refunds:
            scope_note = f" for {order_number}" if order_number else ""
            return AgentResult(
                agent_name=self.name,
                intent="refund_history",
                ok=True,
                reply=f"You have no refund requests{scope_note}.",
                focused_order_number=order_number or None,
                tool_results=[res],
                guardrail_flags=flags,
            )

        items = [
            f"{r['request_number']} ({r['order_number']}, ${r['refund_amount']}, {r['status_label']})"
            for r in refunds[:5]
        ]
        pending = res.data.get("pending_count", 0)
        reply = (
            f"Found {res.data['count']} refund request(s) ({pending} pending or under review): "
            + "; ".join(items)
            + "."
        )
        return AgentResult(
            agent_name=self.name,
            intent="refund_history",
            ok=True,
            reply=reply,
            focused_order_number=order_number or refunds[0]["order_number"],
            tool_results=[res],
            guardrail_flags=flags,
        )

    def _handle_eligibility_check(
        self,
        text: str,
        ctx: AgentContext,
        params: dict[str, Any],
    ) -> AgentResult:
        order_match = _ORDER_CODE_RE.search(text.upper())
        order_number = (
            str(params.get("order_number") or "").strip().upper()
            or (order_match.group(0) if order_match else "")
            or (ctx.focused_order_number or "").upper()
        )
        if not order_number:
            return AgentResult(
                agent_name=self.name,
                intent="request_refund",
                ok=True,
                reply="Please share the order number (e.g. ORD-XXXX) so I can check refund eligibility.",
            )

        order_res = self.call_tool("get_order_details", {"order_number": order_number}, ctx)
        flags = _collect_flags(order_res)
        if not order_res.ok or not isinstance(order_res.data, dict):
            return AgentResult(
                agent_name=self.name,
                intent="request_refund",
                ok=False,
                reply=order_res.summary,
                tool_results=[order_res],
                guardrail_flags=flags,
            )

        order = order_res.data
        status = order["status"]
        existing_refunds = order.get("refunds") or []

        if status == "cancelled":
            reply = f"Order {order_number} is cancelled, so a new refund request is not needed."
        elif status == "refunded":
            reply = f"Order {order_number} has already been refunded."
        elif existing_refunds:
            latest = existing_refunds[0]
            reply = (
                f"Order {order_number} (${order['total_amount']}, {order['status_label']}) "
                f"already has refund request {latest['request_number']} ({latest['status_label']})."
            )
        else:
            reply = (
                f"Order {order_number} (${order['total_amount']}, {order['status_label']}) "
                f"can submit a refund request up to ${order['total_amount']}."
            )

        return AgentResult(
            agent_name=self.name,
            intent="request_refund",
            ok=True,
            reply=reply,
            focused_order_number=order_number,
            tool_results=[order_res],
            guardrail_flags=flags,
        )

    def _handle_refund_request_proposal(
        self,
        text: str,
        ctx: AgentContext,
        params: dict[str, Any],
    ) -> AgentResult:
        order_match = _ORDER_CODE_RE.search(text.upper())
        order_number = (
            str(params.get("order_number") or "").strip().upper()
            or (order_match.group(0) if order_match else "")
            or (ctx.focused_order_number or "").upper()
        )
        if not order_number:
            return AgentResult(
                agent_name=self.name,
                intent="request_refund",
                ok=False,
                reply="Please specify which order number (e.g. ORD-XXXX) you'd like to request a refund for.",
            )

        order_res = self.call_tool("get_order_details", {"order_number": order_number}, ctx)
        flags = _collect_flags(order_res)
        if not order_res.ok or not isinstance(order_res.data, dict):
            return AgentResult(
                agent_name=self.name,
                intent="request_refund",
                ok=False,
                reply=order_res.summary,
                tool_results=[order_res],
                guardrail_flags=flags,
            )

        order = order_res.data
        total_amount = Decimal(str(order["total_amount"]))

        if order["status"] == "cancelled":
            return AgentResult(
                agent_name=self.name,
                intent="request_refund",
                ok=False,
                reply=f"Order {order_number} is cancelled and cannot have a refund request submitted.",
                focused_order_number=order_number,
                tool_results=[order_res],
                guardrail_flags=flags,
            )
        if order["status"] == "refunded":
            return AgentResult(
                agent_name=self.name,
                intent="request_refund",
                ok=False,
                reply=f"Order {order_number} has already been refunded.",
                focused_order_number=order_number,
                tool_results=[order_res],
                guardrail_flags=flags,
            )

        raw_param_amount = params.get("refund_amount")
        if raw_param_amount is not None and str(raw_param_amount).strip() != "":
            try:
                requested_amount = Decimal(str(raw_param_amount).strip())
            except InvalidOperation:
                return AgentResult(
                    agent_name=self.name,
                    intent="request_refund",
                    ok=False,
                    reply="Please provide a valid numeric refund amount.",
                    focused_order_number=order_number,
                    tool_results=[order_res],
                    guardrail_flags=flags,
                )
        elif _is_negative_amount_mention(text):
            return AgentResult(
                agent_name=self.name,
                intent="request_refund",
                ok=False,
                reply=f"Refund amount must be greater than $0 and cannot exceed ${total_amount}.",
                focused_order_number=order_number,
                tool_results=[order_res],
                guardrail_flags=flags,
            )
        else:
            parsed = _extract_amount(text, order_number)
            requested_amount = parsed if parsed is not None else total_amount

        if requested_amount <= Decimal("0") or requested_amount > total_amount:
            return AgentResult(
                agent_name=self.name,
                intent="request_refund",
                ok=False,
                reply=f"Refund amount must be greater than $0 and cannot exceed ${total_amount}.",
                focused_order_number=order_number,
                tool_results=[order_res],
                guardrail_flags=flags,
            )

        reason = _detect_reason(text.lower(), params.get("reason"))
        reason_label = _REASON_LABELS[reason]
        amount_str = f"{requested_amount:.2f}"
        details = str(params.get("details") or text).strip()[:500]

        confirmation = PendingConfirmation(
            action_id=f"act-{uuid.uuid4().hex[:10]}",
            tool_name="create_refund_request",
            args={
                "order_number": order_number,
                "reason": reason,
                "refund_amount": amount_str,
                "details": details,
            },
            title=f"Submit refund for {order_number}?",
            description=(
                f"Create a refund request for ${amount_str} on {order['product_name']} "
                f"(reason: {reason_label}). Please confirm to submit."
            ),
            confirm_label="Submit Refund Request",
            cancel_label="Cancel",
            tone="warning",
        )
        return AgentResult(
            agent_name=self.name,
            intent="request_refund",
            ok=True,
            reply=(
                f"Order {order_number} is verified (${total_amount}). "
                f"Please confirm submitting a ${amount_str} refund request ({reason_label})."
            ),
            confirmation_required=confirmation,
            focused_order_number=order_number,
            tool_results=[order_res],
            guardrail_flags=flags,
        )
