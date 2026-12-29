"""Order & Account specialized subagent."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timedelta
from typing import Any

from orders.agent.types import AgentContext, PendingConfirmation, ToolResult

from .base import AgentResult, BaseSubagent

_ORDER_CODE_RE = re.compile(r"\bORD-[A-Z0-9-]+\b")
_FOLLOWUP_TOKENS = ("it", "that", "this", "the order", "my order")
_PRODUCT_STOPWORDS = frozenset(
    {
        "about",
        "are",
        "available",
        "buy",
        "catalog",
        "check",
        "cost",
        "do",
        "does",
        "find",
        "for",
        "have",
        "how",
        "in",
        "is",
        "lookup",
        "me",
        "much",
        "price",
        "product",
        "products",
        "search",
        "show",
        "sku",
        "stock",
        "tell",
        "the",
        "what",
        "you",
    }
)

_ORDER_TIMELINE_STEPS = (
    ("pending", "Placed"),
    ("confirmed", "Confirmed"),
    ("shipped", "Shipped"),
    ("delivered", "Delivered"),
)

_STATUS_EXPLANATIONS = {
    "pending": "Your order has been placed and is waiting to be confirmed by our team.",
    "confirmed": "Your order is confirmed and being prepared for shipment.",
    "shipped": "Your order has shipped and is on the way to you.",
    "delivered": "Your order has been delivered.",
    "cancelled": "Your order was cancelled and will not be shipped.",
    "refunded": "Your order has been refunded.",
}


def _collect_flags(*results: ToolResult) -> list[str]:
    flags: list[str] = []
    for res in results:
        if isinstance(res.data, dict):
            for flag in res.data.get("guardrail_flags", ()):
                if flag not in flags:
                    flags.append(flag)
    return flags


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _estimate_arrival(order: dict[str, Any]) -> str:
    status = order.get("status", "")
    created = _parse_iso(order.get("created_at"))
    updated = _parse_iso(order.get("updated_at")) or created

    if status == "cancelled":
        return "Cancelled — no delivery scheduled"
    if status == "refunded":
        return "Order refunded"
    if status == "delivered":
        return f"Delivered ({updated.strftime('%b %d, %Y')})" if updated else "Delivered"
    if status == "shipped":
        return f"Arriving by {(updated + timedelta(days=2)).strftime('%b %d, %Y')}" if updated else "In transit"
    if status == "confirmed":
        return f"Est. arrival {(created + timedelta(days=4)).strftime('%b %d, %Y')}" if created else "Preparing for shipment"
    return f"Est. arrival {(created + timedelta(days=5)).strftime('%b %d, %Y')}" if created else "Awaiting confirmation"


def _status_explanation(order: dict[str, Any]) -> str:
    status = order.get("status", "")
    return _STATUS_EXPLANATIONS.get(status, f"Current status: {order.get('status_label', status)}.")


def _build_timeline_steps(current_status: str) -> list[dict[str, str]]:
    keys = [key for key, _ in _ORDER_TIMELINE_STEPS]
    if current_status == "cancelled":
        return [
            {"key": key, "label": label, "state": "done" if idx == 0 else "inactive"}
            for idx, (key, label) in enumerate(_ORDER_TIMELINE_STEPS)
        ]
    current_idx = keys.index(current_status) if current_status in keys else 0
    if current_status == "refunded":
        current_idx = len(keys) - 1
    steps: list[dict[str, str]] = []
    for idx, (key, label) in enumerate(_ORDER_TIMELINE_STEPS):
        if idx < current_idx:
            state = "done"
        elif idx == current_idx:
            state = "current"
        else:
            state = "upcoming"
        steps.append({"key": key, "label": label, "state": state})
    return steps


def _build_order_card(order: dict[str, Any]) -> dict[str, Any]:
    created = _parse_iso(order.get("created_at"))
    order_number = order["order_number"]
    return {
        "type": "order",
        "order_number": order_number,
        "status": order["status"],
        "status_label": order["status_label"],
        "product": order["product_name"],
        "sku": order["product_sku"],
        "quantity": order["quantity"],
        "total": order["total_amount"],
        "eta": _estimate_arrival(order),
        "placed": created.strftime("%b %d, %Y") if created else "",
        "steps": _build_timeline_steps(order["status"]),
        "url": f"/orders/{order_number}/",
        "can_cancel": bool(order.get("can_cancel")),
    }


def _build_account_card(profile: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "account",
        "name": profile["display_name"],
        "email": profile["email"],
        "stats": [
            {"label": "Orders", "value": str(profile["total_orders"])},
            {"label": "Active", "value": str(profile["active_orders"])},
            {"label": "Spent", "value": str(profile["total_spent"])},
            {"label": "Refunds", "value": str(profile["total_refunds"])},
        ],
    }


def _build_order_context(order: dict[str, Any]) -> dict[str, Any]:
    eta = _estimate_arrival(order)
    order_number = order["order_number"]
    return {
        "title": order.get("customer_name", ""),
        "subtitle": order.get("customer_email", ""),
        "order_number": order_number,
        "can_cancel": bool(order.get("can_cancel")),
        "cta_label": f"Open {order_number}",
        "cta_url": f"/orders/{order_number}/",
        "rows": [
            {
                "label": "Status",
                "value": order["status_label"],
                "tone": "rose" if order["status"] == "cancelled" else "mint",
            },
            {
                "label": "Arrival",
                "value": eta.replace("Est. arrival ", "").replace("Arriving by ", ""),
                "tone": "blue",
            },
            {
                "label": "Total",
                "value": f"{order['total_amount']} ({order['quantity']}×)",
                "tone": "amber",
            },
            {
                "label": "Refunds",
                "value": str(order.get("refund_count", 0)),
                "tone": "rose",
            },
        ],
    }


def _extract_product_query(message: str) -> str:
    sku_match = re.search(r"\bSKU-[A-Z0-9-]+\b", message.upper())
    if sku_match:
        return sku_match.group(0)
    words = [
        tok
        for tok in re.findall(r"[A-Za-z0-9-]+", message)
        if tok.lower() not in _PRODUCT_STOPWORDS and len(tok) > 1
    ]
    return " ".join(words).strip()


def _is_followup_reference(lower_msg: str) -> bool:
    return any(re.search(rf"\b{re.escape(tok)}\b", lower_msg) for tok in _FOLLOWUP_TOKENS)


class OrderAccountAgent(BaseSubagent):
    """Handles order tracking, account summaries, product lookups, and cancel proposals."""

    name = "order_agent"
    allowed_tools = frozenset(
        {
            "get_customer_profile",
            "list_customer_orders",
            "get_order_details",
            "list_products",
            "cancel_order",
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

        resolved_intent = intent or self._infer_intent(lower)

        if resolved_intent == "account_summary":
            return self._handle_account_summary(ctx, params)
        if resolved_intent == "product_lookup":
            return self._handle_product_lookup(text, ctx, params)
        if resolved_intent == "cancel_order":
            return self._handle_cancel_proposal(text, ctx, params)
        return self._handle_order_tracking(text, ctx, params)

    def _infer_intent(self, lower: str) -> str:
        if any(k in lower for k in ("cancel", "stop order", "abort")):
            return "cancel_order"
        if any(k in lower for k in ("my account", "my data", "my profile", "my info", "who am i")):
            return "account_summary"
        if any(k in lower for k in ("product", "stock", "price", "sku-")):
            return "product_lookup"
        return "track_order"

    def _handle_account_summary(
        self,
        ctx: AgentContext,
        params: dict[str, Any],
    ) -> AgentResult:
        args: dict[str, Any] = {}
        if params.get("customer_email"):
            args["customer_email"] = params["customer_email"]

        res = self.call_tool("get_customer_profile", args, ctx)
        flags = _collect_flags(res)
        if not res.ok or not isinstance(res.data, dict):
            return AgentResult(
                agent_name=self.name,
                intent="account_summary",
                ok=False,
                reply=res.summary,
                tool_results=[res],
                guardrail_flags=flags,
            )

        profile = res.data
        reply = f"Here's a summary of your account, {profile['display_name']}."
        context_data = {
            "title": profile["display_name"],
            "subtitle": profile["email"],
            "order_number": None,
            "can_cancel": False,
            "cta_label": "Open Account",
            "cta_url": "/account/",
            "rows": [
                {"label": "Orders", "value": str(profile["total_orders"]), "tone": "blue"},
                {"label": "Active", "value": str(profile["active_orders"]), "tone": "mint"},
                {"label": "Spent", "value": str(profile["total_spent"]), "tone": "amber"},
                {"label": "Refunds", "value": str(profile["total_refunds"]), "tone": "rose"},
            ],
        }
        return AgentResult(
            agent_name=self.name,
            intent="account_summary",
            ok=True,
            reply=reply,
            card=_build_account_card(profile),
            context_data=context_data,
            tool_results=[res],
            guardrail_flags=flags,
        )

    def _handle_product_lookup(
        self,
        text: str,
        ctx: AgentContext,
        params: dict[str, Any],
    ) -> AgentResult:
        query = str(params.get("query") or _extract_product_query(text)).strip()
        res = self.call_tool("list_products", {"query": query}, ctx)
        results = [res]

        if res.ok and isinstance(res.data, dict) and res.data["count"] == 0 and query:
            fallback_res = self.call_tool("list_products", {"query": ""}, ctx)
            results.append(fallback_res)
            if fallback_res.ok and isinstance(fallback_res.data, dict) and fallback_res.data["products"]:
                names = ", ".join(
                    f"{p['name']} ({p['sku']}, {p['stock_quantity']} in stock)"
                    for p in fallback_res.data["products"][:5]
                )
                return AgentResult(
                    agent_name=self.name,
                    intent="product_lookup",
                    ok=True,
                    reply=f"I couldn't find a product matching '{query}'. Available products include: {names}.",
                    tool_results=results,
                )

        if not res.ok or not isinstance(res.data, dict):
            return AgentResult(
                agent_name=self.name,
                intent="product_lookup",
                ok=False,
                reply=res.summary,
                tool_results=results,
            )

        products = res.data["products"]
        if not products:
            return AgentResult(
                agent_name=self.name,
                intent="product_lookup",
                ok=True,
                reply="No products are available in the catalog right now.",
                tool_results=results,
            )

        if len(products) == 1:
            p = products[0]
            reply = f"{p['name']} ({p['sku']}) — price ${p['price']}, stock: {p['stock_quantity']} units."
        else:
            listing = ", ".join(
                f"{p['name']} ({p['sku']}, ${p['price']}, {p['stock_quantity']} in stock)"
                for p in products[:5]
            )
            reply = f"Here are matching products: {listing}."

        return AgentResult(
            agent_name=self.name,
            intent="product_lookup",
            ok=True,
            reply=reply,
            tool_results=results,
        )

    def _handle_order_tracking(
        self,
        text: str,
        ctx: AgentContext,
        params: dict[str, Any],
    ) -> AgentResult:
        match = _ORDER_CODE_RE.search(text.upper())
        target_code = (
            str(params.get("order_number") or "").strip().upper()
            or (match.group(0) if match else "")
        )
        lower = text.lower()
        tool_results: list[ToolResult] = []

        if not target_code and ctx.focused_order_number and _is_followup_reference(lower):
            target_code = ctx.focused_order_number.upper()

        other_orders: list[dict[str, Any]] = []
        if not target_code:
            list_res = self.call_tool("list_customer_orders", {}, ctx)
            tool_results.append(list_res)
            if not list_res.ok or not isinstance(list_res.data, dict):
                return AgentResult(
                    agent_name=self.name,
                    intent="track_order",
                    ok=False,
                    reply=list_res.summary,
                    tool_results=tool_results,
                    guardrail_flags=_collect_flags(*tool_results),
                )
            orders = list_res.data["orders"]
            if not orders:
                return AgentResult(
                    agent_name=self.name,
                    intent="track_order",
                    ok=True,
                    reply="You haven't placed any orders yet.",
                    tool_results=tool_results,
                )
            active = [o for o in orders if o.get("can_cancel")]
            chosen = active[0] if active else orders[0]
            target_code = chosen["order_number"]
            other_orders = [o for o in orders if o["order_number"] != target_code][:2]

        detail_res = self.call_tool("get_order_details", {"order_number": target_code}, ctx)
        tool_results.append(detail_res)
        flags = _collect_flags(*tool_results)
        if not detail_res.ok or not isinstance(detail_res.data, dict):
            return AgentResult(
                agent_name=self.name,
                intent="track_order",
                ok=False,
                reply=detail_res.summary,
                tool_results=tool_results,
                guardrail_flags=flags,
            )

        order = detail_res.data
        eta = _estimate_arrival(order)
        reply = f"Here's the latest on {order['order_number']}: {_status_explanation(order)} {eta}."
        actions: list[dict[str, Any]] = []
        if order.get("can_cancel"):
            actions.append(
                {
                    "label": f"Cancel {order['order_number']}",
                    "prompt": f"cancel {order['order_number']}",
                }
            )
        for other in other_orders:
            actions.append(
                {
                    "label": f"Check {other['order_number']}",
                    "prompt": f"check {other['order_number']}",
                }
            )

        return AgentResult(
            agent_name=self.name,
            intent="track_order",
            ok=True,
            reply=reply,
            card=_build_order_card(order),
            actions=actions,
            context_data=_build_order_context(order),
            focused_order_number=order["order_number"],
            tool_results=tool_results,
            guardrail_flags=flags,
        )

    def _handle_cancel_proposal(
        self,
        text: str,
        ctx: AgentContext,
        params: dict[str, Any],
    ) -> AgentResult:
        match = _ORDER_CODE_RE.search(text.upper())
        target_code = (
            str(params.get("order_number") or "").strip().upper()
            or (match.group(0) if match else "")
        )
        lower = text.lower()
        tool_results: list[ToolResult] = []

        if not target_code and ctx.focused_order_number and _is_followup_reference(lower):
            target_code = ctx.focused_order_number.upper()

        if not target_code:
            list_res = self.call_tool("list_customer_orders", {}, ctx)
            tool_results.append(list_res)
            if not list_res.ok or not isinstance(list_res.data, dict):
                return AgentResult(
                    agent_name=self.name,
                    intent="cancel_order",
                    ok=False,
                    reply=list_res.summary,
                    tool_results=tool_results,
                    guardrail_flags=_collect_flags(*tool_results),
                )
            orders = list_res.data["orders"]
            cancellable = [o for o in orders if o.get("can_cancel")]
            if len(cancellable) > 1:
                actions = [
                    {
                        "label": f"Cancel {o['order_number']}",
                        "prompt": f"cancel {o['order_number']}",
                    }
                    for o in cancellable[:4]
                ]
                return AgentResult(
                    agent_name=self.name,
                    intent="cancel_order",
                    ok=True,
                    reply=(
                        f"You have {len(cancellable)} active orders that can be cancelled. "
                        "Which one would you like to cancel?"
                    ),
                    actions=actions,
                    tool_results=tool_results,
                )
            if len(cancellable) == 1:
                target_code = cancellable[0]["order_number"]
            else:
                if orders and orders[0]["status"] == "cancelled":
                    return AgentResult(
                        agent_name=self.name,
                        intent="cancel_order",
                        ok=True,
                        reply=f"Your order {orders[0]['order_number']} is already cancelled.",
                        focused_order_number=orders[0]["order_number"],
                        tool_results=tool_results,
                    )
                return AgentResult(
                    agent_name=self.name,
                    intent="cancel_order",
                    ok=True,
                    reply=(
                        "You don't have any active orders that can be cancelled right now. "
                        "Delivered orders can request a refund instead."
                    ),
                    tool_results=tool_results,
                )

        detail_res = self.call_tool("get_order_details", {"order_number": target_code}, ctx)
        tool_results.append(detail_res)
        flags = _collect_flags(*tool_results)
        if not detail_res.ok or not isinstance(detail_res.data, dict):
            return AgentResult(
                agent_name=self.name,
                intent="cancel_order",
                ok=False,
                reply=detail_res.summary,
                tool_results=tool_results,
                guardrail_flags=flags,
            )

        order = detail_res.data
        order_number = order["order_number"]

        if order["status"] == "cancelled":
            return AgentResult(
                agent_name=self.name,
                intent="cancel_order",
                ok=True,
                reply=f"Order {order_number} is already cancelled.",
                card=_build_order_card(order),
                context_data=_build_order_context(order),
                focused_order_number=order_number,
                tool_results=tool_results,
                guardrail_flags=flags,
            )

        if not order.get("can_cancel"):
            return AgentResult(
                agent_name=self.name,
                intent="cancel_order",
                ok=False,
                reply=(
                    f"Order {order_number} is already {order['status_label'].lower()} "
                    "and cannot be cancelled. You can submit a refund request instead."
                ),
                card=_build_order_card(order),
                context_data=_build_order_context(order),
                focused_order_number=order_number,
                tool_results=tool_results,
                guardrail_flags=flags,
            )

        confirmation = PendingConfirmation(
            action_id=f"act-{uuid.uuid4().hex[:10]}",
            tool_name="cancel_order",
            args={"order_number": order_number},
            title=f"Cancel {order_number}?",
            description=(
                f"This will cancel {order['quantity']} × {order['product_name']} "
                f"(${order['total_amount']}). Please confirm to proceed."
            ),
            confirm_label="Confirm Cancellation",
            cancel_label="Keep Order",
            tone="danger",
        )
        return AgentResult(
            agent_name=self.name,
            intent="cancel_order",
            ok=True,
            reply=(
                f"Order {order_number} ({order['product_name']}, ${order['total_amount']}) "
                "is eligible for cancellation. Please confirm below before I cancel it."
            ),
            card=_build_order_card(order),
            confirmation_required=confirmation,
            context_data=_build_order_context(order),
            focused_order_number=order_number,
            tool_results=tool_results,
            guardrail_flags=flags,
        )
