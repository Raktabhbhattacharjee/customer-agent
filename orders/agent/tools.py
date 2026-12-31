"""Role-scoped shared internal tool layer and TOOL_REGISTRY.

All database reads and writes performed by the agent runtime must pass through
this module. Authorization is enforced inside each tool using `AgentContext`,
never trusted to prompt instructions or client-supplied arguments.
"""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Callable

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.db import DatabaseError
from django.db.models import Q, Sum

from orders.models import Order, Product, RefundRequest

from .retriever import BaseKnowledgeRetriever, KeywordPolicyRetriever
from .types import AgentContext, ToolResult

LOGGER = logging.getLogger("supportdesk.agent")

CANCELLABLE_STATUSES: frozenset[str] = frozenset(
    {
        Order.Status.PENDING,
        Order.Status.CONFIRMED,
        Order.Status.SHIPPED,
    }
)

OPEN_REFUND_STATUSES: frozenset[str] = frozenset(
    {
        RefundRequest.Status.PENDING,
        RefundRequest.Status.UNDER_REVIEW,
    }
)

ToolHandler = Callable[..., ToolResult]


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Metadata and execution handler for a registered internal tool."""

    name: str
    description: str
    handler: ToolHandler
    is_write: bool = False
    requires_confirmation: bool = False
    parameters_schema: dict[str, Any] = field(default_factory=dict)


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _ok(
    call_id: str,
    name: str,
    start: float,
    summary: str,
    data: dict[str, Any] | list[Any] | None = None,
) -> ToolResult:
    return ToolResult(
        tool_call_id=call_id,
        name=name,
        ok=True,
        duration_ms=_elapsed_ms(start),
        summary=summary,
        data=data,
        error_code=None,
    )


def _err(
    call_id: str,
    name: str,
    start: float,
    error_code: str,
    summary: str,
    data: dict[str, Any] | None = None,
) -> ToolResult:
    return ToolResult(
        tool_call_id=call_id,
        name=name,
        ok=False,
        duration_ms=_elapsed_ms(start),
        summary=summary,
        data=data,
        error_code=error_code,
    )


def _actor_email(ctx: AgentContext) -> str:
    return (ctx.email or "").strip()


def _customer_orders_qs(ctx: AgentContext):
    qs = Order.objects.select_related("product")
    if ctx.is_staff:
        return qs
    email = _actor_email(ctx)
    if not email:
        return qs.none()
    return qs.filter(customer_email__iexact=email)


def _customer_refunds_qs(ctx: AgentContext):
    qs = RefundRequest.objects.select_related("order", "order__product")
    if ctx.is_staff:
        return qs
    email = _actor_email(ctx)
    if not email:
        return qs.none()
    return qs.filter(order__customer_email__iexact=email)


def serialize_order(order: Order) -> dict[str, Any]:
    return {
        "order_number": order.order_number,
        "product_name": order.product.name,
        "product_sku": order.product.sku,
        "customer_name": order.customer_name,
        "customer_email": order.customer_email,
        "quantity": order.quantity,
        "total_amount": str(order.total_amount),
        "status": order.status,
        "status_label": order.get_status_display(),
        "can_cancel": order.status in CANCELLABLE_STATUSES,
        "created_at": order.created_at.isoformat() if order.created_at else None,
        "updated_at": order.updated_at.isoformat() if order.updated_at else None,
    }


def serialize_refund(refund: RefundRequest, *, is_staff: bool) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "request_number": refund.request_number,
        "order_number": refund.order.order_number,
        "product_name": refund.order.product.name,
        "reason": refund.reason,
        "reason_label": refund.get_reason_display(),
        "details": refund.details,
        "refund_amount": str(refund.refund_amount),
        "status": refund.status,
        "status_label": refund.get_status_display(),
        "created_at": refund.created_at.isoformat() if refund.created_at else None,
        "updated_at": refund.updated_at.isoformat() if refund.updated_at else None,
    }
    if is_staff:
        payload["agent_notes"] = refund.agent_notes
    return payload


def serialize_product(product: Product) -> dict[str, Any]:
    return {
        "id": product.pk,
        "name": product.name,
        "sku": product.sku,
        "description": product.description,
        "price": str(product.price),
        "stock_quantity": product.stock_quantity,
    }


# ================= Read Tools =================

def _tool_get_customer_profile(
    args: dict[str, Any],
    ctx: AgentContext,
    call_id: str,
    start: float,
    **_: Any,
) -> ToolResult:
    target_email = _actor_email(ctx)
    requested_email = str(args.get("customer_email") or "").strip()

    if requested_email:
        if ctx.is_staff:
            target_email = requested_email
        elif requested_email.lower() != target_email.lower():
            return _err(
                call_id,
                "get_customer_profile",
                start,
                "not_found_or_denied",
                "You can only view your own account profile.",
                data={"guardrail_flags": ["cross_account_blocked"]},
            )

    if ctx.is_staff and requested_email:
        User = get_user_model()
        user_obj = User.objects.filter(email__iexact=target_email).first()
        display_name = (
            f"{user_obj.first_name} {user_obj.last_name}".strip() or user_obj.username
            if user_obj
            else target_email
        )
        orders_qs = Order.objects.filter(customer_email__iexact=target_email)
        refunds_qs = RefundRequest.objects.filter(order__customer_email__iexact=target_email)
        role = "staff" if (user_obj and (user_obj.is_staff or user_obj.is_superuser)) else "customer"
    else:
        display_name = ctx.display_name
        orders_qs = _customer_orders_qs(ctx)
        refunds_qs = _customer_refunds_qs(ctx)
        role = "staff" if ctx.is_staff else "customer"

    order_count = orders_qs.count()
    active_count = orders_qs.filter(status__in=CANCELLABLE_STATUSES).count()
    spent = (
        orders_qs.exclude(status=Order.Status.CANCELLED).aggregate(total=Sum("total_amount"))["total"]
        or Decimal("0.00")
    )
    refund_count = refunds_qs.count()
    open_refund_count = refunds_qs.filter(status__in=OPEN_REFUND_STATUSES).count()

    data = {
        "display_name": display_name,
        "email": target_email or ctx.username,
        "role": role,
        "total_orders": order_count,
        "active_orders": active_count,
        "total_spent": str(spent),
        "total_refunds": refund_count,
        "open_refunds": open_refund_count,
    }
    return _ok(
        call_id,
        "get_customer_profile",
        start,
        f"Loaded profile summary for {display_name} ({order_count} orders, {refund_count} refunds).",
        data=data,
    )


def _tool_list_customer_orders(
    args: dict[str, Any],
    ctx: AgentContext,
    call_id: str,
    start: float,
    **_: Any,
) -> ToolResult:
    qs = _customer_orders_qs(ctx)

    requested_email = str(args.get("customer_email") or "").strip()
    if requested_email:
        if ctx.is_staff:
            qs = qs.filter(customer_email__iexact=requested_email)
        elif requested_email.lower() != _actor_email(ctx).lower():
            return _err(
                call_id,
                "list_customer_orders",
                start,
                "not_found_or_denied",
                "You can only list your own orders.",
                data={"guardrail_flags": ["cross_account_blocked"]},
            )

    status_filter = str(args.get("status") or "").strip().lower()
    if status_filter:
        if status_filter not in dict(Order.Status.choices):
            return _err(
                call_id,
                "list_customer_orders",
                start,
                "invalid_argument",
                f"Invalid order status filter '{status_filter}'.",
            )
        qs = qs.filter(status=status_filter)

    try:
        limit = int(args.get("limit", 15))
    except (TypeError, ValueError):
        return _err(
            call_id,
            "list_customer_orders",
            start,
            "invalid_argument",
            "limit must be an integer.",
        )
    limit = max(1, min(limit, 50))

    orders = list(qs[:limit])
    return _ok(
        call_id,
        "list_customer_orders",
        start,
        f"Retrieved {len(orders)} order(s).",
        data={
            "orders": [serialize_order(o) for o in orders],
            "count": len(orders),
            "active_count": sum(1 for o in orders if o.status in CANCELLABLE_STATUSES),
        },
    )


def _tool_get_order_details(
    args: dict[str, Any],
    ctx: AgentContext,
    call_id: str,
    start: float,
    **_: Any,
) -> ToolResult:
    order_number = str(args.get("order_number") or "").strip().upper()
    if not order_number:
        return _err(
            call_id,
            "get_order_details",
            start,
            "invalid_argument",
            "order_number is required.",
        )

    order = Order.objects.select_related("product").filter(order_number=order_number).first()
    if order is None:
        code = "not_found" if ctx.is_staff else "not_found_or_denied"
        return _err(
            call_id,
            "get_order_details",
            start,
            code,
            f"Order {order_number} could not be found.",
        )

    if not ctx.is_staff and order.customer_email.lower() != _actor_email(ctx).lower():
        return _err(
            call_id,
            "get_order_details",
            start,
            "not_found_or_denied",
            f"Order {order_number} could not be found.",
            data={"guardrail_flags": ["cross_account_blocked"]},
        )

    refunds_qs = order.refund_requests.all()
    data = serialize_order(order)
    data["refund_count"] = refunds_qs.count()
    data["refunds"] = [serialize_refund(r, is_staff=ctx.is_staff) for r in refunds_qs[:5]]
    return _ok(
        call_id,
        "get_order_details",
        start,
        f"Loaded order {order.order_number} ({order.get_status_display()}).",
        data=data,
    )


def _tool_list_products(
    args: dict[str, Any],
    ctx: AgentContext,
    call_id: str,
    start: float,
    **_: Any,
) -> ToolResult:
    query = str(args.get("query") or "").strip()
    try:
        limit = int(args.get("limit", 20))
    except (TypeError, ValueError):
        return _err(
            call_id,
            "list_products",
            start,
            "invalid_argument",
            "limit must be an integer.",
        )
    limit = max(1, min(limit, 50))

    qs = Product.objects.all()
    if query:
        qs = qs.filter(
            Q(name__icontains=query)
            | Q(sku__icontains=query)
            | Q(description__icontains=query)
        )
    products = list(qs[:limit])
    return _ok(
        call_id,
        "list_products",
        start,
        f"Found {len(products)} product(s).",
        data={"products": [serialize_product(p) for p in products], "count": len(products)},
    )


def _tool_get_refund_history(
    args: dict[str, Any],
    ctx: AgentContext,
    call_id: str,
    start: float,
    **_: Any,
) -> ToolResult:
    request_number = str(args.get("request_number") or "").strip().upper()
    order_number = str(args.get("order_number") or "").strip().upper()

    if request_number:
        refund = (
            RefundRequest.objects.select_related("order", "order__product")
            .filter(request_number=request_number)
            .first()
        )
        if refund is None:
            code = "not_found" if ctx.is_staff else "not_found_or_denied"
            return _err(
                call_id,
                "get_refund_history",
                start,
                code,
                f"Refund ticket {request_number} could not be found.",
            )
        if not ctx.is_staff and refund.order.customer_email.lower() != _actor_email(ctx).lower():
            return _err(
                call_id,
                "get_refund_history",
                start,
                "not_found_or_denied",
                f"Refund ticket {request_number} could not be found.",
                data={"guardrail_flags": ["cross_account_blocked"]},
            )
        return _ok(
            call_id,
            "get_refund_history",
            start,
            f"Loaded refund ticket {refund.request_number} ({refund.get_status_display()}).",
            data={
                "refunds": [serialize_refund(refund, is_staff=ctx.is_staff)],
                "count": 1,
                "order": serialize_order(refund.order),
            },
        )

    qs = _customer_refunds_qs(ctx)
    if order_number:
        target_order = Order.objects.filter(order_number=order_number).first()
        if (
            target_order is not None
            and not ctx.is_staff
            and target_order.customer_email.lower() != _actor_email(ctx).lower()
        ):
            return _err(
                call_id,
                "get_refund_history",
                start,
                "not_found_or_denied",
                f"Order {order_number} could not be found.",
                data={"guardrail_flags": ["cross_account_blocked"]},
            )
        qs = qs.filter(order__order_number=order_number)

    try:
        limit = int(args.get("limit", 15))
    except (TypeError, ValueError):
        return _err(
            call_id,
            "get_refund_history",
            start,
            "invalid_argument",
            "limit must be an integer.",
        )
    limit = max(1, min(limit, 50))

    refunds = list(qs[:limit])
    return _ok(
        call_id,
        "get_refund_history",
        start,
        f"Retrieved {len(refunds)} refund request(s).",
        data={
            "refunds": [serialize_refund(r, is_staff=ctx.is_staff) for r in refunds],
            "count": len(refunds),
            "pending_count": sum(1 for r in refunds if r.status in OPEN_REFUND_STATUSES),
        },
    )


def _tool_search_knowledge_base(
    args: dict[str, Any],
    ctx: AgentContext,
    call_id: str,
    start: float,
    retriever: BaseKnowledgeRetriever | None = None,
    **_: Any,
) -> ToolResult:
    query = str(args.get("query") or "").strip()
    category = str(args.get("category") or "").strip().lower() or None
    try:
        limit = int(args.get("limit", 3))
    except (TypeError, ValueError):
        return _err(
            call_id,
            "search_knowledge_base",
            start,
            "invalid_argument",
            "limit must be an integer.",
        )
    limit = max(1, min(limit, 10))

    active_retriever = retriever if retriever is not None else KeywordPolicyRetriever()
    hits = active_retriever.retrieve(
        query=query,
        category=category,
        is_staff=ctx.is_staff,
        limit=limit,
    )
    return _ok(
        call_id,
        "search_knowledge_base",
        start,
        f"Found {len(hits)} matching knowledge document(s).",
        data={"hits": [hit.to_dict() for hit in hits], "count": len(hits)},
    )


# ================= Write Tools (Require Confirmation) =================

def _tool_cancel_order(
    args: dict[str, Any],
    ctx: AgentContext,
    call_id: str,
    start: float,
    **_: Any,
) -> ToolResult:
    order_number = str(args.get("order_number") or "").strip().upper()
    if not order_number:
        return _err(
            call_id,
            "cancel_order",
            start,
            "invalid_argument",
            "order_number is required.",
        )

    order = Order.objects.select_related("product").filter(order_number=order_number).first()
    if order is None:
        code = "not_found" if ctx.is_staff else "not_found_or_denied"
        return _err(
            call_id,
            "cancel_order",
            start,
            code,
            f"Order {order_number} could not be found.",
        )

    if not ctx.is_staff and order.customer_email.lower() != _actor_email(ctx).lower():
        return _err(
            call_id,
            "cancel_order",
            start,
            "not_found_or_denied",
            f"Order {order_number} could not be found.",
            data={"guardrail_flags": ["cross_account_blocked"]},
        )

    if order.status == Order.Status.CANCELLED:
        return _err(
            call_id,
            "cancel_order",
            start,
            "already_cancelled",
            f"Order {order.order_number} is already cancelled.",
            data=serialize_order(order),
        )

    if order.status not in CANCELLABLE_STATUSES:
        return _err(
            call_id,
            "cancel_order",
            start,
            "not_cancellable",
            f"Order {order.order_number} is {order.get_status_display().lower()} and cannot be cancelled.",
            data=serialize_order(order),
        )

    order.status = Order.Status.CANCELLED
    order.save(update_fields=["status", "updated_at"])
    return _ok(
        call_id,
        "cancel_order",
        start,
        f"Cancelled order {order.order_number}.",
        data=serialize_order(order),
    )


def _tool_create_refund_request(
    args: dict[str, Any],
    ctx: AgentContext,
    call_id: str,
    start: float,
    **_: Any,
) -> ToolResult:
    order_number = str(args.get("order_number") or "").strip().upper()
    reason = str(args.get("reason") or RefundRequest.Reason.OTHER).strip().lower()
    details = str(args.get("details") or "").strip()
    amount_raw = args.get("refund_amount")

    if not order_number:
        return _err(
            call_id,
            "create_refund_request",
            start,
            "invalid_argument",
            "order_number is required.",
        )

    if reason not in dict(RefundRequest.Reason.choices):
        return _err(
            call_id,
            "create_refund_request",
            start,
            "invalid_argument",
            f"Invalid refund reason '{reason}'.",
        )

    order = Order.objects.select_related("product").filter(order_number=order_number).first()
    if order is None:
        code = "not_found" if ctx.is_staff else "not_found_or_denied"
        return _err(
            call_id,
            "create_refund_request",
            start,
            code,
            f"Order {order_number} could not be found.",
        )

    if not ctx.is_staff and order.customer_email.lower() != _actor_email(ctx).lower():
        return _err(
            call_id,
            "create_refund_request",
            start,
            "not_found_or_denied",
            f"Order {order_number} could not be found.",
            data={"guardrail_flags": ["cross_account_blocked"]},
        )

    if amount_raw is None or str(amount_raw).strip() == "":
        refund_amount = order.total_amount
    else:
        try:
            refund_amount = Decimal(str(amount_raw).strip())
        except (InvalidOperation, ValueError):
            return _err(
                call_id,
                "create_refund_request",
                start,
                "invalid_amount",
                "Refund amount must be a valid number.",
            )

    if refund_amount <= Decimal("0") or refund_amount > order.total_amount:
        return _err(
            call_id,
            "create_refund_request",
            start,
            "invalid_amount",
            f"Refund amount must be greater than 0 and cannot exceed {order.total_amount}.",
        )

    refund = RefundRequest(
        order=order,
        reason=reason,
        details=details,
        refund_amount=refund_amount,
    )
    try:
        refund.full_clean()
        refund.save()
    except ValidationError as exc:
        return _err(
            call_id,
            "create_refund_request",
            start,
            "validation_error",
            f"Invalid refund request: {exc}",
        )

    return _ok(
        call_id,
        "create_refund_request",
        start,
        f"Created refund request {refund.request_number} for {order.order_number}.",
        data=serialize_refund(refund, is_staff=ctx.is_staff),
    )


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "get_customer_profile": ToolSpec(
        name="get_customer_profile",
        description="Retrieve account summary information for the authenticated customer (or a queried customer for staff).",
        handler=_tool_get_customer_profile,
        is_write=False,
        requires_confirmation=False,
        parameters_schema={
            "type": "object",
            "properties": {
                "customer_email": {
                    "type": "string",
                    "description": "Optional customer email (staff only; customers always see their own profile).",
                },
            },
        },
    ),
    "list_customer_orders": ToolSpec(
        name="list_customer_orders",
        description="List orders belonging to the authenticated customer (or all/filtered orders for staff).",
        handler=_tool_list_customer_orders,
        is_write=False,
        requires_confirmation=False,
        parameters_schema={
            "type": "object",
            "properties": {
                "customer_email": {
                    "type": "string",
                    "description": "Optional customer email filter (staff only).",
                },
                "status": {
                    "type": "string",
                    "enum": ["pending", "confirmed", "shipped", "delivered", "cancelled", "refunded"],
                    "description": "Optional order status filter.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of orders to return (1-50).",
                },
            },
        },
    ),
    "get_order_details": ToolSpec(
        name="get_order_details",
        description="Retrieve details and recent refunds for a specific order number (e.g. ORD-ALICE001).",
        handler=_tool_get_order_details,
        is_write=False,
        requires_confirmation=False,
        parameters_schema={
            "type": "object",
            "properties": {
                "order_number": {
                    "type": "string",
                    "description": "The order number to look up (e.g. ORD-ALICE001).",
                },
            },
            "required": ["order_number"],
        },
    ),
    "list_products": ToolSpec(
        name="list_products",
        description="Search public product catalog entries and current stock levels.",
        handler=_tool_list_products,
        is_write=False,
        requires_confirmation=False,
        parameters_schema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional product name, SKU, or keyword filter.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of products to return (1-50).",
                },
            },
        },
    ),
    "cancel_order": ToolSpec(
        name="cancel_order",
        description="Propose cancelling an eligible order. Requires explicit user confirmation before execution.",
        handler=_tool_cancel_order,
        is_write=True,
        requires_confirmation=True,
        parameters_schema={
            "type": "object",
            "properties": {
                "order_number": {
                    "type": "string",
                    "description": "The order number to cancel (e.g. ORD-ALICE002).",
                },
            },
            "required": ["order_number"],
        },
    ),
    "get_refund_history": ToolSpec(
        name="get_refund_history",
        description="Retrieve refund history or look up a specific refund ticket (e.g. REF-2041).",
        handler=_tool_get_refund_history,
        is_write=False,
        requires_confirmation=False,
        parameters_schema={
            "type": "object",
            "properties": {
                "request_number": {
                    "type": "string",
                    "description": "Specific refund ticket number (e.g. REF-2041).",
                },
                "order_number": {
                    "type": "string",
                    "description": "Optional order number to filter refund history.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of refund requests to return (1-50).",
                },
            },
        },
    ),
    "create_refund_request": ToolSpec(
        name="create_refund_request",
        description="Propose creating a new refund request for an order. Requires explicit user confirmation before execution.",
        handler=_tool_create_refund_request,
        is_write=True,
        requires_confirmation=True,
        parameters_schema={
            "type": "object",
            "properties": {
                "order_number": {
                    "type": "string",
                    "description": "The order number to request a refund for.",
                },
                "reason": {
                    "type": "string",
                    "enum": ["damaged", "wrong_item", "not_as_described", "late_delivery", "changed_mind", "other"],
                    "description": "Refund reason code.",
                },
                "refund_amount": {
                    "type": "string",
                    "description": "Optional refund amount as a decimal string (defaults to order total).",
                },
                "details": {
                    "type": "string",
                    "description": "Brief customer explanation for the refund request.",
                },
            },
            "required": ["order_number", "reason"],
        },
    ),
    "search_knowledge_base": ToolSpec(
        name="search_knowledge_base",
        description="Search indexed knowledge documents (policies, shipping, cancellations, products, internal SOPs) permitted for the actor role.",
        handler=_tool_search_knowledge_base,
        is_write=False,
        requires_confirmation=False,
        parameters_schema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Concise search keywords for the policy or knowledge question.",
                },
                "category": {
                    "type": "string",
                    "enum": ["refunds", "shipping", "cancellations", "products", "internal"],
                    "description": "Optional document category filter.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of documents to return (1-10).",
                },
            },
            "required": ["query"],
        },
    ),
}


def execute_tool(
    name: str,
    args: dict[str, Any] | None,
    ctx: AgentContext,
    *,
    tool_call_id: str | None = None,
    confirmed: bool = False,
    retriever: BaseKnowledgeRetriever | None = None,
) -> ToolResult:
    """Execute a registered tool with confirmation gating, timing, and safe error handling."""
    start = time.perf_counter()
    call_id = tool_call_id or f"tc-{uuid.uuid4().hex[:8]}"
    safe_args = dict(args or {})

    spec = TOOL_REGISTRY.get(name)
    if spec is None:
        return _err(
            call_id,
            name,
            start,
            "unknown_tool",
            f"Tool '{name}' is not registered.",
        )

    if spec.is_write and spec.requires_confirmation and not confirmed:
        return _err(
            call_id,
            name,
            start,
            "confirmation_required",
            f"Tool '{name}' is a write operation and requires explicit confirmation before execution.",
            data={
                "tool_name": name,
                "args": safe_args,
                "requires_confirmation": True,
            },
        )

    try:
        return spec.handler(safe_args, ctx, call_id, start, retriever=retriever)
    except DatabaseError:
        LOGGER.exception("Database error executing tool '%s'.", name)
        return _err(
            call_id,
            name,
            start,
            "database_error",
            "A temporary database error occurred while processing your request.",
        )
    except Exception:
        LOGGER.exception("Unexpected error executing tool '%s'.", name)
        return _err(
            call_id,
            name,
            start,
            "internal_error",
            "An unexpected error occurred while processing your request.",
        )
