import json
import re
from decimal import Decimal, InvalidOperation

from django.contrib import messages
from django.core.exceptions import ValidationError
from django.db.models import Count, Q, Sum
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_POST

from .models import Order, Product, RefundRequest

ORDER_STEPS = [
    (Order.Status.PENDING, "Pending"),
    (Order.Status.CONFIRMED, "Confirmed"),
    (Order.Status.SHIPPED, "Shipped"),
    (Order.Status.DELIVERED, "Delivered"),
    (Order.Status.REFUNDED, "Refunded"),
]

REFUND_STEPS = [
    (RefundRequest.Status.PENDING, "Pending"),
    (RefundRequest.Status.UNDER_REVIEW, "Under review"),
    (RefundRequest.Status.APPROVED, "Approved"),
    (RefundRequest.Status.PROCESSED, "Processed"),
]


def _build_steps(steps_def, current_status, terminal_override=None):
    statuses = [s for s, _ in steps_def]
    if terminal_override and current_status == terminal_override:
        return [
            {"key": key, "label": label, "state": "done" if idx == 0 else "inactive"}
            for idx, (key, label) in enumerate(steps_def)
        ]
    try:
        current_idx = statuses.index(current_status)
    except ValueError:
        current_idx = 0
    result = []
    for idx, (key, label) in enumerate(steps_def):
        if idx < current_idx:
            state = "done"
        elif idx == current_idx:
            state = "current"
        else:
            state = "upcoming"
        result.append({"key": key, "label": label, "state": state})
    return result


def dashboard(request):
    query = request.GET.get("q", "").strip()
    products_qs = Product.objects.all()
    orders_qs = Order.objects.select_related("product")
    refunds_qs = RefundRequest.objects.select_related("order", "order__product")

    search_results = None
    if query:
        search_results = {
            "products": products_qs.filter(
                Q(name__icontains=query) | Q(sku__icontains=query) | Q(description__icontains=query)
            )[:5],
            "orders": orders_qs.filter(
                Q(order_number__icontains=query)
                | Q(customer_name__icontains=query)
                | Q(customer_email__icontains=query)
                | Q(product__name__icontains=query)
            )[:5],
            "refunds": refunds_qs.filter(
                Q(request_number__icontains=query)
                | Q(order__order_number__icontains=query)
                | Q(order__customer_email__icontains=query)
                | Q(details__icontains=query)
            )[:5],
        }

    total_stock = products_qs.aggregate(total=Sum("stock_quantity"))["total"] or 0
    open_refunds = refunds_qs.filter(
        status__in=[RefundRequest.Status.PENDING, RefundRequest.Status.UNDER_REVIEW]
    )

    context = {
        "nav_active": "overview",
        "query": query,
        "search_results": search_results,
        "product_count": products_qs.count(),
        "total_stock": total_stock,
        "order_count": orders_qs.count(),
        "open_refund_count": open_refunds.count(),
        "total_refund_count": refunds_qs.count(),
        "recent_orders": orders_qs[:6],
        "open_refunds": refunds_qs[:5],
        "products": products_qs,
        "all_orders": orders_qs,
    }
    return render(request, "orders/dashboard.html", context)


def order_list(request):
    query = request.GET.get("q", "").strip()
    status_filter = request.GET.get("status", "").strip()

    orders_qs = Order.objects.select_related("product").annotate(
        refund_count=Count("refund_requests")
    )
    if query:
        orders_qs = orders_qs.filter(
            Q(order_number__icontains=query)
            | Q(customer_name__icontains=query)
            | Q(customer_email__icontains=query)
            | Q(product__name__icontains=query)
            | Q(product__sku__icontains=query)
        )
    if status_filter in dict(Order.Status.choices):
        orders_qs = orders_qs.filter(status=status_filter)

    status_counts = {
        row["status"]: row["count"]
        for row in Order.objects.values("status").annotate(count=Count("id"))
    }

    context = {
        "nav_active": "orders",
        "orders": orders_qs,
        "query": query,
        "status_filter": status_filter,
        "status_choices": Order.Status.choices,
        "status_counts": status_counts,
        "total_orders": Order.objects.count(),
        "products": Product.objects.all(),
    }
    return render(request, "orders/order_list.html", context)


def order_detail(request, order_number):
    order = get_object_or_404(
        Order.objects.select_related("product"),
        order_number=order_number,
    )
    refunds = list(order.refund_requests.all())
    steps = _build_steps(ORDER_STEPS, order.status, terminal_override=Order.Status.CANCELLED)

    activity = [
        {
            "tone": "neutral",
            "title": "Order created",
            "detail": f"{order.customer_name} ordered {order.quantity} × {order.product.name}",
            "time": order.created_at,
        },
        {
            "tone": (
                "success"
                if order.status == Order.Status.DELIVERED
                else "danger"
                if order.status == Order.Status.CANCELLED
                else "info"
            ),
            "title": f"Status: {order.get_status_display()}",
            "detail": f"Order total {order.total_amount}",
            "time": order.updated_at,
        },
    ]
    for r in refunds:
        activity.append(
            {
                "tone": (
                    "success"
                    if r.status in (RefundRequest.Status.APPROVED, RefundRequest.Status.PROCESSED)
                    else "danger"
                    if r.status == RefundRequest.Status.REJECTED
                    else "warning"
                ),
                "title": f"Refund {r.request_number} ({r.get_status_display()})",
                "detail": f"{r.get_reason_display()} · {r.refund_amount}",
                "time": r.created_at,
                "url": f"{reverse('orders:refund_inbox')}?ticket={r.request_number}",
            }
        )
    activity.sort(key=lambda item: item["time"], reverse=True)

    context = {
        "nav_active": "orders",
        "order": order,
        "refunds": refunds,
        "steps": steps,
        "is_cancelled": order.status == Order.Status.CANCELLED,
        "activity": activity,
        "order_status_choices": Order.Status.choices,
        "refund_reason_choices": RefundRequest.Reason.choices,
    }
    return render(request, "orders/order_detail.html", context)


@require_POST
def order_create(request):
    product_id = request.POST.get("product")
    customer_name = request.POST.get("customer_name", "").strip()
    customer_email = request.POST.get("customer_email", "").strip()
    quantity_raw = request.POST.get("quantity", "1").strip()
    status = request.POST.get("status", Order.Status.PENDING).strip()

    try:
        product = Product.objects.get(pk=product_id)
        quantity = int(quantity_raw)
        if quantity <= 0:
            raise ValueError("Quantity must be greater than zero.")
        if not customer_name or not customer_email:
            raise ValueError("Customer name and email are required.")
        if status not in dict(Order.Status.choices):
            status = Order.Status.PENDING
        order = Order.objects.create(
            product=product,
            customer_name=customer_name,
            customer_email=customer_email,
            quantity=quantity,
            status=status,
        )
        messages.success(request, f"Created order {order.order_number}.")
        return redirect("orders:order_detail", order_number=order.order_number)
    except (Product.DoesNotExist, ValueError, ValidationError) as exc:
        messages.error(request, f"Could not create order: {exc}")
        return redirect(request.POST.get("next") or "orders:order_list")


@require_POST
def order_update_status(request, order_number):
    order = get_object_or_404(Order, order_number=order_number)
    new_status = request.POST.get("status", "").strip()
    if new_status in dict(Order.Status.choices):
        order.status = new_status
        order.save(update_fields=["status", "updated_at"])
        messages.success(request, f"Order {order.order_number} updated to {order.get_status_display()}.")
    else:
        messages.error(request, "Invalid order status.")
    return redirect("orders:order_detail", order_number=order.order_number)


def product_list(request):
    query = request.GET.get("q", "").strip()
    products_qs = Product.objects.annotate(order_count=Count("orders"))
    if query:
        products_qs = products_qs.filter(
            Q(name__icontains=query) | Q(sku__icontains=query) | Q(description__icontains=query)
        )

    agg = Product.objects.aggregate(total_units=Sum("stock_quantity"))
    low_stock_count = Product.objects.filter(stock_quantity__lte=15).count()

    context = {
        "nav_active": "products",
        "products": products_qs,
        "query": query,
        "product_count": Product.objects.count(),
        "total_units": agg["total_units"] or 0,
        "low_stock_count": low_stock_count,
    }
    return render(request, "orders/product_list.html", context)


@require_POST
def product_create(request):
    name = request.POST.get("name", "").strip()
    sku = request.POST.get("sku", "").strip().upper()
    description = request.POST.get("description", "").strip()
    price_raw = request.POST.get("price", "").strip()
    stock_raw = request.POST.get("stock_quantity", "0").strip()

    try:
        if not name or not sku:
            raise ValueError("Name and SKU are required.")
        price = Decimal(price_raw)
        stock_quantity = int(stock_raw)
        if price < 0 or stock_quantity < 0:
            raise ValueError("Price and stock cannot be negative.")
        product = Product(
            name=name,
            sku=sku,
            description=description,
            price=price,
            stock_quantity=stock_quantity,
        )
        product.full_clean()
        product.save()
        messages.success(request, f"Added product {product.name} ({product.sku}).")
    except (InvalidOperation, ValueError, ValidationError) as exc:
        messages.error(request, f"Could not add product: {exc}")
    return redirect(request.POST.get("next") or "orders:product_list")


def refund_inbox(request):
    query = request.GET.get("q", "").strip()
    status_filter = request.GET.get("status", "").strip()
    ticket_param = request.GET.get("ticket", "").strip()

    refunds_qs = RefundRequest.objects.select_related("order", "order__product")
    if query:
        refunds_qs = refunds_qs.filter(
            Q(request_number__icontains=query)
            | Q(order__order_number__icontains=query)
            | Q(order__customer_name__icontains=query)
            | Q(order__customer_email__icontains=query)
            | Q(details__icontains=query)
        )
    if status_filter in dict(RefundRequest.Status.choices):
        refunds_qs = refunds_qs.filter(status=status_filter)

    tickets = list(refunds_qs)
    active_ticket = None
    if ticket_param:
        active_ticket = next((t for t in tickets if t.request_number == ticket_param), None)
    if active_ticket is None and tickets:
        active_ticket = tickets[0]

    steps = []
    if active_ticket:
        steps = _build_steps(
            REFUND_STEPS,
            active_ticket.status,
            terminal_override=RefundRequest.Status.REJECTED,
        )

    status_counts = {
        row["status"]: row["count"]
        for row in RefundRequest.objects.values("status").annotate(count=Count("id"))
    }

    context = {
        "nav_active": "refunds",
        "tickets": tickets,
        "active_ticket": active_ticket,
        "steps": steps,
        "is_rejected": bool(active_ticket and active_ticket.status == RefundRequest.Status.REJECTED),
        "query": query,
        "status_filter": status_filter,
        "status_choices": RefundRequest.Status.choices,
        "reason_choices": RefundRequest.Reason.choices,
        "status_counts": status_counts,
        "total_refunds": RefundRequest.objects.count(),
        "orders": Order.objects.select_related("product").all(),
    }
    return render(request, "orders/refund_inbox.html", context)


@require_POST
def refund_create(request):
    order_id = request.POST.get("order")
    reason = request.POST.get("reason", RefundRequest.Reason.OTHER).strip()
    details = request.POST.get("details", "").strip()
    amount_raw = request.POST.get("refund_amount", "").strip()

    try:
        order = Order.objects.get(pk=order_id)
        refund_amount = Decimal(amount_raw) if amount_raw else order.total_amount
        refund = RefundRequest(
            order=order,
            reason=reason,
            details=details,
            refund_amount=refund_amount,
        )
        refund.full_clean()
        refund.save()
        messages.success(request, f"Created refund request {refund.request_number}.")
        return redirect(f"{reverse('orders:refund_inbox')}?ticket={refund.request_number}")
    except (Order.DoesNotExist, InvalidOperation, ValidationError) as exc:
        messages.error(request, f"Could not create refund request: {exc}")
        return redirect(request.POST.get("next") or "orders:refund_inbox")


@require_POST
def refund_update(request, request_number):
    refund = get_object_or_404(RefundRequest.objects.select_related("order"), request_number=request_number)
    new_status = request.POST.get("status", "").strip()
    agent_notes = request.POST.get("agent_notes")

    updated = False
    if new_status and new_status in dict(RefundRequest.Status.choices):
        refund.status = new_status
        updated = True
    if agent_notes is not None:
        refund.agent_notes = agent_notes.strip()
        updated = True

    if updated:
        refund.save()
        if refund.status == RefundRequest.Status.PROCESSED:
            refund.order.status = Order.Status.REFUNDED
            refund.order.save(update_fields=["status", "updated_at"])
        messages.success(request, f"Updated {refund.request_number} ({refund.get_status_display()}).")
    return redirect(f"{reverse('orders:refund_inbox')}?ticket={refund.request_number}")


def search_api(request):
    query = request.GET.get("q", "").strip()
    if not query:
        return JsonResponse({"orders": [], "products": [], "refunds": []})

    orders = [
        {
            "title": o.order_number,
            "subtitle": f"{o.customer_name} · {o.product.name} · {o.get_status_display()}",
            "url": reverse("orders:order_detail", args=[o.order_number]),
            "meta": str(o.total_amount),
        }
        for o in Order.objects.select_related("product").filter(
            Q(order_number__icontains=query)
            | Q(customer_name__icontains=query)
            | Q(customer_email__icontains=query)
            | Q(product__name__icontains=query)
        )[:5]
    ]
    products = [
        {
            "title": p.name,
            "subtitle": f"SKU {p.sku} · {p.stock_quantity} in stock",
            "url": f"{reverse('orders:product_list')}?q={p.sku}",
            "meta": str(p.price),
        }
        for p in Product.objects.filter(Q(name__icontains=query) | Q(sku__icontains=query))[:5]
    ]
    refunds = [
        {
            "title": r.request_number,
            "subtitle": f"{r.order.order_number} · {r.get_reason_display()} · {r.get_status_display()}",
            "url": f"{reverse('orders:refund_inbox')}?ticket={r.request_number}",
            "meta": str(r.refund_amount),
        }
        for r in RefundRequest.objects.select_related("order").filter(
            Q(request_number__icontains=query)
            | Q(order__order_number__icontains=query)
            | Q(order__customer_email__icontains=query)
        )[:5]
    ]
    return JsonResponse({"orders": orders, "products": products, "refunds": refunds})


@require_POST
def chat_api(request):
    """Lightweight DB-backed lookup responder for the portal chat widget."""
    try:
        payload = json.loads(request.body.decode("utf-8"))
        text = str(payload.get("message", "")).strip()
    except (ValueError, UnicodeDecodeError):
        return JsonResponse({"reply": "Please enter a valid message.", "links": []}, status=400)

    if not text:
        return JsonResponse({"reply": "Ask me about an order ID, email, SKU, or refund request.", "links": []})

    lower = text.lower()
    links = []

    # Direct order number match
    order_match = re.search(r"\bORD-[A-Z0-9]+\b", text.upper())
    if order_match:
        code = order_match.group(0)
        order = Order.objects.select_related("product").filter(order_number=code).first()
        if order:
            r_count = order.refund_requests.count()
            reply = (
                f"{order.order_number} for {order.customer_name} ({order.customer_email}): "
                f"{order.quantity} × {order.product.name}, total {order.total_amount}. "
                f"Status: {order.get_status_display()} ({r_count} refund request(s))."
            )
            links.append({"label": f"Open {order.order_number}", "url": reverse("orders:order_detail", args=[order.order_number])})
            return JsonResponse({"reply": reply, "links": links})
        return JsonResponse({"reply": f"No order found matching {code}.", "links": []})

    # Direct refund number match
    ref_match = re.search(r"\bREF-[A-Z0-9]+\b", text.upper())
    if ref_match:
        code = ref_match.group(0)
        refund = RefundRequest.objects.select_related("order").filter(request_number=code).first()
        if refund:
            reply = (
                f"{refund.request_number} on {refund.order.order_number}: "
                f"{refund.get_reason_display()} — amount {refund.refund_amount}. "
                f"Status: {refund.get_status_display()}."
            )
            if refund.agent_notes:
                reply += f" Agent note: {refund.agent_notes}"
            links.append({"label": f"Open {refund.request_number}", "url": f"{reverse('orders:refund_inbox')}?ticket={refund.request_number}"})
            return JsonResponse({"reply": reply, "links": links})
        return JsonResponse({"reply": f"No refund request found matching {code}.", "links": []})

    # Email lookup
    email_match = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    if email_match:
        email = email_match.group(0)
        orders = list(Order.objects.select_related("product").filter(customer_email__iexact=email))
        if orders:
            lines = [f"{o.order_number} ({o.product.name}, {o.get_status_display()}, {o.total_amount})" for o in orders[:5]]
            links = [{"label": o.order_number, "url": reverse("orders:order_detail", args=[o.order_number])} for o in orders[:3]]
            return JsonResponse({"reply": f"Found {len(orders)} order(s) for {email}: " + "; ".join(lines) + ".", "links": links})
        return JsonResponse({"reply": f"No orders found for {email}.", "links": []})

    # Product / SKU / stock lookup
    for product in Product.objects.all():
        if product.sku.lower() in lower or product.name.lower() in lower:
            reply = f"{product.name} ({product.sku}) — price {product.price}, stock: {product.stock_quantity} units."
            links.append({"label": f"View {product.sku}", "url": f"{reverse('orders:product_list')}?q={product.sku}"})
            return JsonResponse({"reply": reply, "links": links})

    # Refund summary
    if "refund" in lower:
        pending = RefundRequest.objects.filter(status__in=[RefundRequest.Status.PENDING, RefundRequest.Status.UNDER_REVIEW]).count()
        total = RefundRequest.objects.count()
        links.append({"label": "Open Refund Inbox", "url": reverse("orders:refund_inbox")})
        return JsonResponse({"reply": f"There are {total} total refund request(s), with {pending} currently pending or under review.", "links": links})

    # Order / product summary
    if "order" in lower:
        total = Order.objects.count()
        links.append({"label": "Browse Orders", "url": reverse("orders:order_list")})
        return JsonResponse({"reply": f"There are {total} order(s) in PostgreSQL. Try asking for a specific ID like ORD-DEMO0001 or an email.", "links": links})

    if "stock" in lower or "product" in lower:
        total = Product.objects.count()
        units = Product.objects.aggregate(s=Sum("stock_quantity"))["s"] or 0
        links.append({"label": "Browse Products", "url": reverse("orders:product_list")})
        return JsonResponse({"reply": f"Catalog has {total} product(s) with {units} total units in stock. Mention a SKU like WH-100 for details.", "links": links})

    return JsonResponse({
        "reply": "Try asking for an order (e.g. ORD-DEMO0001), a customer email (alice@example.com), a refund ticket (REF-DEMO0001), or a SKU (WH-100).",
        "links": [],
    })
