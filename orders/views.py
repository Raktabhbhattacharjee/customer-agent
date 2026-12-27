import json
import re
from datetime import timedelta
from decimal import Decimal, InvalidOperation

from django.contrib import messages
from django.contrib.auth import authenticate, get_user_model, login, logout
from django.contrib.auth.decorators import login_required
from django.core.exceptions import ValidationError
from django.db.models import Count, Q, Sum
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.http import require_POST

from .models import KnowledgeDocument, Order, Product, RefundRequest

User = get_user_model()

ORDER_STEPS = [
    (Order.Status.PENDING, "Placed"),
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

CANCELLABLE_STATUSES = {
    Order.Status.PENDING,
    Order.Status.CONFIRMED,
    Order.Status.SHIPPED,
}


def _initials(name: str) -> str:
    parts = [p for p in (name or "").strip().split() if p]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def _avatar_tone(seed: str) -> str:
    tones = ("mint", "blue", "amber", "rose", "slate")
    if not seed:
        return "slate"
    return tones[sum(ord(ch) for ch in seed) % len(tones)]


def _display_name(user) -> str:
    full = f"{user.first_name} {user.last_name}".strip()
    return full or user.username


def _user_orders_qs(user):
    qs = Order.objects.select_related("product").annotate(refund_count=Count("refund_requests"))
    if user.is_staff or user.is_superuser:
        return qs
    if not user.email:
        return qs.none()
    return qs.filter(customer_email__iexact=user.email)


def _user_refunds_qs(user):
    qs = RefundRequest.objects.select_related("order", "order__product").annotate(
        order_refund_total=Count("order__refund_requests")
    )
    if user.is_staff or user.is_superuser:
        return qs
    if not user.email:
        return qs.none()
    return qs.filter(order__customer_email__iexact=user.email)


def _estimated_arrival(order) -> str:
    """Derives a clean arrival status/date from order status and created_at."""
    if order.status == Order.Status.CANCELLED:
        return "Cancelled — no delivery scheduled"
    if order.status == Order.Status.REFUNDED:
        return "Order refunded"
    if order.status == Order.Status.DELIVERED:
        return f"Delivered ({order.updated_at.strftime('%b %d, %Y')})"
    if order.status == Order.Status.SHIPPED:
        eta = order.updated_at + timedelta(days=2)
        return f"Arriving by {eta.strftime('%b %d, %Y')}"
    if order.status == Order.Status.CONFIRMED:
        eta = order.created_at + timedelta(days=4)
        return f"Est. arrival {eta.strftime('%b %d, %Y')}"
    eta = order.created_at + timedelta(days=5)
    return f"Est. arrival {eta.strftime('%b %d, %Y')}"


def _status_explanation(order) -> str:
    explanations = {
        Order.Status.PENDING: "Your order has been placed and is waiting to be confirmed by our team.",
        Order.Status.CONFIRMED: "Your order is confirmed and being prepared for shipment.",
        Order.Status.SHIPPED: "Your order has shipped and is on the way to you.",
        Order.Status.DELIVERED: "Your order has been delivered.",
        Order.Status.CANCELLED: "Your order was cancelled and will not be shipped.",
        Order.Status.REFUNDED: "Your order has been refunded.",
    }
    return explanations.get(order.status, f"Current status: {order.get_status_display()}.")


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


def _decorate_order(order):
    order.customer_initials = _initials(order.customer_name)
    order.avatar_tone = _avatar_tone(order.customer_email)
    order.eta_label = _estimated_arrival(order)
    order.can_cancel = order.status in CANCELLABLE_STATUSES
    return order


def _decorate_refund(ticket):
    ticket.customer_initials = _initials(ticket.order.customer_name)
    ticket.avatar_tone = _avatar_tone(ticket.order.customer_email)
    return ticket


def _order_context_card(order):
    r_count = getattr(order, "refund_count", None)
    if r_count is None:
        r_count = order.refund_requests.count()
    can_cancel = order.status in CANCELLABLE_STATUSES
    timeline = [
        {"tone": "slate", "title": "Order placed", "sub": order.created_at.strftime("%b %d, %I:%M %p")},
        {
            "tone": (
                "mint" if order.status == Order.Status.DELIVERED
                else "rose" if order.status == Order.Status.CANCELLED
                else "blue"
            ),
            "title": f"Status: {order.get_status_display()}",
            "sub": _estimated_arrival(order),
        },
    ]
    if r_count:
        latest_ref = order.refund_requests.first()
        if latest_ref:
            timeline.append(
                {
                    "tone": "amber",
                    "title": f"{latest_ref.request_number} ({latest_ref.get_status_display()})",
                    "sub": f"{latest_ref.get_reason_display()} · {latest_ref.refund_amount}",
                }
            )
    return {
        "title": order.customer_name,
        "subtitle": order.customer_email,
        "initials": _initials(order.customer_name),
        "tone": _avatar_tone(order.customer_email),
        "order_number": order.order_number,
        "can_cancel": can_cancel,
        "cta_label": f"Open {order.order_number}",
        "cta_url": reverse("orders:order_detail", args=[order.order_number]),
        "rows": [
            {"label": "Status", "value": order.get_status_display(), "tone": "rose" if order.status == Order.Status.CANCELLED else "mint"},
            {"label": "Arrival", "value": _estimated_arrival(order).replace("Est. arrival ", "").replace("Arriving by ", ""), "tone": "blue"},
            {"label": "Total", "value": f"{order.total_amount} ({order.quantity}×)", "tone": "amber"},
            {"label": "Refunds", "value": str(r_count), "tone": "rose"},
        ],
        "timeline": timeline,
    }


def _chat_order_card(order):
    """Structured card payload rendered cleanly inside an agent chat bubble."""
    steps = _build_steps(ORDER_STEPS[:4], order.status, terminal_override=Order.Status.CANCELLED)
    return {
        "type": "order",
        "order_number": order.order_number,
        "status": order.status,
        "status_label": order.get_status_display(),
        "product": order.product.name,
        "sku": order.product.sku,
        "quantity": order.quantity,
        "total": str(order.total_amount),
        "eta": _estimated_arrival(order),
        "placed": order.created_at.strftime("%b %d, %Y"),
        "steps": steps,
        "url": reverse("orders:order_detail", args=[order.order_number]),
        "can_cancel": order.status in CANCELLABLE_STATUSES,
    }


def _chat_account_card(user, orders_list, refunds_count):
    total_spent = sum((o.total_amount for o in orders_list if o.status != Order.Status.CANCELLED), Decimal("0.00"))
    active_cnt = sum(1 for o in orders_list if o.status in CANCELLABLE_STATUSES)
    return {
        "type": "account",
        "name": _display_name(user),
        "email": user.email or user.username,
        "stats": [
            {"label": "Orders", "value": str(len(orders_list))},
            {"label": "Active", "value": str(active_cnt)},
            {"label": "Spent", "value": str(total_spent)},
            {"label": "Refunds", "value": str(refunds_count)},
        ],
    }


def _quick_prompts(user):
    orders = list(_user_orders_qs(user)[:4])
    active = next((o for o in orders if o.status in CANCELLABLE_STATUSES), None)
    prompts = [
        {"label": "Track my order", "prompt": "what happened to my order"},
        {"label": "Arrival ETA", "prompt": "when will my order arrive"},
        {"label": "My account", "prompt": "show my data"},
    ]
    if active:
        prompts.append({"label": f"Cancel {active.order_number}", "prompt": f"cancel {active.order_number}"})
    elif orders:
        prompts.append({"label": orders[0].order_number, "prompt": f"check {orders[0].order_number}"})
    return prompts[:4]


# ================= Authentication Views =================

def login_view(request):
    if request.user.is_authenticated:
        return redirect("orders:dashboard")

    error = None
    identifier_val = ""
    if request.method == "POST":
        identifier_val = request.POST.get("identifier", "").strip()
        password = request.POST.get("password", "")
        user = authenticate(request, username=identifier_val, password=password)
        if user is None and identifier_val:
            match = User.objects.filter(email__iexact=identifier_val).first()
            if match:
                user = authenticate(request, username=match.username, password=password)
        if user is not None:
            login(request, user)
            next_url = request.POST.get("next") or request.GET.get("next") or ""
            if next_url and next_url.startswith("/"):
                return redirect(next_url)
            return redirect("orders:dashboard")
        error = "Invalid username/email or password."

    return render(
        request,
        "orders/login.html",
        {
            "error": error,
            "identifier": identifier_val,
            "next": request.GET.get("next", ""),
            "signed_out": request.GET.get("signed_out") == "1",
        },
    )


def signup_view(request):
    if request.user.is_authenticated:
        return redirect("orders:dashboard")

    error = None
    full_name = ""
    email = ""
    if request.method == "POST":
        full_name = request.POST.get("full_name", "").strip()
        email = request.POST.get("email", "").strip().lower()
        password = request.POST.get("password", "")

        if not full_name or not email or not password:
            error = "Please fill in your name, email, and password."
        elif "@" not in email:
            error = "Please enter a valid email address (e.g. ram@gmail or you@example.com)."
        elif len(password) < 4:
            error = "Password must be at least 4 characters."
        elif User.objects.filter(Q(username__iexact=email) | Q(email__iexact=email)).exists():
            error = "An account with this email already exists. Try signing in instead."
        else:
            parts = full_name.split(None, 1)
            first_name = parts[0]
            last_name = parts[1] if len(parts) > 1 else ""
            user = User.objects.create_user(
                username=email,
                email=email,
                password=password,
                first_name=first_name,
                last_name=last_name,
            )
            login(request, user)
            messages.success(request, f"Welcome to SupportDesk, {first_name}!")
            return redirect("orders:dashboard")

    return render(
        request,
        "orders/signup.html",
        {"error": error, "full_name": full_name, "email": email},
    )


@require_POST
def logout_view(request):
    logout(request)
    return redirect(f"{reverse('orders:login')}?signed_out=1")


@login_required
def switch_workspace(request, mode):
    if mode == "staff" and (request.user.is_staff or request.user.is_superuser):
        request.session["workspace_mode"] = "staff"
        return redirect("orders:refund_inbox")
    request.session["workspace_mode"] = "customer"
    return redirect("orders:dashboard")


@login_required
def knowledge_base_dashboard(request):
    if not (request.user.is_staff or request.user.is_superuser):
        messages.error(request, "The Knowledge Base is restricted to support staff.")
        return redirect("orders:dashboard")

    request.session["workspace_mode"] = "staff"
    docs_qs = KnowledgeDocument.objects.select_related("uploaded_by").all()

    context = {
        "nav_active": "knowledge_base",
        "documents": docs_qs,
        "total_docs": docs_qs.count(),
        "indexed_count": docs_qs.filter(status=KnowledgeDocument.Status.INDEXED).count(),
        "processing_count": docs_qs.filter(status=KnowledgeDocument.Status.PROCESSING).count(),
        "failed_count": docs_qs.filter(status=KnowledgeDocument.Status.FAILED).count(),
        "category_choices": KnowledgeDocument.Category.choices,
        "visibility_choices": KnowledgeDocument.Visibility.choices,
        "status_choices": KnowledgeDocument.Status.choices,
        "user_display": _display_name(request.user),
    }
    return render(request, "orders/knowledge_base.html", context)


@login_required
@require_POST
def knowledge_doc_upload(request):
    if not (request.user.is_staff or request.user.is_superuser):
        messages.error(request, "Only staff can upload knowledge documents.")
        return redirect("orders:dashboard")

    title = request.POST.get("title", "").strip()
    category = request.POST.get("category", KnowledgeDocument.Category.REFUNDS).strip()
    visibility = request.POST.get("visibility", KnowledgeDocument.Visibility.CUSTOMER).strip()
    content_preview = request.POST.get("content_preview", "").strip()
    uploaded_file = request.FILES.get("file")

    if not title:
        messages.error(request, "Document title is required.")
        return redirect("orders:knowledge_base")

    if category not in dict(KnowledgeDocument.Category.choices):
        category = KnowledgeDocument.Category.REFUNDS
    if visibility not in dict(KnowledgeDocument.Visibility.choices):
        visibility = KnowledgeDocument.Visibility.CUSTOMER

    filename = uploaded_file.name if uploaded_file else re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") + ".pdf"
    if uploaded_file:
        kb = max(1, uploaded_file.size // 1024)
        ext = filename.rsplit(".", 1)[-1].upper() if "." in filename else "FILE"
        size_label = f"{kb / 1024:.1f} MB {ext}" if kb >= 1024 else f"{kb} KB {ext}"
    else:
        size_label = "Pending file"

    KnowledgeDocument.objects.create(
        title=title,
        filename=filename,
        category=category,
        visibility=visibility,
        status=KnowledgeDocument.Status.PROCESSING,
        uploaded_by=request.user,
        version="1.0",
        file_size_label=size_label,
        chunk_count=0,
        content_preview=content_preview or "Queued for extraction and RAG chunk indexing.",
    )
    messages.success(request, f"Uploaded '{title}' and queued it for indexing.")
    return redirect("orders:knowledge_base")


@login_required
@require_POST
def knowledge_doc_action(request, pk):
    if not (request.user.is_staff or request.user.is_superuser):
        messages.error(request, "Only staff can manage knowledge documents.")
        return redirect("orders:dashboard")

    doc = get_object_or_404(KnowledgeDocument, pk=pk)
    action = request.POST.get("action", "").strip()
    if action == "reprocess":
        doc.status = KnowledgeDocument.Status.PROCESSING
        doc.save(update_fields=["status", "updated_at"])
        messages.info(request, f"Marked '{doc.title}' as processing. RAG indexing pipeline is not connected yet.")
    elif action == "archive":
        doc.status = KnowledgeDocument.Status.ARCHIVED
        doc.save(update_fields=["status", "updated_at"])
        messages.info(request, f"Archived '{doc.title}'.")
    elif action == "delete":
        title = doc.title
        doc.delete()
        messages.success(request, f"Deleted '{title}' from the Knowledge Base.")
    return redirect("orders:knowledge_base")


# ================= Main App Views =================

@login_required
def dashboard(request):
    query = request.GET.get("q", "").strip()
    orders_qs = _user_orders_qs(request.user)
    refunds_qs = _user_refunds_qs(request.user)
    products_qs = Product.objects.all()

    search_results = None
    if query:
        search_results = {
            "orders": [
                _decorate_order(o)
                for o in orders_qs.filter(
                    Q(order_number__icontains=query)
                    | Q(customer_name__icontains=query)
                    | Q(customer_email__icontains=query)
                    | Q(product__name__icontains=query)
                )[:5]
            ],
            "refunds": [
                _decorate_refund(r)
                for r in refunds_qs.filter(
                    Q(request_number__icontains=query)
                    | Q(order__order_number__icontains=query)
                    | Q(details__icontains=query)
                )[:5]
            ],
            "products": products_qs.filter(
                Q(name__icontains=query) | Q(sku__icontains=query)
            )[:5],
        }

    recent_orders = [_decorate_order(o) for o in orders_qs[:5]]
    latest_order = recent_orders[0] if recent_orders else None
    latest_steps = (
        _build_steps(ORDER_STEPS, latest_order.status, terminal_override=Order.Status.CANCELLED)
        if latest_order
        else []
    )
    open_refund_count = refunds_qs.filter(
        status__in=[RefundRequest.Status.PENDING, RefundRequest.Status.UNDER_REVIEW]
    ).count()

    context = {
        "nav_active": "overview",
        "query": query,
        "search_results": search_results,
        "user_display": _display_name(request.user),
        "order_count": orders_qs.count(),
        "open_refund_count": open_refund_count,
        "total_refund_count": refunds_qs.count(),
        "product_count": products_qs.count(),
        "total_stock": products_qs.aggregate(total=Sum("stock_quantity"))["total"] or 0,
        "recent_orders": recent_orders,
        "latest_order": latest_order,
        "latest_steps": latest_steps,
        "recent_refunds": [_decorate_refund(r) for r in refunds_qs[:4]],
        "quick_prompts": _quick_prompts(request.user),
        "products": products_qs,
    }
    return render(request, "orders/dashboard.html", context)


@login_required
def agent_chat(request):
    """Rich Support Agent Chat scoped to the logged-in user (all records for staff)."""
    orders_list = [_decorate_order(o) for o in _user_orders_qs(request.user)[:15]]
    refunds_list = [_decorate_refund(r) for r in _user_refunds_qs(request.user)[:10]]
    products_list = list(Product.objects.all()[:8])

    focus_param = request.GET.get("order", "").strip()
    focused_order = None
    if focus_param:
        found = _user_orders_qs(request.user).filter(order_number=focus_param).first()
        if found:
            focused_order = _decorate_order(found)
    if focused_order is None and orders_list:
        focused_order = orders_list[0]

    focused_ctx = _order_context_card(focused_order) if focused_order else None

    context = {
        "nav_active": "chat",
        "user_display": _display_name(request.user),
        "orders_list": orders_list,
        "refunds_list": refunds_list,
        "products_list": products_list,
        "focused_order": focused_order,
        "focused_ctx": focused_ctx,
        "quick_prompts": _quick_prompts(request.user),
    }
    return render(request, "orders/agent_chat.html", context)


@login_required
def account_view(request):
    orders_qs = _user_orders_qs(request.user)
    refunds_qs = _user_refunds_qs(request.user)
    orders_list = [_decorate_order(o) for o in orders_qs]
    total_spent = sum((o.total_amount for o in orders_list if o.status != Order.Status.CANCELLED), Decimal("0.00"))
    active_count = sum(1 for o in orders_list if o.status in CANCELLABLE_STATUSES)

    context = {
        "nav_active": "account",
        "user_display": _display_name(request.user),
        "user_initials": _initials(_display_name(request.user)),
        "user_tone": _avatar_tone(request.user.email or request.user.username),
        "orders": orders_list[:10],
        "order_count": len(orders_list),
        "active_count": active_count,
        "refund_count": refunds_qs.count(),
        "total_spent": total_spent,
    }
    return render(request, "orders/account.html", context)


@login_required
def order_list(request):
    query = request.GET.get("q", "").strip()
    status_filter = request.GET.get("status", "").strip()

    base_qs = _user_orders_qs(request.user)
    orders_qs = base_qs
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

    pending_fulfillment_count = base_qs.filter(
        status__in=[Order.Status.PENDING, Order.Status.CONFIRMED]
    ).count()

    context = {
        "nav_active": "orders",
        "orders": [_decorate_order(o) for o in orders_qs],
        "query": query,
        "status_filter": status_filter,
        "status_choices": Order.Status.choices,
        "total_orders": base_qs.count(),
        "pending_fulfillment_count": pending_fulfillment_count,
        "products": Product.objects.all(),
        "prefill_name": _display_name(request.user),
        "prefill_email": request.user.email,
    }
    return render(request, "orders/order_list.html", context)


@login_required
def order_detail(request, order_number):
    order = get_object_or_404(_user_orders_qs(request.user), order_number=order_number)
    _decorate_order(order)
    refunds = [_decorate_refund(r) for r in order.refund_requests.all()]
    steps = _build_steps(ORDER_STEPS, order.status, terminal_override=Order.Status.CANCELLED)

    activity = [
        {
            "tone": "neutral",
            "title": "Order placed",
            "detail": f"{order.quantity} × {order.product.name} ({order.total_amount})",
            "time": order.created_at,
        },
        {
            "tone": (
                "success" if order.status == Order.Status.DELIVERED
                else "danger" if order.status == Order.Status.CANCELLED
                else "info"
            ),
            "title": f"Status: {order.get_status_display()}",
            "detail": _estimated_arrival(order),
            "time": order.updated_at,
        },
    ]
    for r in refunds:
        activity.append(
            {
                "tone": (
                    "success" if r.status in (RefundRequest.Status.APPROVED, RefundRequest.Status.PROCESSED)
                    else "danger" if r.status == RefundRequest.Status.REJECTED
                    else "warning"
                ),
                "title": f"Refund {r.request_number} ({r.get_status_display()})",
                "detail": f"{r.get_reason_display()} · {r.refund_amount}",
                "time": r.created_at,
                "url": f"{reverse('orders:refund_inbox')}?ticket={r.request_number}",
            }
        )
    activity.sort(key=lambda item: item["time"], reverse=True)

    timeline_stages = _build_steps(
        ORDER_STEPS[:4], order.status, terminal_override=Order.Status.CANCELLED
    )

    context = {
        "nav_active": "orders",
        "order": order,
        "refunds": refunds,
        "steps": steps,
        "timeline_stages": timeline_stages,
        "status_explanation": _status_explanation(order),
        "is_cancelled": order.status == Order.Status.CANCELLED,
        "activity": activity,
        "order_status_choices": Order.Status.choices,
        "refund_reason_choices": RefundRequest.Reason.choices,
    }
    return render(request, "orders/order_detail.html", context)


@login_required
@require_POST
def order_create(request):
    product_id = request.POST.get("product")
    is_staff = request.user.is_staff or request.user.is_superuser
    customer_name = request.POST.get("customer_name", "").strip() if is_staff else _display_name(request.user)
    customer_email = request.POST.get("customer_email", "").strip() if is_staff else (request.user.email or request.user.username)
    quantity_raw = request.POST.get("quantity", "1").strip()
    status = request.POST.get("status", Order.Status.CONFIRMED).strip() if is_staff else Order.Status.CONFIRMED

    try:
        product = Product.objects.get(pk=product_id)
        quantity = int(quantity_raw)
        if quantity <= 0:
            raise ValueError("Quantity must be greater than zero.")
        if not customer_name or not customer_email:
            raise ValueError("Customer name and email are required.")
        if status not in dict(Order.Status.choices):
            status = Order.Status.CONFIRMED
        order = Order.objects.create(
            product=product,
            customer_name=customer_name,
            customer_email=customer_email,
            quantity=quantity,
            status=status,
        )
        messages.success(request, f"Order {order.order_number} placed!")
        return redirect("orders:order_detail", order_number=order.order_number)
    except (Product.DoesNotExist, ValueError, ValidationError) as exc:
        messages.error(request, f"Could not create order: {exc}")
        return redirect(request.POST.get("next") or "orders:order_list")


@login_required
@require_POST
def order_cancel(request, order_number):
    order = get_object_or_404(_user_orders_qs(request.user), order_number=order_number)
    if order.status in CANCELLABLE_STATUSES:
        order.status = Order.Status.CANCELLED
        order.save(update_fields=["status", "updated_at"])
        messages.success(request, f"Order {order.order_number} has been cancelled.")
    elif order.status == Order.Status.CANCELLED:
        messages.info(request, f"Order {order.order_number} is already cancelled.")
    else:
        messages.error(request, f"Order {order.order_number} cannot be cancelled after it is {order.get_status_display().lower()}. Request a refund instead.")
    return redirect("orders:order_detail", order_number=order.order_number)


@login_required
@require_POST
def order_update_status(request, order_number):
    if not (request.user.is_staff or request.user.is_superuser):
        messages.error(request, "Only staff can manually change order status.")
        return redirect("orders:order_detail", order_number=order_number)
    order = get_object_or_404(Order, order_number=order_number)
    new_status = request.POST.get("status", "").strip()
    if new_status in dict(Order.Status.choices):
        order.status = new_status
        order.save(update_fields=["status", "updated_at"])
        messages.success(request, f"Order {order.order_number} updated to {order.get_status_display()}.")
    else:
        messages.error(request, "Invalid order status.")
    return redirect("orders:order_detail", order_number=order.order_number)


@login_required
def product_list(request):
    query = request.GET.get("q", "").strip()
    products_qs = Product.objects.annotate(order_count=Count("orders"))
    if query:
        products_qs = products_qs.filter(
            Q(name__icontains=query) | Q(sku__icontains=query) | Q(description__icontains=query)
        )

    products = []
    for p in products_qs:
        p.avatar_tone = _avatar_tone(p.sku)
        products.append(p)

    agg = Product.objects.aggregate(total_units=Sum("stock_quantity"))
    low_stock_count = Product.objects.filter(stock_quantity__lte=15).count()

    context = {
        "nav_active": "products",
        "products": products,
        "query": query,
        "product_count": Product.objects.count(),
        "total_units": agg["total_units"] or 0,
        "low_stock_count": low_stock_count,
    }
    return render(request, "orders/product_list.html", context)


@login_required
@require_POST
def product_create(request):
    if not (request.user.is_staff or request.user.is_superuser):
        messages.error(request, "Only staff can add products.")
        return redirect("orders:product_list")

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


@login_required
@require_POST
def product_update(request, pk):
    if not (request.user.is_staff or request.user.is_superuser):
        messages.error(request, "Only staff can edit products.")
        return redirect("orders:product_list")

    product = get_object_or_404(Product, pk=pk)
    name = request.POST.get("name", product.name).strip()
    price_raw = request.POST.get("price", str(product.price)).strip()
    stock_raw = request.POST.get("stock_quantity", str(product.stock_quantity)).strip()
    description = request.POST.get("description", product.description).strip()

    try:
        price = Decimal(price_raw)
        stock_quantity = int(stock_raw)
        if price < 0 or stock_quantity < 0:
            raise ValueError("Price and stock cannot be negative.")
        product.name = name or product.name
        product.price = price
        product.stock_quantity = stock_quantity
        product.description = description
        product.full_clean()
        product.save()
        messages.success(request, f"Updated {product.name} ({product.sku}).")
    except (InvalidOperation, ValueError, ValidationError) as exc:
        messages.error(request, f"Could not update product: {exc}")
    return redirect("orders:product_list")


@login_required
def refund_inbox(request):
    query = request.GET.get("q", "").strip()
    status_filter = request.GET.get("status", "").strip()
    ticket_param = request.GET.get("ticket", "").strip()

    base_qs = _user_refunds_qs(request.user)
    refunds_qs = base_qs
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

    tickets = [_decorate_refund(t) for t in refunds_qs]
    active_ticket = None
    if ticket_param:
        active_ticket = next((t for t in tickets if t.request_number == ticket_param), None)
    if active_ticket is None and tickets:
        active_ticket = tickets[0]

    steps = []
    notifications = []
    if active_ticket:
        steps = _build_steps(
            REFUND_STEPS,
            active_ticket.status,
            terminal_override=RefundRequest.Status.REJECTED,
        )
        notifications = [
            {
                "tone": "amber" if active_ticket.status in (RefundRequest.Status.PENDING, RefundRequest.Status.UNDER_REVIEW) else "mint",
                "title": f"{active_ticket.request_number} · {active_ticket.get_status_display()}",
                "sub": active_ticket.updated_at,
            },
            {
                "tone": "blue",
                "title": f"Order {active_ticket.order.order_number} ({active_ticket.order.get_status_display()})",
                "sub": active_ticket.order.updated_at,
            },
            {
                "tone": "slate",
                "title": f"{active_ticket.order.product.sku} · {active_ticket.order.product.stock_quantity} left",
                "sub": active_ticket.order.product.updated_at,
            },
        ]

    status_counts = {
        row["status"]: row["count"]
        for row in base_qs.values("status").annotate(count=Count("id"))
    }
    status_items = [
        {"key": key, "label": label, "count": status_counts.get(key, 0)}
        for key, label in RefundRequest.Status.choices
    ]

    awaiting_review_count = base_qs.filter(
        status__in=[RefundRequest.Status.PENDING, RefundRequest.Status.UNDER_REVIEW]
    ).count()
    processed_qs = base_qs.filter(
        status__in=[RefundRequest.Status.APPROVED, RefundRequest.Status.PROCESSED]
    )
    refunded_to_date = processed_qs.aggregate(total=Sum("refund_amount"))["total"] or Decimal("0.00")

    context = {
        "nav_active": "refunds",
        "tickets": tickets,
        "active_ticket": active_ticket,
        "steps": steps,
        "is_rejected": bool(active_ticket and active_ticket.status == RefundRequest.Status.REJECTED),
        "query": query,
        "status_filter": status_filter,
        "status_choices": RefundRequest.Status.choices,
        "status_items": status_items,
        "reason_choices": RefundRequest.Reason.choices,
        "total_refunds": base_qs.count(),
        "awaiting_review_count": awaiting_review_count,
        "completed_refund_count": processed_qs.count(),
        "refunded_to_date": refunded_to_date,
        "notifications": notifications,
        "orders": _user_orders_qs(request.user),
    }
    return render(request, "orders/refund_inbox.html", context)


@login_required
@require_POST
def refund_create(request):
    order_id = request.POST.get("order")
    reason = request.POST.get("reason", RefundRequest.Reason.OTHER).strip()
    details = request.POST.get("details", "").strip()
    amount_raw = request.POST.get("refund_amount", "").strip()

    try:
        order = _user_orders_qs(request.user).get(pk=order_id)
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


@login_required
@require_POST
def refund_update(request, request_number):
    if not (request.user.is_staff or request.user.is_superuser):
        messages.error(request, "Only support staff can update refund statuses.")
        return redirect(f"{reverse('orders:refund_inbox')}?ticket={request_number}")

    refund = get_object_or_404(RefundRequest.objects.select_related("order"), request_number=request_number)
    new_status = request.POST.get("status", "").strip()
    agent_notes = request.POST.get("agent_notes")

    updated = False
    if new_status and new_status in dict(RefundRequest.Status.choices):
        refund.status = new_status
        updated = True
    if agent_notes is not None and agent_notes.strip() != "":
        refund.agent_notes = agent_notes.strip()
        updated = True
    elif agent_notes is not None and not new_status:
        refund.agent_notes = agent_notes.strip()
        updated = True

    if updated:
        refund.save()
        if refund.status == RefundRequest.Status.PROCESSED:
            refund.order.status = Order.Status.REFUNDED
            refund.order.save(update_fields=["status", "updated_at"])
        messages.success(request, f"Updated {refund.request_number} ({refund.get_status_display()}).")
    return redirect(f"{reverse('orders:refund_inbox')}?ticket={refund.request_number}")


@login_required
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
        for o in _user_orders_qs(request.user).filter(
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
        for r in _user_refunds_qs(request.user).filter(
            Q(request_number__icontains=query)
            | Q(order__order_number__icontains=query)
            | Q(order__customer_email__icontains=query)
        )[:5]
    ]
    return JsonResponse({"orders": orders, "products": products, "refunds": refunds})


@login_required
@require_POST
def chat_api(request):
    """Actionable support agent API scoped to the logged-in user."""
    try:
        payload = json.loads(request.body.decode("utf-8"))
        text = str(payload.get("message", "")).strip()
    except (ValueError, UnicodeDecodeError):
        return JsonResponse({"reply": "Please enter a valid message.", "links": [], "actions": [], "context": None}, status=400)

    if not text:
        return JsonResponse({"reply": "How can I help with your order today?", "links": [], "actions": [], "context": None})

    user = request.user
    orders_qs = _user_orders_qs(user)
    refunds_qs = _user_refunds_qs(user)
    lower = text.lower()
    links = []
    actions = []

    order_match = re.search(r"\bORD-[A-Z0-9]+\b", text.upper())
    ref_match = re.search(r"\bREF-[A-Z0-9]+\b", text.upper())

    # 1. CANCEL ORDER INTENT (real DB update!)
    if any(word in lower for word in ("cancel", "stop order", "abort")):
        target = None
        if order_match:
            code = order_match.group(0)
            target = orders_qs.filter(order_number=code).first()
            if not target:
                return JsonResponse({
                    "reply": f"I couldn't find order {code} on your account ({user.email or user.username}).",
                    "links": [{"label": "View My Orders", "url": reverse("orders:order_list")}],
                    "actions": [],
                    "context": None,
                })
        else:
            cancellable = list(orders_qs.filter(status__in=CANCELLABLE_STATUSES))
            if len(cancellable) == 1:
                target = cancellable[0]
            elif len(cancellable) > 1:
                actions = [
                    {"label": f"Cancel {o.order_number}", "prompt": f"cancel {o.order_number}"}
                    for o in cancellable[:4]
                ]
                return JsonResponse({
                    "reply": f"You have {len(cancellable)} active orders that can be cancelled. Which one would you like me to cancel?",
                    "links": [],
                    "actions": actions,
                    "context": None,
                })
            else:
                latest = orders_qs.first()
                if latest and latest.status == Order.Status.CANCELLED:
                    return JsonResponse({
                        "reply": f"Your order {latest.order_number} is already cancelled.",
                        "links": [{"label": f"Open {latest.order_number}", "url": reverse("orders:order_detail", args=[latest.order_number])}],
                        "actions": [],
                        "context": _order_context_card(latest),
                    })
                return JsonResponse({
                    "reply": "You don't have any active orders that can be cancelled right now. Delivered orders can request a refund instead.",
                    "links": [{"label": "Refunds", "url": reverse("orders:refund_inbox")}],
                    "actions": [],
                    "context": None,
                })

        if target.status == Order.Status.CANCELLED:
            reply = f"Order {target.order_number} is already cancelled."
        elif target.status in CANCELLABLE_STATUSES:
            target.status = Order.Status.CANCELLED
            target.save(update_fields=["status", "updated_at"])
            target = orders_qs.get(pk=target.pk)
            reply = (
                f"Done — I have cancelled order {target.order_number} "
                f"({target.quantity} × {target.product.name}, {target.total_amount}). "
                f"Your order timeline has been updated."
            )
        else:
            reply = (
                f"Order {target.order_number} is already {target.get_status_display().lower()} "
                f"and can't be cancelled. You can submit a refund request instead."
            )
            links.append({"label": "Request Refund", "url": reverse("orders:refund_inbox")})

        links.append({"label": f"View {target.order_number}", "url": reverse("orders:order_detail", args=[target.order_number])})
        return JsonResponse({
            "reply": reply,
            "links": links,
            "actions": [],
            "context": _order_context_card(target),
        })

    # 2. DIRECT ORDER LOOKUP
    if order_match:
        code = order_match.group(0)
        order = orders_qs.filter(order_number=code).first()
        if order:
            reply = f"Here's the latest on {order.order_number}: {_status_explanation(order)}"
            links.append({"label": "Open full timeline", "url": reverse("orders:order_detail", args=[order.order_number])})
            if order.status in CANCELLABLE_STATUSES:
                actions.append({"label": f"Cancel {order.order_number}", "prompt": f"cancel {order.order_number}"})
            return JsonResponse({
                "reply": reply,
                "card": _chat_order_card(order),
                "links": links,
                "actions": actions,
                "context": _order_context_card(order),
            })
        return JsonResponse({
            "reply": f"I couldn't find order {code} on your account.",
            "links": [{"label": "View Orders", "url": reverse("orders:order_list")}],
            "actions": [],
            "context": None,
        })

    # 3. DIRECT REFUND LOOKUP
    if ref_match:
        code = ref_match.group(0)
        refund = refunds_qs.filter(request_number=code).first()
        if refund:
            reply = (
                f"{refund.request_number} on {refund.order.order_number}: "
                f"{refund.get_reason_display()} — amount {refund.refund_amount}. "
                f"Status: {refund.get_status_display()}."
            )
            if refund.agent_notes:
                reply += f" Note: {refund.agent_notes}"
            links.append({"label": f"Open {refund.request_number}", "url": f"{reverse('orders:refund_inbox')}?ticket={refund.request_number}"})
            return JsonResponse({
                "reply": reply,
                "links": links,
                "actions": [],
                "context": _order_context_card(refund.order),
            })
        return JsonResponse({"reply": f"No refund ticket {code} found on your account.", "links": [], "actions": [], "context": None})

    # 4. ACCOUNT / MY DATA
    if any(k in lower for k in ("my data", "my account", "my profile", "my info", "who am i", "my email")):
        all_orders = list(orders_qs)
        total_spent = sum((o.total_amount for o in all_orders if o.status != Order.Status.CANCELLED), Decimal("0.00"))
        active_cnt = sum(1 for o in all_orders if o.status in CANCELLABLE_STATUSES)
        name = _display_name(user)
        email = user.email or user.username
        ref_count = refunds_qs.count()
        reply = f"Here's a summary of your account, {name}."
        ctx = {
            "title": name,
            "subtitle": email,
            "initials": _initials(name),
            "tone": _avatar_tone(email),
            "order_number": None,
            "can_cancel": False,
            "cta_label": "Open Account",
            "cta_url": reverse("orders:account"),
            "rows": [
                {"label": "Orders", "value": str(len(all_orders)), "tone": "blue"},
                {"label": "Active", "value": str(active_cnt), "tone": "mint"},
                {"label": "Spent", "value": str(total_spent), "tone": "amber"},
                {"label": "Refunds", "value": str(ref_count), "tone": "rose"},
            ],
            "timeline": [],
        }
        return JsonResponse({
            "reply": reply,
            "card": _chat_account_card(user, all_orders, ref_count),
            "links": [{"label": "View Account", "url": reverse("orders:account")}, {"label": "My Orders", "url": reverse("orders:order_list")}],
            "actions": [],
            "context": ctx,
        })

    # 5. ARRIVAL / TIMELINE / WHAT HAPPENED / WHERE IS MY ORDER
    if any(k in lower for k in ("arrive", "arrival", "eta", "timeline", "track", "where", "happened", "status", "delivery")):
        all_orders = list(orders_qs)
        if not all_orders:
            return JsonResponse({
                "reply": "You haven't placed any orders yet. Place one from Orders and I can track it for you!",
                "links": [{"label": "Go to Orders", "url": reverse("orders:order_list")}],
                "actions": [],
                "context": None,
            })
        # Prefer the customer's active/in-progress order for arrival & status questions
        active_orders = [o for o in all_orders if o.status in CANCELLABLE_STATUSES]
        focus = active_orders[0] if active_orders else all_orders[0]
        if len(all_orders) > 1 and active_orders:
            reply = f"Your active order is {focus.order_number}. {_status_explanation(focus)}"
            other = [o for o in all_orders if o.pk != focus.pk][:2]
            for o in other:
                actions.append({"label": f"Check {o.order_number}", "prompt": f"check {o.order_number}"})
        else:
            reply = f"Here's the latest update on {focus.order_number}: {_status_explanation(focus)}"
        links.append({"label": "Open full timeline", "url": reverse("orders:order_detail", args=[focus.order_number])})
        if focus.status in CANCELLABLE_STATUSES:
            actions.insert(0, {"label": f"Cancel {focus.order_number}", "prompt": f"cancel {focus.order_number}"})
        return JsonResponse({
            "reply": reply,
            "card": _chat_order_card(focus),
            "links": links,
            "actions": actions,
            "context": _order_context_card(focus),
        })

    # 5b. POLICY / KNOWLEDGE BASE QUESTIONS (Customer Visible + Indexed docs only!)
    if any(k in lower for k in ("policy", "how long", "return", "shipping guideline", "cancellation")):
        if "cancel" in lower:
            cat = KnowledgeDocument.Category.CANCELLATIONS
        elif "ship" in lower or "deliver" in lower:
            cat = KnowledgeDocument.Category.SHIPPING
        else:
            cat = KnowledgeDocument.Category.REFUNDS
        doc = KnowledgeDocument.objects.filter(
            category=cat,
            visibility=KnowledgeDocument.Visibility.CUSTOMER,
            status=KnowledgeDocument.Status.INDEXED,
        ).first()
        if doc:
            return JsonResponse({
                "reply": doc.content_preview,
                "citation": f"{doc.title} · {doc.get_category_display()} · v{doc.version}",
                "links": [],
                "actions": [{"label": "Track my order", "prompt": "what happened to my order"}],
                "context": None,
            })

    # 6. REFUND SUMMARY
    if "refund" in lower:
        count = refunds_qs.count()
        pending = refunds_qs.filter(status__in=[RefundRequest.Status.PENDING, RefundRequest.Status.UNDER_REVIEW]).count()
        links.append({"label": "Open Refunds", "url": reverse("orders:refund_inbox")})
        return JsonResponse({
            "reply": f"You have {count} refund request(s) ({pending} pending or under review). You can create or track them in Refunds.",
            "links": links,
            "actions": [],
            "context": None,
        })

    # 7. ORDER LIST SUMMARY
    if "order" in lower:
        all_orders = list(orders_qs[:5])
        if not all_orders:
            return JsonResponse({
                "reply": "No orders found on your account yet.",
                "links": [{"label": "Place Order", "url": reverse("orders:order_list")}],
                "actions": [],
                "context": None,
            })
        summary = "; ".join(f"{o.order_number} ({o.product.name}, {o.get_status_display()})" for o in all_orders)
        actions = [{"label": f"Check {o.order_number}", "prompt": f"check {o.order_number}"} for o in all_orders[:2]]
        return JsonResponse({
            "reply": f"Found {orders_qs.count()} order(s): {summary}.",
            "links": [{"label": "View All Orders", "url": reverse("orders:order_list")}],
            "actions": actions,
            "context": _order_context_card(all_orders[0]),
        })

    # 8. PRODUCT / STOCK LOOKUP
    for product in Product.objects.all():
        if product.sku.lower() in lower or product.name.lower() in lower:
            return JsonResponse({
                "reply": f"{product.name} ({product.sku}) — price {product.price}, stock: {product.stock_quantity} units.",
                "links": [{"label": f"View {product.sku}", "url": f"{reverse('orders:product_list')}?q={product.sku}"}],
                "actions": [],
                "context": None,
            })

    if "stock" in lower or "product" in lower:
        prods = list(Product.objects.all()[:5])
        summary = ", ".join(f"{p.name} ({p.stock_quantity} left)" for p in prods) or "no products yet"
        return JsonResponse({
            "reply": f"Available products: {summary}.",
            "links": [{"label": "Browse Products", "url": reverse("orders:product_list")}],
            "actions": [],
            "context": None,
        })

    # 9. GREETING / DEFAULT HELP
    return JsonResponse({
        "reply": f"Hi {_display_name(user)}! I can check what happened to your order, show your arrival timeline, display your account data, or cancel an active order for you.",
        "links": [],
        "actions": [
            {"label": p["label"], "prompt": p["prompt"]}
            for p in _quick_prompts(user)
        ],
        "context": None,
    })
