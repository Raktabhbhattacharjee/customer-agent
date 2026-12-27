from .models import RefundRequest


def workspace_counts(request):
    """Provides sidebar badge counts and active workspace mode scoped to the signed-in user."""
    open_refunds_count = 0
    user = getattr(request, "user", None)
    is_staff = bool(user and user.is_authenticated and (user.is_staff or user.is_superuser))

    if user and user.is_authenticated:
        try:
            qs = RefundRequest.objects.filter(
                status__in=[RefundRequest.Status.PENDING, RefundRequest.Status.UNDER_REVIEW]
            )
            if not is_staff:
                if user.email:
                    qs = qs.filter(order__customer_email__iexact=user.email)
                else:
                    qs = qs.none()
            open_refunds_count = qs.count()
        except Exception:
            open_refunds_count = 0

    mode = "customer"
    if is_staff:
        mode = request.session.get("workspace_mode", "staff")

    return {
        "open_refunds_count": open_refunds_count,
        "workspace_mode": mode,
        "is_staff_user": is_staff,
    }
