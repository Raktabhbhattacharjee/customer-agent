from .models import RefundRequest


def workspace_counts(request):
    """Provides sidebar badge counts scoped to the signed-in user."""
    open_refunds_count = 0
    if getattr(request, "user", None) and request.user.is_authenticated:
        try:
            qs = RefundRequest.objects.filter(
                status__in=[RefundRequest.Status.PENDING, RefundRequest.Status.UNDER_REVIEW]
            )
            if not (request.user.is_staff or request.user.is_superuser):
                if request.user.email:
                    qs = qs.filter(order__customer_email__iexact=request.user.email)
                else:
                    qs = qs.none()
            open_refunds_count = qs.count()
        except Exception:
            open_refunds_count = 0
    return {"open_refunds_count": open_refunds_count}
