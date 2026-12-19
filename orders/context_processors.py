from .models import RefundRequest


def workspace_counts(request):
    """Provides sidebar badge counts across all templates."""
    try:
        open_refunds_count = RefundRequest.objects.filter(
            status__in=[RefundRequest.Status.PENDING, RefundRequest.Status.UNDER_REVIEW]
        ).count()
    except Exception:
        open_refunds_count = 0
    return {"open_refunds_count": open_refunds_count}
