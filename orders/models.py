import uuid
from decimal import Decimal

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import models


def generate_order_number() -> str:
    return f"ORD-{uuid.uuid4().hex[:8].upper()}"


def generate_refund_number() -> str:
    return f"REF-{uuid.uuid4().hex[:8].upper()}"


class Product(models.Model):
    name = models.CharField(max_length=200)
    sku = models.CharField(max_length=64, unique=True)
    description = models.TextField(blank=True, default="")
    price = models.DecimalField(max_digits=10, decimal_places=2)
    stock_quantity = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["name"]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(price__gte=0),
                name="product_price_gte_0",
            ),
        ]

    def __str__(self) -> str:
        return f"{self.name} ({self.sku})"


class Order(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        CONFIRMED = "confirmed", "Confirmed"
        SHIPPED = "shipped", "Shipped"
        DELIVERED = "delivered", "Delivered"
        CANCELLED = "cancelled", "Cancelled"
        REFUNDED = "refunded", "Refunded"

    order_number = models.CharField(
        max_length=32,
        unique=True,
        db_index=True,
        default=generate_order_number,
    )
    product = models.ForeignKey(
        Product,
        on_delete=models.PROTECT,
        related_name="orders",
    )
    customer_name = models.CharField(max_length=120)
    customer_email = models.EmailField(db_index=True)
    quantity = models.PositiveIntegerField(default=1)
    total_amount = models.DecimalField(max_digits=10, decimal_places=2, blank=True)
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
        db_index=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(quantity__gt=0),
                name="order_quantity_gt_0",
            ),
            models.CheckConstraint(
                condition=models.Q(total_amount__gte=0),
                name="order_total_amount_gte_0",
            ),
        ]

    def __str__(self) -> str:
        return f"{self.order_number} - {self.product.name} ({self.status})"

    def save(self, *args, **kwargs):
        if self.total_amount is None and self.product_id is not None:
            self.total_amount = self.product.price * self.quantity
        super().save(*args, **kwargs)


class RefundRequest(models.Model):
    class Reason(models.TextChoices):
        DAMAGED = "damaged", "Damaged item"
        WRONG_ITEM = "wrong_item", "Wrong item received"
        NOT_AS_DESCRIBED = "not_as_described", "Item not as described"
        LATE_DELIVERY = "late_delivery", "Late delivery"
        CHANGED_MIND = "changed_mind", "Changed mind"
        OTHER = "other", "Other"

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        UNDER_REVIEW = "under_review", "Under review"
        APPROVED = "approved", "Approved"
        REJECTED = "rejected", "Rejected"
        PROCESSED = "processed", "Processed"

    request_number = models.CharField(
        max_length=32,
        unique=True,
        db_index=True,
        default=generate_refund_number,
    )
    order = models.ForeignKey(
        Order,
        on_delete=models.PROTECT,
        related_name="refund_requests",
    )
    reason = models.CharField(max_length=30, choices=Reason.choices)
    details = models.TextField(blank=True, default="")
    refund_amount = models.DecimalField(max_digits=10, decimal_places=2, blank=True)
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PENDING,
        db_index=True,
    )
    agent_notes = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-created_at"]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(refund_amount__gt=0),
                name="refund_amount_gt_0",
            ),
        ]

    def __str__(self) -> str:
        return f"{self.request_number} - {self.order.order_number} ({self.status})"

    def clean(self):
        super().clean()
        if self.refund_amount is not None:
            if self.refund_amount <= Decimal("0"):
                raise ValidationError(
                    {"refund_amount": "Refund amount must be greater than zero."}
                )
            if self.order_id is not None and self.refund_amount > self.order.total_amount:
                raise ValidationError(
                    {"refund_amount": "Refund amount cannot exceed the order total."}
                )

    def save(self, *args, **kwargs):
        if self.refund_amount is None and self.order_id is not None:
            self.refund_amount = self.order.total_amount
        super().save(*args, **kwargs)


class KnowledgeDocument(models.Model):
    class Category(models.TextChoices):
        REFUNDS = "refunds", "Refunds & Returns"
        SHIPPING = "shipping", "Shipping & Delivery"
        CANCELLATIONS = "cancellations", "Cancellations"
        PRODUCTS = "products", "Product Information"
        INTERNAL = "internal", "Internal Support"

    class Visibility(models.TextChoices):
        CUSTOMER = "customer_visible", "Customer Visible"
        STAFF = "staff_only", "Staff Only"

    class Status(models.TextChoices):
        INDEXED = "indexed", "Indexed"
        PROCESSING = "processing", "Processing"
        FAILED = "failed", "Failed"
        ARCHIVED = "archived", "Archived"

    title = models.CharField(max_length=200)
    filename = models.CharField(max_length=200, blank=True, default="")
    category = models.CharField(
        max_length=32,
        choices=Category.choices,
        default=Category.REFUNDS,
        db_index=True,
    )
    visibility = models.CharField(
        max_length=24,
        choices=Visibility.choices,
        default=Visibility.CUSTOMER,
        db_index=True,
    )
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PROCESSING,
        db_index=True,
    )
    uploaded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="uploaded_documents",
    )
    version = models.CharField(max_length=20, default="1.0")
    file_size_label = models.CharField(max_length=40, default="1.0 MB PDF")
    chunk_count = models.PositiveIntegerField(default=0)
    content_preview = models.TextField(blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]

    def __str__(self) -> str:
        return f"{self.title} ({self.get_status_display()})"


class Conversation(models.Model):
    class Status(models.TextChoices):
        OPEN = "open", "Open"
        RESOLVED = "resolved", "Resolved"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="conversations",
    )
    title = models.CharField(max_length=120, blank=True, default="")
    focused_order = models.ForeignKey(
        Order,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="focused_conversations",
    )
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.OPEN,
        db_index=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]

    def __str__(self) -> str:
        label = self.title or f"Conversation {self.pk}"
        return f"{label} ({self.get_status_display()})"


class Message(models.Model):
    class Role(models.TextChoices):
        USER = "user", "User"
        ASSISTANT = "assistant", "Assistant"

    conversation = models.ForeignKey(
        Conversation,
        on_delete=models.CASCADE,
        related_name="messages",
    )
    role = models.CharField(
        max_length=20,
        choices=Role.choices,
    )
    content = models.TextField()
    card_payload = models.JSONField(null=True, blank=True)
    actions_payload = models.JSONField(default=list, blank=True)
    confirmation_payload = models.JSONField(null=True, blank=True)
    citation = models.CharField(max_length=240, blank=True, default="")
    run_id = models.CharField(max_length=40, blank=True, default="", db_index=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at", "pk"]

    def __str__(self) -> str:
        preview = (self.content or "")[:40]
        return f"{self.get_role_display()}: {preview}"

