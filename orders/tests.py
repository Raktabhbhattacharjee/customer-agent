from decimal import Decimal

from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.test import TestCase

from .models import Order, Product, RefundRequest


class ModelTests(TestCase):
    def setUp(self):
        self.product = Product.objects.create(
            name="Wireless Headphones",
            sku="WH-100",
            price=Decimal("49.99"),
            stock_quantity=10,
        )

    def test_order_calculates_total_from_product(self):
        order = Order.objects.create(
            product=self.product,
            customer_name="Jane Doe",
            customer_email="jane@example.com",
            quantity=2,
        )
        self.assertEqual(order.total_amount, Decimal("99.98"))
        self.assertTrue(order.order_number.startswith("ORD-"))

    def test_refund_defaults_to_order_total_and_validates(self):
        order = Order.objects.create(
            product=self.product,
            customer_name="Jane Doe",
            customer_email="jane@example.com",
            quantity=1,
        )
        refund = RefundRequest.objects.create(
            order=order,
            reason=RefundRequest.Reason.DAMAGED,
        )
        self.assertEqual(refund.refund_amount, Decimal("49.99"))

        too_high = RefundRequest(
            order=order,
            reason=RefundRequest.Reason.OTHER,
            refund_amount=Decimal("100.00"),
        )
        with self.assertRaises(ValidationError):
            too_high.full_clean()

    def test_constraints_enforced(self):
        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                Product.objects.create(
                    name="Bad Price",
                    sku="BAD-1",
                    price=Decimal("-5.00"),
                )
