from decimal import Decimal

from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand

from orders.models import KnowledgeDocument, Order, Product, RefundRequest

User = get_user_model()


class Command(BaseCommand):
    help = "Seeds realistic SupportDesk customers, staff, products, orders, refunds, and knowledge base docs."

    def handle(self, *args, **options):
        # 1. Staff user
        maya, created = User.objects.get_or_create(
            username="maya@supportdesk.io",
            defaults={
                "email": "maya@supportdesk.io",
                "first_name": "Maya",
                "last_name": "Patel",
                "is_staff": True,
                "is_superuser": True,
            },
        )
        if created:
            maya.set_password("staff123")
            maya.save()
        self.stdout.write(f"Staff user ready: {maya.username} (password: staff123)")

        # 2. Customer users
        customers_spec = [
            ("alice@nordicgoods.co", "Alice", "Chen", "alice123"),
            ("marcus.v@oakridge.io", "Marcus", "Vance", "marcus123"),
            ("priya@studio-nair.com", "Priya", "Nair", "priya123"),
            ("dkim@verve.co", "Daniel", "Kim", "daniel123"),
        ]
        customer_users = {}
        for email, first, last, pwd in customers_spec:
            user, c_created = User.objects.get_or_create(
                username=email,
                defaults={
                    "email": email,
                    "first_name": first,
                    "last_name": last,
                    "is_staff": False,
                },
            )
            if c_created:
                user.set_password(pwd)
                user.save()
            customer_users[email] = user
            self.stdout.write(f"Customer user ready: {email} (password: {pwd})")

        # 3. Products
        products_spec = [
            ("SKU-CHAIR-001", "Linen Lounge Chair", "Nordic oak frame with natural linen upholstery.", Decimal("248.00"), 14),
            ("SKU-POUR-002", "Ceramic Pour-Over Set", "Hand-thrown stoneware carafe and dripper.", Decimal("64.00"), 32),
            ("SKU-TRAY-003", "Oak Desk Tray", "Solid white oak organizer tray for desks.", Decimal("42.00"), 48),
            ("SKU-THROW-004", "Merino Wool Throw", "Breathable soft-weave merino blanket.", Decimal("128.00"), 20),
            ("SKU-LAMP-005", "Brass Desk Lamp", "Brushed brass task lamp with rotary dimmer.", Decimal("185.00"), 11),
            ("SKU-DINNER-006", "Stoneware Dinnerware", "12-piece matte glazed dinnerware set.", Decimal("92.00"), 9),
        ]
        products = {}
        for sku, name, desc, price, stock in products_spec:
            prod, _ = Product.objects.get_or_create(
                sku=sku,
                defaults={
                    "name": name,
                    "description": desc,
                    "price": price,
                    "stock_quantity": stock,
                },
            )
            products[sku] = prod

        # 4. Orders
        orders_spec = [
            ("ORD-ALICE002", "SKU-CHAIR-001", "Alice Chen", "alice@nordicgoods.co", 1, Decimal("248.00"), Order.Status.CONFIRMED),
            ("ORD-ALICE001", "SKU-POUR-002", "Alice Chen", "alice@nordicgoods.co", 1, Decimal("64.00"), Order.Status.DELIVERED),
            ("ORD-ALICE000", "SKU-TRAY-003", "Alice Chen", "alice@nordicgoods.co", 1, Decimal("42.00"), Order.Status.DELIVERED),
            ("ORD-MARCUS014", "SKU-THROW-004", "Marcus Vance", "marcus.v@oakridge.io", 1, Decimal("128.00"), Order.Status.DELIVERED),
            ("ORD-PRIYA008", "SKU-LAMP-005", "Priya Nair", "priya@studio-nair.com", 1, Decimal("185.00"), Order.Status.DELIVERED),
            ("ORD-DANIEL003", "SKU-DINNER-006", "Daniel Kim", "dkim@verve.co", 1, Decimal("92.00"), Order.Status.REFUNDED),
        ]
        orders = {}
        for num, sku, cname, cemail, qty, total, status in orders_spec:
            order, _ = Order.objects.get_or_create(
                order_number=num,
                defaults={
                    "product": products[sku],
                    "customer_name": cname,
                    "customer_email": cemail,
                    "quantity": qty,
                    "total_amount": total,
                    "status": status,
                },
            )
            orders[num] = order

        # 5. Refund Requests
        refunds_spec = [
            (
                "REF-2041",
                "ORD-ALICE001",
                RefundRequest.Reason.DAMAGED,
                "The ceramic carafe arrived with a hairline crack near the spout. I have kept the original packaging and would like a full refund rather than a replacement.",
                Decimal("64.00"),
                RefundRequest.Status.PENDING,
                "Verified order ORD-ALICE001 delivered Dec 22. Within 30-day damaged item window per Refund Policy.pdf (Page 4). No return shipment required for items under $75.",
            ),
            (
                "REF-2038",
                "ORD-MARCUS014",
                RefundRequest.Reason.WRONG_ITEM,
                "Ordered the wrong colorway by mistake. Package is unopened and ready for return.",
                Decimal("128.00"),
                RefundRequest.Status.PENDING,
                "Unopened return eligible for prepaid label. Awaiting staff approval to issue return shipping label.",
            ),
            (
                "REF-2035",
                "ORD-PRIYA008",
                RefundRequest.Reason.DAMAGED,
                "Dimmer switch on the base is unresponsive out of the box.",
                Decimal("185.00"),
                RefundRequest.Status.APPROVED,
                "Approved by Maya Patel. Ready to mark as processed once payment payout settles.",
            ),
            (
                "REF-2029",
                "ORD-DANIEL003",
                RefundRequest.Reason.NOT_AS_DESCRIBED,
                "Two salad plates were missing from the 12-piece set.",
                Decimal("92.00"),
                RefundRequest.Status.PROCESSED,
                "Refund of $92.00 settled back to original payment method.",
            ),
        ]
        for ref_num, ord_num, reason, details, amount, status, notes in refunds_spec:
            RefundRequest.objects.get_or_create(
                request_number=ref_num,
                defaults={
                    "order": orders[ord_num],
                    "reason": reason,
                    "details": details,
                    "refund_amount": amount,
                    "status": status,
                    "agent_notes": notes,
                },
            )

        # 6. Knowledge Base Documents
        docs_spec = [
            (
                "Refund Policy.pdf",
                "refund_policy_v2_4.pdf",
                KnowledgeDocument.Category.REFUNDS,
                KnowledgeDocument.Visibility.CUSTOMER,
                KnowledgeDocument.Status.INDEXED,
                "2.4",
                "1.4 MB PDF",
                18,
                "Section 4 — Refund Processing: Approved refunds are issued to the original payment method within 3–5 business days. Damaged items under $75 do not require return shipping.",
            ),
            (
                "Shipping & Delivery Guidelines.pdf",
                "shipping_guidelines.pdf",
                KnowledgeDocument.Category.SHIPPING,
                KnowledgeDocument.Visibility.CUSTOMER,
                KnowledgeDocument.Status.INDEXED,
                "1.8",
                "980 KB PDF",
                14,
                "Standard orders dispatch within 1–2 business days and arrive within 3–5 business days. Express orders ship same-day before 2 PM.",
            ),
            (
                "Cancellation Policy.pdf",
                "cancellation_policy.pdf",
                KnowledgeDocument.Category.CANCELLATIONS,
                KnowledgeDocument.Visibility.CUSTOMER,
                KnowledgeDocument.Status.INDEXED,
                "1.2",
                "620 KB PDF",
                9,
                "Orders in Pending, Confirmed, or early Shipped states can be cancelled immediately from your dashboard or via Agent Chat. Delivered orders require a refund request.",
            ),
            (
                "Product Information.docx",
                "product_information_2026.docx",
                KnowledgeDocument.Category.PRODUCTS,
                KnowledgeDocument.Visibility.CUSTOMER,
                KnowledgeDocument.Status.PROCESSING,
                "3.0",
                "2.1 MB DOCX",
                0,
                "Care instructions, materials, dimensions, and warranty information for the 2026 Nordic Goods collection.",
            ),
            (
                "Internal Support Guidelines.pdf",
                "internal_support_guidelines.pdf",
                KnowledgeDocument.Category.INTERNAL,
                KnowledgeDocument.Visibility.STAFF,
                KnowledgeDocument.Status.FAILED,
                "1.0",
                "1.8 MB PDF",
                0,
                "Escalation matrix and goodwill credit limits for SupportDesk agents. Requires reprocessing after OCR timeout.",
            ),
        ]
        for title, fname, cat, vis, st, ver, size, chunks, preview in docs_spec:
            KnowledgeDocument.objects.get_or_create(
                title=title,
                defaults={
                    "filename": fname,
                    "category": cat,
                    "visibility": vis,
                    "status": st,
                    "uploaded_by": maya,
                    "version": ver,
                    "file_size_label": size,
                    "chunk_count": chunks,
                    "content_preview": preview,
                },
            )

        self.stdout.write(self.style.SUCCESS("SupportDesk seed data is ready!"))
