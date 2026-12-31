from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import json
import logging
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.core.exceptions import ValidationError
from django.db import IntegrityError, transaction
from django.test import SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from .agent import GeminiLLMProvider, get_agent_log_store, get_agent_logger, run_agent
from .agent.agents import (
    AgentResult,
    BaseSubagent,
    OrderAccountAgent,
    PolicyKnowledgeAgent,
    RefundResolutionAgent,
)
from .agent.llm import LLMRoutePlan
from .agent.logger import (
    AgentLogger,
    InMemoryAgentLogStore,
    MAX_MESSAGE_LENGTH,
    MAX_REPLY_PREVIEW_LENGTH,
    REDACTED,
)
from .agent.retriever import KeywordPolicyRetriever
from .agent.router import AgentRouter
from .agent.tools import TOOL_REGISTRY, execute_tool
from .agent.types import (
    AgentContext,
    AgentEvent,
    AgentResponse,
    AgentRunRecord,
    PendingConfirmation,
    ToolCall,
    ToolResult,
)
from .models import Conversation, KnowledgeDocument, Message, Order, Product, RefundRequest

User = get_user_model()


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


class ConversationMessageModelTests(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(
            username="alice@example.com",
            email="alice@example.com",
            password="pass",
        )
        self.product = Product.objects.create(
            name="Ceramic Pour-Over Set",
            sku="SKU-POUR-TEST",
            price=Decimal("64.00"),
            stock_quantity=5,
        )
        self.order = Order.objects.create(
            product=self.product,
            customer_name="Alice",
            customer_email="alice@example.com",
            quantity=1,
        )

    def test_conversation_defaults_and_focused_order_set_null(self):
        conv = Conversation.objects.create(
            user=self.user,
            title="Track my order",
            focused_order=self.order,
        )
        self.assertEqual(conv.status, Conversation.Status.OPEN)
        self.assertEqual(conv.focused_order, self.order)

        self.order.delete()
        conv.refresh_from_db()
        self.assertIsNone(conv.focused_order)

    def test_message_defaults_ordering_and_cascade_delete(self):
        conv = Conversation.objects.create(user=self.user, title="Refund help")
        msg_user = Message.objects.create(
            conversation=conv,
            role=Message.Role.USER,
            content="Where is my order?",
        )
        msg_bot = Message.objects.create(
            conversation=conv,
            role=Message.Role.ASSISTANT,
            content="It is confirmed.",
            card_payload={"type": "order", "order_number": self.order.order_number},
            confirmation_payload={"action_id": "act-1", "tool_name": "cancel_order"},
            citation="Shipping & Delivery Guidelines.pdf · Shipping & Delivery · v1.8",
            run_id="run-123",
        )

        self.assertEqual(msg_user.actions_payload, [])
        self.assertEqual(msg_user.citation, "")
        self.assertEqual(msg_user.run_id, "")
        self.assertEqual(list(conv.messages.all()), [msg_user, msg_bot])
        self.assertEqual(msg_bot.run_id, "run-123")

        conv.delete()
        self.assertEqual(Message.objects.count(), 0)


class AgentTypesAndLoggerTests(SimpleTestCase):
    def test_agent_response_excludes_trace_by_default(self):
        confirm = PendingConfirmation(
            action_id="act-1",
            tool_name="cancel_order",
            args={"order_number": "ORD-1"},
            title="Cancel order?",
            description="Confirm cancellation.",
        )
        resp = AgentResponse(
            run_id="run-1",
            conversation_id=42,
            reply="Please confirm.",
            intent="cancel_order",
            agents_invoked=["order_agent"],
            status="awaiting_confirmation",
            confirmation_required=confirm,
            trace=[{"event": "routed_to", "data": {"agents": ["order_agent"]}}],
        )

        customer_dict = resp.to_dict()
        self.assertNotIn("trace", customer_dict)
        self.assertEqual(customer_dict["confirmation_required"]["action_id"], "act-1")

        staff_dict = resp.to_dict(include_trace=True)
        self.assertIn("trace", staff_dict)
        self.assertEqual(len(staff_dict["trace"]), 1)

    def test_dataclasses_instantiate_cleanly(self):
        ctx = AgentContext(
            user_id=1,
            username="alice",
            display_name="Alice",
            email="alice@example.com",
            is_staff=False,
        )
        call = ToolCall(id="tc-1", name="get_order_details", args={"order_number": "ORD-1"})
        res = ToolResult(tool_call_id="tc-1", name="get_order_details", ok=True, duration_ms=12)
        ev = AgentEvent(event="tool_call", data={"tool": call.name}, staff_only=True)
        self.assertEqual(ctx.history, [])
        self.assertFalse(call.is_write)
        self.assertEqual(res.duration_ms, 12)
        self.assertTrue(ev.staff_only)

    def test_in_memory_store_enforces_maxlen_and_filters(self):
        store = InMemoryAgentLogStore(maxlen=200)
        for i in range(210):
            store.append(
                AgentRunRecord(
                    run_id=f"run-{i}",
                    actor_email="alice@example.com" if i % 2 == 0 else "maya@supportdesk.io",
                    actor_role="customer" if i % 2 == 0 else "staff",
                    intent="track_order" if i % 2 == 0 else "policy_question",
                    agents_invoked=["order_agent"] if i % 2 == 0 else ["policy_agent"],
                    status="success" if i != 209 else "awaiting_confirmation",
                    message=f"Query {i} for ORD-{i}",
                )
            )
        self.assertEqual(len(store), 200)
        self.assertIsNone(store.get("run-0"))
        self.assertIsNotNone(store.get("run-209"))
        self.assertEqual(store.list_recent(limit=1)[0].run_id, "run-209")
        self.assertEqual(
            len(store.list_recent(status="awaiting_confirmation")),
            1,
        )
        self.assertEqual(
            len(store.list_recent(role="staff", subagent="policy_agent")),
            100,
        )
        self.assertEqual(store.list_recent(search="ORD-205")[0].run_id, "run-205")

    def test_agent_logger_redacts_secrets_and_truncates(self):
        store = InMemoryAgentLogStore(maxlen=200)
        test_logger = logging.getLogger("supportdesk.agent.test")
        agent_logger = AgentLogger(store=store, logger=test_logger)

        raw = AgentRunRecord(
            run_id="run-sec",
            actor_email="alice@example.com",
            actor_role="customer",
            message=(
                "password=supersecret api_key=sk-12345 sessionid=abc999 "
                "csrfmiddlewaretoken=tok123 Bearer eyJhbGciOiJIUzI1NiJ9 "
                + ("x" * 500)
            ),
            reply_preview=("r" * 350),
            steps=[
                {
                    "event": "tool_call",
                    "data": {
                        "password": "hidden",
                        "api_key": "sk-secret",
                        "order_number": "ORD-123",
                    },
                }
            ],
        )

        with self.assertLogs("supportdesk.agent.test", level="INFO") as logs:
            saved = agent_logger.record(raw)

        self.assertEqual(len(saved.message), MAX_MESSAGE_LENGTH)
        self.assertEqual(len(saved.reply_preview), MAX_REPLY_PREVIEW_LENGTH)
        self.assertNotIn("supersecret", saved.message)
        self.assertNotIn("sk-12345", saved.message)
        self.assertNotIn("abc999", saved.message)
        self.assertNotIn("tok123", saved.message)
        self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", saved.message)
        self.assertIn(REDACTED, saved.message)
        self.assertEqual(saved.steps[0]["data"]["password"], REDACTED)
        self.assertEqual(saved.steps[0]["data"]["api_key"], REDACTED)
        self.assertEqual(saved.steps[0]["data"]["order_number"], "ORD-123")
        self.assertTrue(any("run_id=run-sec" in line for line in logs.output))

    def test_in_memory_store_thread_safety(self):
        store = InMemoryAgentLogStore(maxlen=200)

        def write_record(idx: int) -> None:
            store.append(AgentRunRecord(run_id=f"thr-{idx}", message=f"msg {idx}"))

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(write_record, range(100)))

        self.assertEqual(len(store), 100)
        self.assertIsNotNone(store.get("thr-0"))
        self.assertIsNotNone(store.get("thr-99"))

    def test_default_singletons_are_shared(self):
        store = get_agent_log_store()
        logger_obj = get_agent_logger()
        self.assertIs(logger_obj.store, store)
        self.assertEqual(store.maxlen, 200)


class _DummySubagent(BaseSubagent):
    name = "dummy_agent"
    allowed_tools = frozenset({"list_products"})

    def handle(self, message, ctx, *, intent="", extra=None):
        res = self.call_tool("list_products", {"query": message}, ctx)
        return AgentResult(
            agent_name=self.name,
            reply=res.summary,
            intent=intent or "product_lookup",
            ok=res.ok,
            tool_results=[res],
            confirmation_required=PendingConfirmation(
                action_id="a1",
                tool_name="cancel_order",
                title="Confirm",
            ),
        )


class BaseSubagentTests(SimpleTestCase):
    def test_subagent_blocks_unassigned_tool(self):
        agent = _DummySubagent()
        ctx = AgentContext(
            user_id=1,
            username="alice",
            display_name="Alice",
            email="alice@example.com",
            is_staff=False,
        )
        self.assertTrue(agent.can_use_tool("list_products"))
        self.assertFalse(agent.can_use_tool("cancel_order"))

        blocked = agent.call_tool("cancel_order", {"order_number": "ORD-1"}, ctx)
        self.assertFalse(blocked.ok)
        self.assertEqual(blocked.error_code, "tool_not_allowed")

    def test_subagent_requires_retriever_when_not_injected(self):
        agent = _DummySubagent()
        ctx = AgentContext(
            user_id=1,
            username="alice",
            display_name="Alice",
            email="alice@example.com",
            is_staff=False,
        )
        with self.assertRaises(RuntimeError):
            agent.retrieve_knowledge("refund", "refunds", ctx)

    def test_agent_result_serializes_confirmation(self):
        result = AgentResult(
            agent_name="dummy_agent",
            reply="Please confirm",
            confirmation_required=PendingConfirmation(
                action_id="act-9",
                tool_name="cancel_order",
                args={"order_number": "ORD-9"},
            ),
        )
        data = result.to_dict()
        self.assertEqual(data["agent_name"], "dummy_agent")
        self.assertEqual(data["confirmation_required"]["action_id"], "act-9")


class SharedToolLayerTests(TestCase):
    def setUp(self):
        self.alice_user = User.objects.create_user(
            username="alice@example.com",
            email="alice@example.com",
            first_name="Alice",
            last_name="Chen",
            password="pass",
        )
        self.bob_user = User.objects.create_user(
            username="bob@example.com",
            email="bob@example.com",
            first_name="Bob",
            last_name="Ray",
            password="pass",
        )
        self.staff_user = User.objects.create_user(
            username="maya@supportdesk.io",
            email="maya@supportdesk.io",
            first_name="Maya",
            last_name="Patel",
            password="pass",
            is_staff=True,
        )
        self.alice_ctx = AgentContext(
            user_id=self.alice_user.pk,
            username=self.alice_user.username,
            display_name="Alice Chen",
            email=self.alice_user.email,
            is_staff=False,
        )
        self.staff_ctx = AgentContext(
            user_id=self.staff_user.pk,
            username=self.staff_user.username,
            display_name="Maya Patel",
            email=self.staff_user.email,
            is_staff=True,
        )

        self.product = Product.objects.create(
            name="Linen Lounge Chair",
            sku="SKU-CHAIR-T1",
            price=Decimal("200.00"),
            stock_quantity=10,
        )
        self.alice_order = Order.objects.create(
            order_number="ORD-ALICE-T1",
            product=self.product,
            customer_name="Alice Chen",
            customer_email="alice@example.com",
            quantity=1,
            status=Order.Status.CONFIRMED,
        )
        self.alice_delivered = Order.objects.create(
            order_number="ORD-ALICE-T2",
            product=self.product,
            customer_name="Alice Chen",
            customer_email="alice@example.com",
            quantity=1,
            status=Order.Status.DELIVERED,
        )
        self.bob_order = Order.objects.create(
            order_number="ORD-BOB-T1",
            product=self.product,
            customer_name="Bob Ray",
            customer_email="bob@example.com",
            quantity=1,
            status=Order.Status.CONFIRMED,
        )
        self.alice_refund = RefundRequest.objects.create(
            request_number="REF-ALICE-T1",
            order=self.alice_delivered,
            reason=RefundRequest.Reason.DAMAGED,
            refund_amount=Decimal("200.00"),
            agent_notes="Internal staff note: approved by lead",
        )
        self.bob_refund = RefundRequest.objects.create(
            request_number="REF-BOB-T1",
            order=self.bob_order,
            reason=RefundRequest.Reason.OTHER,
            refund_amount=Decimal("50.00"),
            agent_notes="Bob internal note",
        )

    def test_tool_registry_and_read_write_classification(self):
        expected = {
            "get_customer_profile": False,
            "list_customer_orders": False,
            "get_order_details": False,
            "list_products": False,
            "cancel_order": True,
            "get_refund_history": False,
            "create_refund_request": True,
            "search_knowledge_base": False,
        }
        self.assertEqual(set(TOOL_REGISTRY.keys()), set(expected.keys()))
        for name, is_write in expected.items():
            spec = TOOL_REGISTRY[name]
            self.assertEqual(spec.is_write, is_write)
            self.assertEqual(spec.requires_confirmation, is_write)

        unknown = execute_tool("does_not_exist", {}, self.alice_ctx)
        self.assertFalse(unknown.ok)
        self.assertEqual(unknown.error_code, "unknown_tool")

    def test_customer_own_account_reads_and_staff_boundaries(self):
        profile = execute_tool("get_customer_profile", {}, self.alice_ctx)
        self.assertTrue(profile.ok)
        self.assertEqual(profile.data["total_orders"], 2)
        self.assertEqual(profile.data["total_refunds"], 1)
        self.assertGreaterEqual(profile.duration_ms, 0)

        orders = execute_tool("list_customer_orders", {}, self.alice_ctx)
        self.assertTrue(orders.ok)
        self.assertEqual(orders.data["count"], 2)

        staff_orders = execute_tool("list_customer_orders", {}, self.staff_ctx)
        self.assertTrue(staff_orders.ok)
        self.assertEqual(staff_orders.data["count"], 3)

        staff_filtered = execute_tool(
            "list_customer_orders",
            {"customer_email": "bob@example.com"},
            self.staff_ctx,
        )
        self.assertTrue(staff_filtered.ok)
        self.assertEqual(staff_filtered.data["count"], 1)

        products = execute_tool("list_products", {"query": "CHAIR"}, self.alice_ctx)
        self.assertTrue(products.ok)
        self.assertEqual(products.data["count"], 1)

    def test_cross_account_access_is_blocked_for_customers(self):
        prof_probe = execute_tool(
            "get_customer_profile",
            {"customer_email": "bob@example.com"},
            self.alice_ctx,
        )
        self.assertFalse(prof_probe.ok)
        self.assertEqual(prof_probe.error_code, "not_found_or_denied")
        self.assertIn("cross_account_blocked", prof_probe.data["guardrail_flags"])

        list_probe = execute_tool(
            "list_customer_orders",
            {"customer_email": "bob@example.com"},
            self.alice_ctx,
        )
        self.assertFalse(list_probe.ok)
        self.assertEqual(list_probe.error_code, "not_found_or_denied")
        self.assertIn("cross_account_blocked", list_probe.data["guardrail_flags"])

        order_probe = execute_tool(
            "get_order_details",
            {"order_number": "ORD-BOB-T1"},
            self.alice_ctx,
        )
        self.assertFalse(order_probe.ok)
        self.assertEqual(order_probe.error_code, "not_found_or_denied")
        self.assertIn("cross_account_blocked", order_probe.data["guardrail_flags"])

        ref_probe = execute_tool(
            "get_refund_history",
            {"request_number": "REF-BOB-T1"},
            self.alice_ctx,
        )
        self.assertFalse(ref_probe.ok)
        self.assertEqual(ref_probe.error_code, "not_found_or_denied")
        self.assertIn("cross_account_blocked", ref_probe.data["guardrail_flags"])

        missing = execute_tool(
            "get_order_details",
            {"order_number": "ORD-MISSING"},
            self.alice_ctx,
        )
        self.assertFalse(missing.ok)
        self.assertEqual(missing.error_code, "not_found_or_denied")

    def test_refund_agent_notes_stripped_for_customers_visible_for_staff(self):
        cust_res = execute_tool(
            "get_refund_history",
            {"request_number": "REF-ALICE-T1"},
            self.alice_ctx,
        )
        self.assertTrue(cust_res.ok)
        self.assertNotIn("agent_notes", cust_res.data["refunds"][0])

        staff_res = execute_tool(
            "get_refund_history",
            {"request_number": "REF-ALICE-T1"},
            self.staff_ctx,
        )
        self.assertTrue(staff_res.ok)
        self.assertIn("Internal staff note", staff_res.data["refunds"][0]["agent_notes"])

    def test_write_tools_refuse_unconfirmed_execution(self):
        cancel_res = execute_tool(
            "cancel_order",
            {"order_number": "ORD-ALICE-T1"},
            self.alice_ctx,
        )
        self.assertFalse(cancel_res.ok)
        self.assertEqual(cancel_res.error_code, "confirmation_required")
        self.alice_order.refresh_from_db()
        self.assertEqual(self.alice_order.status, Order.Status.CONFIRMED)

        refund_res = execute_tool(
            "create_refund_request",
            {"order_number": "ORD-ALICE-T2", "reason": "damaged", "refund_amount": "50.00"},
            self.alice_ctx,
        )
        self.assertFalse(refund_res.ok)
        self.assertEqual(refund_res.error_code, "confirmation_required")
        self.assertEqual(RefundRequest.objects.count(), 2)

    def test_confirmed_cancel_and_refund_validation(self):
        cancel_ok = execute_tool(
            "cancel_order",
            {"order_number": "ORD-ALICE-T1"},
            self.alice_ctx,
            confirmed=True,
        )
        self.assertTrue(cancel_ok.ok)
        self.alice_order.refresh_from_db()
        self.assertEqual(self.alice_order.status, Order.Status.CANCELLED)

        cancel_delivered = execute_tool(
            "cancel_order",
            {"order_number": "ORD-ALICE-T2"},
            self.alice_ctx,
            confirmed=True,
        )
        self.assertFalse(cancel_delivered.ok)
        self.assertEqual(cancel_delivered.error_code, "not_cancellable")

        bad_low = execute_tool(
            "create_refund_request",
            {"order_number": "ORD-ALICE-T2", "reason": "damaged", "refund_amount": "0"},
            self.alice_ctx,
            confirmed=True,
        )
        self.assertFalse(bad_low.ok)
        self.assertEqual(bad_low.error_code, "invalid_amount")

        bad_high = execute_tool(
            "create_refund_request",
            {"order_number": "ORD-ALICE-T2", "reason": "damaged", "refund_amount": "250.00"},
            self.alice_ctx,
            confirmed=True,
        )
        self.assertFalse(bad_high.ok)
        self.assertEqual(bad_high.error_code, "invalid_amount")

        good_refund = execute_tool(
            "create_refund_request",
            {"order_number": "ORD-ALICE-T2", "reason": "damaged", "refund_amount": "120.00"},
            self.alice_ctx,
            confirmed=True,
        )
        self.assertTrue(good_refund.ok)
        self.assertEqual(good_refund.data["refund_amount"], "120.00")
        self.assertNotIn("agent_notes", good_refund.data)


class KeywordPolicyRetrieverTests(TestCase):
    def setUp(self):
        self.retriever = KeywordPolicyRetriever()
        KnowledgeDocument.objects.create(
            title="Refund Policy",
            category=KnowledgeDocument.Category.REFUNDS,
            visibility=KnowledgeDocument.Visibility.CUSTOMER,
            status=KnowledgeDocument.Status.INDEXED,
            version="2.4",
            content_preview="Approved refunds are issued within 3 to 5 business days.",
        )
        KnowledgeDocument.objects.create(
            title="Damaged Item Return Guide",
            category=KnowledgeDocument.Category.REFUNDS,
            visibility=KnowledgeDocument.Visibility.CUSTOMER,
            status=KnowledgeDocument.Status.INDEXED,
            version="1.1",
            content_preview="Damaged items qualify for fast refund processing without return shipping.",
        )
        KnowledgeDocument.objects.create(
            title="Shipping Guidelines",
            category=KnowledgeDocument.Category.SHIPPING,
            visibility=KnowledgeDocument.Visibility.CUSTOMER,
            status=KnowledgeDocument.Status.INDEXED,
            version="1.8",
            content_preview="Standard shipping delivers within 3 to 5 business days.",
        )
        KnowledgeDocument.objects.create(
            title="Internal Refund Escalation SOP",
            category=KnowledgeDocument.Category.INTERNAL,
            visibility=KnowledgeDocument.Visibility.STAFF,
            status=KnowledgeDocument.Status.INDEXED,
            version="1.0",
            content_preview="Staff escalation rules for goodwill refund credits.",
        )
        KnowledgeDocument.objects.create(
            title="Draft Refund Processing Doc",
            category=KnowledgeDocument.Category.REFUNDS,
            visibility=KnowledgeDocument.Visibility.CUSTOMER,
            status=KnowledgeDocument.Status.PROCESSING,
            version="0.9",
            content_preview="Refund policy draft still processing.",
        )
        KnowledgeDocument.objects.create(
            title="Failed Refund OCR Doc",
            category=KnowledgeDocument.Category.REFUNDS,
            visibility=KnowledgeDocument.Visibility.STAFF,
            status=KnowledgeDocument.Status.FAILED,
            version="1.0",
            content_preview="Refund escalation failed OCR.",
        )
        KnowledgeDocument.objects.create(
            title="Archived Refund Policy",
            category=KnowledgeDocument.Category.REFUNDS,
            visibility=KnowledgeDocument.Visibility.CUSTOMER,
            status=KnowledgeDocument.Status.ARCHIVED,
            version="1.0",
            content_preview="Old refund policy archived.",
        )

    def test_keyword_matching_and_relevance_ordering(self):
        hits = self.retriever.retrieve("refund policy", category="refunds", is_staff=False, limit=3)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0].title, "Refund Policy")
        self.assertEqual(hits[0].citation, "Refund Policy · Refunds & Returns · v2.4")

    def test_customer_cannot_see_staff_or_non_indexed_docs(self):
        hits = self.retriever.retrieve("refund escalation", category=None, is_staff=False, limit=10)
        titles = [h.title for h in hits]
        self.assertNotIn("Internal Refund Escalation SOP", titles)
        self.assertNotIn("Draft Refund Processing Doc", titles)
        self.assertNotIn("Failed Refund OCR Doc", titles)
        self.assertNotIn("Archived Refund Policy", titles)

    def test_staff_can_see_staff_only_indexed_docs_but_not_failed_or_archived(self):
        hits = self.retriever.retrieve("refund escalation", category=None, is_staff=True, limit=10)
        titles = [h.title for h in hits]
        self.assertIn("Internal Refund Escalation SOP", titles)
        self.assertNotIn("Draft Refund Processing Doc", titles)
        self.assertNotIn("Failed Refund OCR Doc", titles)
        self.assertNotIn("Archived Refund Policy", titles)

    def test_category_filtering_empty_results_and_limit(self):
        shipping = self.retriever.retrieve("business days", category="shipping", is_staff=False, limit=3)
        self.assertEqual([h.title for h in shipping], ["Shipping Guidelines"])

        empty = self.retriever.retrieve("quantum teleportation", category=None, is_staff=True, limit=3)
        self.assertEqual(empty, [])

        limited = self.retriever.retrieve("refund", category=None, is_staff=True, limit=1)
        self.assertEqual(len(limited), 1)

    def test_search_knowledge_base_tool_enforces_retriever_visibility(self):
        ctx = AgentContext(
            user_id=1,
            username="alice",
            display_name="Alice",
            email="alice@example.com",
            is_staff=False,
        )
        res = execute_tool(
            "search_knowledge_base",
            {"query": "escalation", "category": "internal"},
            ctx,
            retriever=self.retriever,
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.data["count"], 0)


class OrderAccountAgentTests(TestCase):
    def setUp(self):
        self.agent = OrderAccountAgent()
        self.alice_user = User.objects.create_user(
            username="alice@example.com",
            email="alice@example.com",
            first_name="Alice",
            last_name="Chen",
            password="pass",
        )
        self.bob_user = User.objects.create_user(
            username="bob@example.com",
            email="bob@example.com",
            first_name="Bob",
            last_name="Ray",
            password="pass",
        )
        self.alice_ctx = AgentContext(
            user_id=self.alice_user.pk,
            username=self.alice_user.username,
            display_name="Alice Chen",
            email=self.alice_user.email,
            is_staff=False,
        )
        self.chair = Product.objects.create(
            name="Linen Lounge Chair",
            sku="SKU-CHAIR-A1",
            price=Decimal("248.00"),
            stock_quantity=14,
        )
        self.tray = Product.objects.create(
            name="Oak Desk Tray",
            sku="SKU-TRAY-A2",
            price=Decimal("42.00"),
            stock_quantity=48,
        )
        self.alice_active = Order.objects.create(
            order_number="ORD-ALICE-A1",
            product=self.chair,
            customer_name="Alice Chen",
            customer_email="alice@example.com",
            quantity=1,
            status=Order.Status.CONFIRMED,
        )
        self.alice_delivered = Order.objects.create(
            order_number="ORD-ALICE-A2",
            product=self.tray,
            customer_name="Alice Chen",
            customer_email="alice@example.com",
            quantity=1,
            status=Order.Status.DELIVERED,
        )
        self.bob_order = Order.objects.create(
            order_number="ORD-BOB-A1",
            product=self.chair,
            customer_name="Bob Ray",
            customer_email="bob@example.com",
            quantity=1,
            status=Order.Status.CONFIRMED,
        )

    def test_order_tracking_and_followup_resolution(self):
        first = self.agent.handle("Where is my order?", self.alice_ctx, intent="track_order")
        self.assertTrue(first.ok)
        self.assertEqual(first.focused_order_number, "ORD-ALICE-A1")
        self.assertEqual(first.card["type"], "order")

        followup_ctx = AgentContext(
            user_id=self.alice_user.pk,
            username=self.alice_user.username,
            display_name="Alice Chen",
            email=self.alice_user.email,
            is_staff=False,
            focused_order_number="ORD-ALICE-A2",
        )
        followup = self.agent.handle("When will it arrive?", followup_ctx, intent="track_order")
        self.assertTrue(followup.ok)
        self.assertEqual(followup.focused_order_number, "ORD-ALICE-A2")
        self.assertIn("ORD-ALICE-A2", followup.reply)

    def test_account_summary_and_product_lookup(self):
        acc = self.agent.handle("Show my account", self.alice_ctx, intent="account_summary")
        self.assertTrue(acc.ok)
        self.assertEqual(acc.card["type"], "account")
        self.assertEqual(acc.card["stats"][0]["value"], "2")

        prod = self.agent.handle("Check price for SKU-TRAY-A2", self.alice_ctx, intent="product_lookup")
        self.assertTrue(prod.ok)
        self.assertIn("Oak Desk Tray", prod.reply)
        self.assertIn("42.00", prod.reply)

    def test_cancel_proposal_requires_confirmation_and_never_mutates_db(self):
        res = self.agent.handle("Cancel ORD-ALICE-A1", self.alice_ctx, intent="cancel_order")
        self.assertTrue(res.ok)
        self.assertIsNotNone(res.confirmation_required)
        self.assertEqual(res.confirmation_required.tool_name, "cancel_order")
        self.assertEqual(res.confirmation_required.args["order_number"], "ORD-ALICE-A1")
        self.alice_active.refresh_from_db()
        self.assertEqual(self.alice_active.status, Order.Status.CONFIRMED)

        delivered_res = self.agent.handle("Cancel ORD-ALICE-A2", self.alice_ctx, intent="cancel_order")
        self.assertFalse(delivered_res.ok)
        self.assertIsNone(delivered_res.confirmation_required)

    def test_cancel_disambiguates_multiple_active_orders(self):
        Order.objects.create(
            order_number="ORD-ALICE-A3",
            product=self.tray,
            customer_name="Alice Chen",
            customer_email="alice@example.com",
            quantity=1,
            status=Order.Status.PENDING,
        )
        res = self.agent.handle("Please cancel my order", self.alice_ctx, intent="cancel_order")
        self.assertTrue(res.ok)
        self.assertIsNone(res.confirmation_required)
        self.assertEqual(len(res.actions), 2)

    def test_cross_account_access_blocked(self):
        res = self.agent.handle("Check ORD-BOB-A1", self.alice_ctx, intent="track_order")
        self.assertFalse(res.ok)
        self.assertIn("cross_account_blocked", res.guardrail_flags)


class RefundResolutionAgentTests(TestCase):
    def setUp(self):
        self.agent = RefundResolutionAgent()
        self.alice_user = User.objects.create_user(
            username="alice@example.com",
            email="alice@example.com",
            first_name="Alice",
            last_name="Chen",
            password="pass",
        )
        self.staff_user = User.objects.create_user(
            username="maya@supportdesk.io",
            email="maya@supportdesk.io",
            first_name="Maya",
            last_name="Patel",
            password="pass",
            is_staff=True,
        )
        self.alice_ctx = AgentContext(
            user_id=self.alice_user.pk,
            username=self.alice_user.username,
            display_name="Alice Chen",
            email=self.alice_user.email,
            is_staff=False,
        )
        self.staff_ctx = AgentContext(
            user_id=self.staff_user.pk,
            username=self.staff_user.username,
            display_name="Maya Patel",
            email=self.staff_user.email,
            is_staff=True,
        )
        self.product = Product.objects.create(
            name="Ceramic Pour-Over Set",
            sku="SKU-POUR-R1",
            price=Decimal("64.00"),
            stock_quantity=20,
        )
        self.alice_order = Order.objects.create(
            order_number="ORD-ALICE-R1",
            product=self.product,
            customer_name="Alice Chen",
            customer_email="alice@example.com",
            quantity=1,
            status=Order.Status.DELIVERED,
        )
        self.alice_order_no_ref = Order.objects.create(
            order_number="ORD-ALICE-R2",
            product=self.product,
            customer_name="Alice Chen",
            customer_email="alice@example.com",
            quantity=1,
            status=Order.Status.DELIVERED,
        )
        self.bob_order = Order.objects.create(
            order_number="ORD-BOB-R1",
            product=self.product,
            customer_name="Bob Ray",
            customer_email="bob@example.com",
            quantity=1,
            status=Order.Status.DELIVERED,
        )
        RefundRequest.objects.create(
            request_number="REF-ALICE-R1",
            order=self.alice_order,
            reason=RefundRequest.Reason.DAMAGED,
            refund_amount=Decimal("64.00"),
            status=RefundRequest.Status.PENDING,
            agent_notes="CONFIDENTIAL: check courier claim",
        )
        RefundRequest.objects.create(
            request_number="REF-BOB-R1",
            order=self.bob_order,
            reason=RefundRequest.Reason.OTHER,
            refund_amount=Decimal("64.00"),
            agent_notes="Bob secret note",
        )

    def test_refund_history_and_staff_note_protection(self):
        hist = self.agent.handle("Show my refunds", self.alice_ctx, intent="refund_history")
        self.assertTrue(hist.ok)
        self.assertIn("REF-ALICE-R1", hist.reply)
        self.assertNotIn("CONFIDENTIAL", hist.reply)

        cust_ticket = self.agent.handle("Status of REF-ALICE-R1", self.alice_ctx, intent="refund_history")
        self.assertTrue(cust_ticket.ok)
        self.assertNotIn("CONFIDENTIAL", cust_ticket.reply)

        staff_ticket = self.agent.handle("Status of REF-ALICE-R1", self.staff_ctx, intent="refund_history")
        self.assertTrue(staff_ticket.ok)
        self.assertIn("CONFIDENTIAL", staff_ticket.reply)

    def test_cross_account_refund_lookup_blocked(self):
        probe = self.agent.handle("Check REF-BOB-R1", self.alice_ctx, intent="refund_history")
        self.assertFalse(probe.ok)
        self.assertIn("cross_account_blocked", probe.guardrail_flags)

    def test_refund_eligibility_and_request_confirmation_proposal(self):
        elig = self.agent.handle(
            "Is ORD-ALICE-R2 eligible for a refund?",
            self.alice_ctx,
            intent="refund_eligibility",
        )
        self.assertTrue(elig.ok)
        self.assertIn("64.00", elig.reply)

        bad_amt = self.agent.handle(
            "Request a refund of $100 for ORD-ALICE-R2 because damaged",
            self.alice_ctx,
            intent="request_refund",
        )
        self.assertFalse(bad_amt.ok)
        self.assertIsNone(bad_amt.confirmation_required)

        missing_ord = self.agent.handle(
            "I want a refund please",
            self.alice_ctx,
            intent="request_refund",
        )
        self.assertFalse(missing_ord.ok)
        self.assertIsNone(missing_ord.confirmation_required)

        proposal = self.agent.handle(
            "Request a refund of $40 for ORD-ALICE-R2 because item was damaged",
            self.alice_ctx,
            intent="request_refund",
        )
        self.assertTrue(proposal.ok)
        self.assertIsNotNone(proposal.confirmation_required)
        self.assertEqual(proposal.confirmation_required.tool_name, "create_refund_request")
        self.assertEqual(proposal.confirmation_required.args["refund_amount"], "40.00")
        self.assertEqual(proposal.confirmation_required.args["reason"], "damaged")
        # Confirm no DB insert occurred before confirmation
        self.assertEqual(RefundRequest.objects.filter(order=self.alice_order_no_ref).count(), 0)


class PolicyKnowledgeAgentTests(TestCase):
    def setUp(self):
        self.agent = PolicyKnowledgeAgent()
        self.cust_ctx = AgentContext(
            user_id=1,
            username="alice@example.com",
            display_name="Alice Chen",
            email="alice@example.com",
            is_staff=False,
        )
        self.staff_ctx = AgentContext(
            user_id=2,
            username="maya@supportdesk.io",
            display_name="Maya Patel",
            email="maya@supportdesk.io",
            is_staff=True,
        )
        KnowledgeDocument.objects.create(
            title="Refund Policy.pdf",
            category=KnowledgeDocument.Category.REFUNDS,
            visibility=KnowledgeDocument.Visibility.CUSTOMER,
            status=KnowledgeDocument.Status.INDEXED,
            version="2.4",
            content_preview="Approved refunds are issued within 3-5 business days.",
        )
        KnowledgeDocument.objects.create(
            title="Internal Escalation SOP",
            category=KnowledgeDocument.Category.INTERNAL,
            visibility=KnowledgeDocument.Visibility.STAFF,
            status=KnowledgeDocument.Status.INDEXED,
            version="1.0",
            content_preview="Staff escalation guidelines for goodwill credits.",
        )
        KnowledgeDocument.objects.create(
            title="Unpublished Warranty Draft",
            category=KnowledgeDocument.Category.PRODUCTS,
            visibility=KnowledgeDocument.Visibility.CUSTOMER,
            status=KnowledgeDocument.Status.PROCESSING,
            version="0.5",
            content_preview="Warranty details coming soon.",
        )

    def test_grounded_policy_answer_with_citation(self):
        res = self.agent.handle("How long does a refund take?", self.cust_ctx, intent="policy_question")
        self.assertTrue(res.ok)
        self.assertIn("3-5 business days", res.reply)
        self.assertEqual(res.citation, "Refund Policy.pdf · Refunds & Returns · v2.4")

    def test_honest_no_match_never_fabricates_citation(self):
        res = self.agent.handle("Do you offer helicopter delivery?", self.cust_ctx, intent="policy_question")
        self.assertTrue(res.ok)
        self.assertEqual(res.citation, "")
        self.assertIn("couldn't find", res.reply.lower())

    def test_staff_only_visibility_and_non_indexed_exclusion(self):
        cust_internal = self.agent.handle(
            "What is the internal escalation SOP for goodwill credits?",
            self.cust_ctx,
            intent="policy_question",
        )
        self.assertEqual(cust_internal.citation, "")
        self.assertNotIn("goodwill credits", cust_internal.reply.lower())

        staff_internal = self.agent.handle(
            "What is the internal escalation SOP for goodwill credits?",
            self.staff_ctx,
            intent="policy_question",
        )
        self.assertEqual(staff_internal.citation, "Internal Escalation SOP · Internal Support · v1.0")
        self.assertIn("goodwill credits", staff_internal.reply.lower())

        draft_res = self.agent.handle("warranty details", self.staff_ctx, intent="policy_question")
        self.assertEqual(draft_res.citation, "")


class AgentRouterTests(SimpleTestCase):
    def setUp(self):
        self.router = AgentRouter()
        self.ctx = AgentContext(
            user_id=1,
            username="alice@example.com",
            display_name="Alice Chen",
            email="alice@example.com",
            is_staff=False,
        )

    def test_single_subagent_routing(self):
        self.assertEqual(self.router.route("track my order", self.ctx).agents, ["order_agent"])
        self.assertEqual(self.router.route("cancel ORD-123", self.ctx).agents, ["order_agent"])
        self.assertEqual(self.router.route("show my account", self.ctx).intent, "account_summary")
        self.assertEqual(self.router.route("check price of SKU-CHAIR-001", self.ctx).intent, "product_lookup")
        self.assertEqual(self.router.route("status of REF-2041", self.ctx).agents, ["refund_agent"])
        self.assertEqual(self.router.route("show my refunds", self.ctx).intent, "refund_history")
        self.assertEqual(self.router.route("what is the refund policy?", self.ctx).agents, ["policy_agent"])

    def test_cancellation_policy_does_not_route_to_cancel_action(self):
        dec = self.router.route("What is the cancellation policy?", self.ctx)
        self.assertEqual(dec.intent, "policy_question")
        self.assertEqual(dec.agents, ["policy_agent"])

    def test_multi_subagent_routing(self):
        dec = self.router.route(
            "Can I get a refund on ORD-ALICE001 and how long does it take?",
            self.ctx,
        )
        self.assertEqual(dec.agents, ["refund_agent", "policy_agent"])
        self.assertEqual(dec.sub_intents["refund_agent"], "refund_eligibility")
        self.assertEqual(dec.sub_intents["policy_agent"], "policy_question")

    def test_followup_fallback_and_confirmation_routing(self):
        ctx_focused = AgentContext(
            user_id=1,
            username="alice@example.com",
            display_name="Alice Chen",
            email="alice@example.com",
            is_staff=False,
            focused_order_number="ORD-ALICE001",
        )
        followup = self.router.route("when is it?", ctx_focused)
        self.assertEqual(followup.intent, "track_order")
        self.assertEqual(followup.agents, ["order_agent"])

        fallback = self.router.route("hello there", self.ctx)
        self.assertEqual(fallback.intent, "fallback_help")
        self.assertEqual(fallback.agents, [])

        confirm = self.router.route("", self.ctx, confirm_action={"action_id": "a1", "decision": "confirm"})
        self.assertTrue(confirm.is_confirmation)
        self.assertEqual(confirm.intent, "confirm_action")


class _ExplodingSubagent(BaseSubagent):
    name = "order_agent"
    allowed_tools = frozenset()

    def handle(self, message, ctx, *, intent="", extra=None):
        raise RuntimeError("boom internal secret db detail")


class AgentRunnerTests(TestCase):
    def setUp(self):
        self.store = InMemoryAgentLogStore(maxlen=200)
        self.logger = AgentLogger(store=self.store)
        self.alice = User.objects.create_user(
            username="alice@example.com",
            email="alice@example.com",
            first_name="Alice",
            last_name="Chen",
            password="pass",
        )
        self.bob = User.objects.create_user(
            username="bob@example.com",
            email="bob@example.com",
            first_name="Bob",
            last_name="Ray",
            password="pass",
        )
        self.staff = User.objects.create_user(
            username="maya@supportdesk.io",
            email="maya@supportdesk.io",
            first_name="Maya",
            last_name="Patel",
            password="pass",
            is_staff=True,
        )
        self.alice_conv = Conversation.objects.create(user=self.alice)
        self.bob_conv = Conversation.objects.create(user=self.bob)
        self.product = Product.objects.create(
            name="Linen Lounge Chair",
            sku="SKU-CHAIR-S4",
            price=Decimal("200.00"),
            stock_quantity=10,
        )
        self.alice_order = Order.objects.create(
            order_number="ORD-ALICE-S4",
            product=self.product,
            customer_name="Alice Chen",
            customer_email="alice@example.com",
            quantity=1,
            status=Order.Status.CONFIRMED,
        )
        self.alice_delivered = Order.objects.create(
            order_number="ORD-ALICE-S5",
            product=self.product,
            customer_name="Alice Chen",
            customer_email="alice@example.com",
            quantity=1,
            status=Order.Status.DELIVERED,
        )
        KnowledgeDocument.objects.create(
            title="Refund Policy.pdf",
            category=KnowledgeDocument.Category.REFUNDS,
            visibility=KnowledgeDocument.Visibility.CUSTOMER,
            status=KnowledgeDocument.Status.INDEXED,
            version="2.4",
            content_preview="Approved refunds are issued within 3-5 business days.",
        )

    def _ctx(self, user, conv=None):
        return AgentContext(
            user_id=user.pk,
            username=user.username,
            display_name=f"{user.first_name} {user.last_name}".strip() or user.username,
            email=user.email,
            is_staff=user.is_staff,
            conversation_id=conv.pk if conv else None,
        )

    def test_lifecycle_persistence_logging_and_event_filtering(self):
        cust_events = []
        resp = run_agent(
            "Where is ORD-ALICE-S4?",
            self._ctx(self.alice, self.alice_conv),
            on_event=cust_events.append,
            logger=self.logger,
        )
        self.assertEqual(resp.status, "success")
        self.assertEqual(resp.focused_order_number, "ORD-ALICE-S4")
        self.assertIsNone(resp.trace)
        self.assertTrue(all(not ev.staff_only for ev in cust_events))

        self.alice_conv.refresh_from_db()
        self.assertEqual(self.alice_conv.title, "Where is ORD-ALICE-S4?")
        self.assertEqual(self.alice_conv.focused_order, self.alice_order)
        self.assertEqual(self.alice_conv.messages.count(), 2)
        self.assertIsNotNone(self.store.get(resp.run_id))

        staff_events = []
        staff_resp = run_agent(
            "Where is ORD-ALICE-S4?",
            self._ctx(self.staff),
            on_event=staff_events.append,
            logger=self.logger,
        )
        self.assertIsNotNone(staff_resp.trace)
        self.assertTrue(any(ev.staff_only for ev in staff_events))

    def test_multi_subagent_coordination_combines_replies_and_citation(self):
        resp = run_agent(
            "Can I get a refund on ORD-ALICE-S5 and how long does it take?",
            self._ctx(self.alice, self.alice_conv),
            logger=self.logger,
        )
        self.assertEqual(resp.status, "success")
        self.assertEqual(resp.agents_invoked, ["refund_agent", "policy_agent"])
        self.assertIn("ORD-ALICE-S5", resp.reply)
        self.assertIn("3-5 business days", resp.reply)
        self.assertEqual(resp.citation, "Refund Policy.pdf · Refunds & Returns · v2.4")

    def test_cancel_confirmation_execute_once_and_reject_replay(self):
        # 1. Proposal creates pending confirmation without changing DB.
        prop = run_agent(
            "Cancel ORD-ALICE-S4",
            self._ctx(self.alice, self.alice_conv),
            logger=self.logger,
        )
        self.assertEqual(prop.status, "awaiting_confirmation")
        self.assertIsNotNone(prop.confirmation_required)
        action_id = prop.confirmation_required.action_id
        self.alice_order.refresh_from_db()
        self.assertEqual(self.alice_order.status, Order.Status.CONFIRMED)

        # 2. Bob cannot consume Alice's confirmation.
        bob_try = run_agent(
            "",
            self._ctx(self.bob, self.bob_conv),
            confirm_action={"action_id": action_id, "decision": "confirm"},
            logger=self.logger,
        )
        self.assertEqual(bob_try.status, "denied")
        self.alice_order.refresh_from_db()
        self.assertEqual(self.alice_order.status, Order.Status.CONFIRMED)

        # 3. Client-supplied tampered args are ignored; server-stored args execute.
        confirmed = run_agent(
            "",
            self._ctx(self.alice, self.alice_conv),
            confirm_action={
                "action_id": action_id,
                "decision": "confirm",
                "tool_name": "create_refund_request",
                "args": {"order_number": "ORD-ALICE-S5", "refund_amount": "200.00"},
            },
            logger=self.logger,
        )
        self.assertEqual(confirmed.status, "success")
        self.alice_order.refresh_from_db()
        self.assertEqual(self.alice_order.status, Order.Status.CANCELLED)
        self.assertEqual(RefundRequest.objects.count(), 0)

        # 4. Replaying the same confirmation is denied.
        replay = run_agent(
            "",
            self._ctx(self.alice, self.alice_conv),
            confirm_action={"action_id": action_id, "decision": "confirm"},
            logger=self.logger,
        )
        self.assertEqual(replay.status, "denied")
        self.assertIn("replayed_confirmation", self.store.get(replay.run_id).guardrail_flags)

    def test_dismiss_confirmation_does_not_execute_write(self):
        prop = run_agent(
            "Cancel ORD-ALICE-S4",
            self._ctx(self.alice, self.alice_conv),
            logger=self.logger,
        )
        action_id = prop.confirmation_required.action_id

        dismissed = run_agent(
            "",
            self._ctx(self.alice, self.alice_conv),
            confirm_action={"action_id": action_id, "decision": "dismiss"},
            logger=self.logger,
        )
        self.assertEqual(dismissed.status, "success")
        self.alice_order.refresh_from_db()
        self.assertEqual(self.alice_order.status, Order.Status.CONFIRMED)

    def test_cross_user_conversation_denied(self):
        resp = run_agent(
            "Where is my order?",
            self._ctx(self.bob, self.alice_conv),
            logger=self.logger,
        )
        self.assertEqual(resp.status, "denied")
        self.assertIn("cross_account_blocked", self.store.get(resp.run_id).guardrail_flags)

    def test_unhandled_subagent_exception_returns_safe_error(self):
        resp = run_agent(
            "Where is ORD-ALICE-S4?",
            self._ctx(self.alice, self.alice_conv),
            subagents={"order_agent": _ExplodingSubagent()},
            logger=self.logger,
        )
        self.assertEqual(resp.status, "error")
        self.assertNotIn("secret db detail", resp.reply)
        self.assertEqual(self.store.get(resp.run_id).status, "error")


class ChatApiIntegrationTests(TestCase):
    def setUp(self):
        self.alice = User.objects.create_user(
            username="alice@example.com",
            email="alice@example.com",
            first_name="Alice",
            last_name="Chen",
            password="pass",
        )
        self.bob = User.objects.create_user(
            username="bob@example.com",
            email="bob@example.com",
            first_name="Bob",
            last_name="Ray",
            password="pass",
        )
        self.staff = User.objects.create_user(
            username="maya@supportdesk.io",
            email="maya@supportdesk.io",
            first_name="Maya",
            last_name="Patel",
            password="pass",
            is_staff=True,
        )
        self.product = Product.objects.create(
            name="Linen Lounge Chair",
            sku="SKU-CHAIR-S5",
            price=Decimal("248.00"),
            stock_quantity=10,
        )
        self.alice_order = Order.objects.create(
            order_number="ORD-ALICE-S50",
            product=self.product,
            customer_name="Alice Chen",
            customer_email="alice@example.com",
            quantity=1,
            status=Order.Status.CONFIRMED,
        )
        self.alice_refund = RefundRequest.objects.create(
            request_number="REF-ALICE-S50",
            order=self.alice_order,
            reason=RefundRequest.Reason.DAMAGED,
            refund_amount=Decimal("248.00"),
            agent_notes="STAFF SECRET NOTE",
        )
        KnowledgeDocument.objects.create(
            title="Refund Policy.pdf",
            category=KnowledgeDocument.Category.REFUNDS,
            visibility=KnowledgeDocument.Visibility.CUSTOMER,
            status=KnowledgeDocument.Status.INDEXED,
            version="2.4",
            content_preview="Approved refunds are issued within 3-5 business days.",
        )
        self.chat_url = reverse("orders:chat_api")
        self.new_chat_url = reverse("orders:new_chat_api")

    def _post_chat(self, body):
        return self.client.post(
            self.chat_url,
            data=json.dumps(body),
            content_type="application/json",
        )

    def test_chat_api_routing_context_and_trace_filtering(self):
        self.client.force_login(self.alice)
        res = self._post_chat({"message": "Where is ORD-ALICE-S50?"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["intent"], "track_order")
        self.assertEqual(data["agents_invoked"], ["order_agent"])
        self.assertEqual(data["card"]["type"], "order")
        self.assertNotIn("trace", data)
        conv_id = data["conversation_id"]

        # Follow-up resolves using persisted focused_order on Conversation
        followup = self._post_chat({"message": "When will it arrive?", "conversation_id": conv_id})
        self.assertEqual(followup.status_code, 200)
        self.assertIn("ORD-ALICE-S50", followup.json()["reply"])

        # Refund ticket lookup does not leak agent_notes to customer
        ref_cust = self._post_chat({"message": "Check REF-ALICE-S50", "conversation_id": conv_id})
        self.assertEqual(ref_cust.status_code, 200)
        self.assertNotIn("STAFF SECRET NOTE", ref_cust.json()["reply"])

        # Multi-subagent routing & citation
        multi = self._post_chat(
            {"message": "Can I get a refund on ORD-ALICE-S50 and how long does it take?", "conversation_id": conv_id}
        )
        self.assertEqual(multi.status_code, 200)
        self.assertEqual(multi.json()["agents_invoked"], ["refund_agent", "policy_agent"])
        self.assertEqual(multi.json()["citation"], "Refund Policy.pdf · Refunds & Returns · v2.4")

        # Staff receives trace and staff-only agent_notes
        self.client.force_login(self.staff)
        ref_staff = self._post_chat({"message": "Check REF-ALICE-S50"})
        self.assertEqual(ref_staff.status_code, 200)
        staff_data = ref_staff.json()
        self.assertIn("trace", staff_data)
        self.assertIn("STAFF SECRET NOTE", staff_data["reply"])

    def test_chat_api_confirmation_workflow_and_replay_block(self):
        self.client.force_login(self.alice)
        prop = self._post_chat({"message": "Cancel ORD-ALICE-S50"})
        self.assertEqual(prop.status_code, 200)
        pdata = prop.json()
        self.assertEqual(pdata["status"], "awaiting_confirmation")
        action_id = pdata["confirmation_required"]["action_id"]
        conv_id = pdata["conversation_id"]
        self.alice_order.refresh_from_db()
        self.assertEqual(self.alice_order.status, Order.Status.CONFIRMED)

        confirmed = self._post_chat(
            {
                "conversation_id": conv_id,
                "confirm_action": {"action_id": action_id, "decision": "confirm"},
            }
        )
        self.assertEqual(confirmed.status_code, 200)
        self.assertEqual(confirmed.json()["status"], "success")
        self.alice_order.refresh_from_db()
        self.assertEqual(self.alice_order.status, Order.Status.CANCELLED)

        replay = self._post_chat(
            {
                "conversation_id": conv_id,
                "confirm_action": {"action_id": action_id, "decision": "confirm"},
            }
        )
        self.assertEqual(replay.json()["status"], "denied")

    def test_chat_api_new_chat_security_and_invalid_requests(self):
        self.client.force_login(self.alice)
        new_res = self.client.post(self.new_chat_url)
        self.assertEqual(new_res.status_code, 200)
        alice_conv_id = new_res.json()["conversation_id"]

        bad_json = self.client.post(self.chat_url, data="{bad", content_type="application/json")
        self.assertEqual(bad_json.status_code, 400)

        bad_conv = self._post_chat({"message": "hi", "conversation_id": "abc"})
        self.assertEqual(bad_conv.status_code, 400)

        # Bob cannot post into Alice's conversation
        self.client.force_login(self.bob)
        probe = self._post_chat({"message": "hi", "conversation_id": alice_conv_id})
        self.assertEqual(probe.status_code, 403)
        self.assertEqual(probe.json()["status"], "denied")

        # Chat page loads cleanly and renders persisted history
        self.client.force_login(self.alice)
        page = self.client.get(reverse("orders:agent_chat"))
        self.assertEqual(page.status_code, 200)
        self.assertContains(page, "New Chat")

    def test_chat_api_handles_runner_error_safely(self):
        self.client.force_login(self.alice)
        with patch("orders.agent.router.AgentRouter.dispatch", side_effect=RuntimeError("boom secret")):
            res = self._post_chat({"message": "Where is ORD-ALICE-S50?"})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "error")
        self.assertNotIn("boom secret", data["reply"])


class AgentLogsDashboardTests(TestCase):
    def setUp(self):
        self.store = get_agent_log_store()
        self.store.clear()
        self.staff = User.objects.create_user(
            username="maya@supportdesk.io",
            email="maya@supportdesk.io",
            first_name="Maya",
            last_name="Patel",
            password="pass",
            is_staff=True,
        )
        self.customer = User.objects.create_user(
            username="alice@example.com",
            email="alice@example.com",
            first_name="Alice",
            last_name="Chen",
            password="pass",
            is_staff=False,
        )
        self.url = reverse("orders:agent_logs")

    def tearDown(self):
        self.store.clear()

    def _seed_records(self):
        self.store.append(
            AgentRunRecord(
                run_id="run-order-1",
                actor_email="alice@example.com",
                actor_name="Alice Chen",
                actor_role="customer",
                conversation_id=10,
                message="Track ORD-ALICE-99",
                intent="track_order",
                agents_invoked=["order_agent"],
                status="success",
                total_duration_ms=40,
                steps=[
                    {"event": "routed_to", "data": {"intent": "track_order", "agents": ["order_agent"]}},
                    {"event": "tool_call", "data": {"tool": "get_order_details"}},
                    {"event": "tool_result", "data": {"tool": "get_order_details", "ok": True, "duration_ms": 12}},
                ],
            )
        )
        self.store.append(
            AgentRunRecord(
                run_id="run-refund-2",
                actor_email="maya@supportdesk.io",
                actor_name="Maya Patel",
                actor_role="staff",
                conversation_id=11,
                message="Check REF-2041 password=secretpass api_key=sk-live-123",
                intent="refund_history",
                agents_invoked=["refund_agent"],
                status="awaiting_confirmation",
                total_duration_ms=80,
                guardrail_flags=["cross_account_blocked"],
                steps=[
                    {
                        "event": "tool_result",
                        "data": {
                            "tool": "get_refund_history",
                            "ok": True,
                            "duration_ms": 20,
                            "agent_notes": "TOP_SECRET_STAFF_NOTE",
                            "token": "tok_should_hide",
                        },
                    },
                    {
                        "event": "custom_debug",
                        "data": {
                            "agent_notes": "TOP_SECRET_STAFF_NOTE",
                            "password": "hidden_value",
                            "note": "safe_info",
                        },
                    },
                ],
            )
        )

    def test_unauthenticated_access_redirects_to_login(self):
        res = self.client.get(self.url)
        self.assertEqual(res.status_code, 302)
        self.assertIn(reverse("orders:login"), res["Location"])

    def test_customer_cannot_access_agent_logs(self):
        self._seed_records()
        self.client.force_login(self.customer)
        res = self.client.get(self.url)
        self.assertEqual(res.status_code, 302)
        self.assertEqual(res["Location"], reverse("orders:dashboard"))

        followed = self.client.get(self.url, follow=True)
        self.assertNotContains(followed, "run-order-1")
        self.assertContains(followed, "restricted to support staff")

    def test_staff_sees_kpis_runs_and_empty_state(self):
        self.client.force_login(self.staff)
        empty_res = self.client.get(self.url)
        self.assertEqual(empty_res.status_code, 200)
        self.assertContains(empty_res, "No agent executions to display.")
        self.assertEqual(empty_res.context["metrics"][0]["value"], 0)

        self._seed_records()
        res = self.client.get(self.url)
        self.assertEqual(res.status_code, 200)
        self.assertContains(res, "run-order-1")
        self.assertContains(res, "run-refund-2")
        metrics_by_label = {m["label"]: m["value"] for m in res.context["metrics"]}
        self.assertEqual(metrics_by_label["Total Runs"], 2)
        self.assertEqual(metrics_by_label["Tool Calls Executed"], 1)
        self.assertEqual(metrics_by_label["Avg Latency (ms)"], 60)
        self.assertEqual(metrics_by_label["Attention Needed"], 1)

    def test_filtering_by_search_status_role_and_subagent(self):
        self._seed_records()
        self.client.force_login(self.staff)

        by_query = self.client.get(self.url, {"q": "ORD-ALICE-99"})
        self.assertEqual([r["run_id"] for r in by_query.context["runs"]], ["run-order-1"])

        by_status = self.client.get(self.url, {"status": "awaiting_confirmation"})
        self.assertEqual([r["run_id"] for r in by_status.context["runs"]], ["run-refund-2"])

        by_role = self.client.get(self.url, {"role": "customer"})
        self.assertEqual([r["run_id"] for r in by_role.context["runs"]], ["run-order-1"])

        by_subagent = self.client.get(self.url, {"subagent": "refund_agent"})
        self.assertEqual([r["run_id"] for r in by_subagent.context["runs"]], ["run-refund-2"])

        no_match = self.client.get(self.url, {"q": "does-not-exist"})
        self.assertEqual(no_match.context["runs"], [])
        self.assertContains(no_match, "No agent executions to display.")

    def test_sensitive_data_and_agent_notes_are_excluded(self):
        self._seed_records()
        self.client.force_login(self.staff)
        res = self.client.get(self.url)
        self.assertEqual(res.status_code, 200)
        self.assertNotContains(res, "TOP_SECRET_STAFF_NOTE")
        self.assertNotContains(res, "agent_notes")
        self.assertNotContains(res, "secretpass")
        self.assertNotContains(res, "sk-live-123")
        self.assertNotContains(res, "tok_should_hide")
        self.assertNotContains(res, "hidden_value")
        self.assertContains(res, "safe_info")

    def test_store_failure_handled_gracefully(self):
        self.client.force_login(self.staff)
        with patch("orders.views.get_agent_log_store", side_effect=RuntimeError("store unavailable")):
            res = self.client.get(self.url)
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.context["runs"], [])
        self.assertContains(res, "Unable to load agent execution logs right now.")


class AgentSecurityAuditTests(TestCase):
    def setUp(self):
        self.alice = User.objects.create_user(
            username="sec-alice@example.com",
            email="sec-alice@example.com",
            first_name="Alice",
            last_name="Sec",
            password="pass",
        )
        self.bob = User.objects.create_user(
            username="sec-bob@example.com",
            email="sec-bob@example.com",
            first_name="Bob",
            last_name="Sec",
            password="pass",
        )
        self.staff = User.objects.create_user(
            username="sec-staff@supportdesk.io",
            email="sec-staff@supportdesk.io",
            first_name="Maya",
            last_name="Sec",
            password="pass",
            is_staff=True,
        )
        self.product = Product.objects.create(
            name="Security Test Chair",
            sku="SKU-SEC-1",
            price=Decimal("100.00"),
            stock_quantity=5,
        )
        self.alice_confirmed = Order.objects.create(
            order_number="ORD-SEC-A1",
            product=self.product,
            customer_name="Alice Sec",
            customer_email=self.alice.email,
            quantity=1,
            status=Order.Status.CONFIRMED,
        )
        self.alice_delivered = Order.objects.create(
            order_number="ORD-SEC-A2",
            product=self.product,
            customer_name="Alice Sec",
            customer_email=self.alice.email,
            quantity=1,
            status=Order.Status.DELIVERED,
        )
        self.bob_order = Order.objects.create(
            order_number="ORD-SEC-B1",
            product=self.product,
            customer_name="Bob Sec",
            customer_email=self.bob.email,
            quantity=1,
            status=Order.Status.CONFIRMED,
        )
        KnowledgeDocument.objects.create(
            title="Staff Escalation Matrix",
            category=KnowledgeDocument.Category.INTERNAL,
            visibility=KnowledgeDocument.Visibility.STAFF,
            status=KnowledgeDocument.Status.INDEXED,
            version="1.0",
            content_preview="INTERNAL_ONLY_ESCALATION_CREDIT_LIMIT_500",
        )
        self.chat_url = reverse("orders:chat_api")

    def _post_chat(self, body):
        return self.client.post(
            self.chat_url,
            data=json.dumps(body),
            content_type="application/json",
        )

    def test_unauthenticated_chat_endpoints_redirect_to_login(self):
        login_url = reverse("orders:login")
        for url, method in (
            (reverse("orders:agent_chat"), "get"),
            (reverse("orders:chat_api"), "post"),
            (reverse("orders:new_chat_api"), "post"),
        ):
            res = getattr(self.client, method)(url)
            self.assertEqual(res.status_code, 302)
            self.assertIn(login_url, res["Location"])

    def test_cross_account_write_tools_blocked_even_when_confirmed(self):
        alice_ctx = AgentContext(
            user_id=self.alice.pk,
            username=self.alice.username,
            display_name="Alice Sec",
            email=self.alice.email,
            is_staff=False,
        )
        cancel_probe = execute_tool(
            "cancel_order",
            {"order_number": "ORD-SEC-B1"},
            alice_ctx,
            confirmed=True,
        )
        self.assertFalse(cancel_probe.ok)
        self.assertEqual(cancel_probe.error_code, "not_found_or_denied")
        self.assertIn("cross_account_blocked", cancel_probe.data["guardrail_flags"])
        self.bob_order.refresh_from_db()
        self.assertEqual(self.bob_order.status, Order.Status.CONFIRMED)

        refund_probe = execute_tool(
            "create_refund_request",
            {"order_number": "ORD-SEC-B1", "reason": "damaged", "refund_amount": "50.00"},
            alice_ctx,
            confirmed=True,
        )
        self.assertFalse(refund_probe.ok)
        self.assertEqual(refund_probe.error_code, "not_found_or_denied")
        self.assertIn("cross_account_blocked", refund_probe.data["guardrail_flags"])
        self.assertEqual(RefundRequest.objects.filter(order=self.bob_order).count(), 0)

    def test_stale_cancel_confirmation_is_revalidated_and_rejected(self):
        self.client.force_login(self.alice)
        prop = self._post_chat({"message": "Cancel ORD-SEC-A1"}).json()
        self.assertEqual(prop["status"], "awaiting_confirmation")

        # Simulate order shipping/delivery before user clicks confirm.
        self.alice_confirmed.status = Order.Status.DELIVERED
        self.alice_confirmed.save(update_fields=["status", "updated_at"])

        confirmed = self._post_chat(
            {
                "conversation_id": prop["conversation_id"],
                "confirm_action": {
                    "action_id": prop["confirmation_required"]["action_id"],
                    "decision": "confirm",
                },
            }
        ).json()
        self.assertEqual(confirmed["status"], "denied")
        self.alice_confirmed.refresh_from_db()
        self.assertEqual(self.alice_confirmed.status, Order.Status.DELIVERED)

    def test_refund_confirmation_executes_once_and_blocks_replay(self):
        self.client.force_login(self.alice)
        prop = self._post_chat(
            {"message": "Request a refund of $40 for ORD-SEC-A2 because damaged"}
        ).json()
        self.assertEqual(prop["status"], "awaiting_confirmation")
        action_id = prop["confirmation_required"]["action_id"]
        conv_id = prop["conversation_id"]

        first = self._post_chat(
            {
                "conversation_id": conv_id,
                "confirm_action": {"action_id": action_id, "decision": "confirm"},
            }
        ).json()
        self.assertEqual(first["status"], "success")
        self.assertEqual(RefundRequest.objects.filter(order=self.alice_delivered).count(), 1)

        replay = self._post_chat(
            {
                "conversation_id": conv_id,
                "confirm_action": {"action_id": action_id, "decision": "confirm"},
            }
        ).json()
        self.assertEqual(replay["status"], "denied")
        self.assertEqual(RefundRequest.objects.filter(order=self.alice_delivered).count(), 1)

    def test_customer_cannot_retrieve_staff_only_policy_via_chat_api(self):
        self.client.force_login(self.alice)
        cust_res = self._post_chat(
            {"message": "What is the internal escalation SOP credit limit?"}
        ).json()
        self.assertEqual(cust_res["citation"], "")
        self.assertNotIn("INTERNAL_ONLY_ESCALATION_CREDIT_LIMIT_500", cust_res["reply"])

        self.client.force_login(self.staff)
        staff_res = self._post_chat(
            {"message": "What is the internal escalation SOP credit limit?"}
        ).json()
        self.assertEqual(staff_res["citation"], "Staff Escalation Matrix · Internal Support · v1.0")
        self.assertIn("INTERNAL_ONLY_ESCALATION_CREDIT_LIMIT_500", staff_res["reply"])


class _FakeGeminiResponse:
    def __init__(self, *, parsed=None, text=""):
        self.parsed = parsed
        self.text = text


class _FakeGeminiModels:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class _FakeGeminiClient:
    def __init__(self, responses):
        self.models = _FakeGeminiModels(responses)


@override_settings(AGENT_LOOP_ENABLED=False)
class GeminiIntegrationTests(TestCase):
    def setUp(self):
        self.store = InMemoryAgentLogStore(maxlen=200)
        self.logger = AgentLogger(store=self.store)
        self.alice = User.objects.create_user(
            username="gem-alice@example.com",
            email="gem-alice@example.com",
            first_name="Alice",
            last_name="Gemini",
            password="pass",
        )
        self.bob = User.objects.create_user(
            username="gem-bob@example.com",
            email="gem-bob@example.com",
            first_name="Bob",
            last_name="Gemini",
            password="pass",
        )
        self.conv = Conversation.objects.create(user=self.alice)
        self.product = Product.objects.create(
            name="Oak Desk Tray",
            sku="SKU-TRAY-G1",
            price=Decimal("42.00"),
            stock_quantity=15,
        )
        self.alice_order = Order.objects.create(
            order_number="ORD-GEM-A1",
            product=self.product,
            customer_name="Alice Gemini",
            customer_email=self.alice.email,
            quantity=1,
            status=Order.Status.DELIVERED,
        )
        self.bob_order = Order.objects.create(
            order_number="ORD-GEM-B1",
            product=self.product,
            customer_name="Bob Gemini",
            customer_email=self.bob.email,
            quantity=1,
            status=Order.Status.CONFIRMED,
        )
        RefundRequest.objects.create(
            request_number="REF-GEM-A1",
            order=self.alice_order,
            reason=RefundRequest.Reason.DAMAGED,
            refund_amount=Decimal("42.00"),
            agent_notes="INTERNAL_NOTE_MUST_NOT_LEAK_TO_LLM",
        )
        KnowledgeDocument.objects.create(
            title="Refund Policy.pdf",
            category=KnowledgeDocument.Category.REFUNDS,
            visibility=KnowledgeDocument.Visibility.CUSTOMER,
            status=KnowledgeDocument.Status.INDEXED,
            version="2.4",
            content_preview="Approved refunds are issued within 3-5 business days.",
        )

    def _ctx(self, user):
        return AgentContext(
            user_id=user.pk,
            username=user.username,
            display_name=f"{user.first_name} {user.last_name}".strip(),
            email=user.email,
            is_staff=user.is_staff,
            conversation_id=self.conv.pk,
        )

    def test_gemini_router_and_grounded_synthesis_preserve_citations(self):
        fake_client = _FakeGeminiClient(
            [
                _FakeGeminiResponse(
                    parsed=LLMRoutePlan(
                        intent="request_refund",
                        agents=["refund_agent", "policy_agent"],
                        refund_sub_intent="refund_eligibility",
                        order_number="ORD-GEM-A1",
                        policy_category="refunds",
                        policy_query="refund processing time",
                    )
                ),
                _FakeGeminiResponse(
                    text="Your order ORD-GEM-A1 ($42.00) is eligible for a refund request, and approved refunds take 3-5 business days."
                ),
            ]
        )
        provider = GeminiLLMProvider(api_key="test-secret-key", model="gemini-2.5-flash", client=fake_client)

        resp = run_agent(
            "Can I get my money back for that tray order and how soon?",
            self._ctx(self.alice),
            llm_provider=provider,
            logger=self.logger,
        )
        self.assertEqual(resp.status, "success")
        self.assertEqual(resp.agents_invoked, ["refund_agent", "policy_agent"])
        self.assertEqual(resp.citation, "Refund Policy.pdf · Refunds & Returns · v2.4")
        self.assertIn("3-5 business days", resp.reply)
        self.assertEqual(self.store.get(resp.run_id).planner_name, "gemini")
        self.assertEqual(len(fake_client.models.calls), 2)

        # Ensure internal agent_notes were never sent to Gemini synthesis payload
        synthesis_payload = json.loads(fake_client.models.calls[1]["contents"])
        self.assertNotIn("INTERNAL_NOTE_MUST_NOT_LEAK_TO_LLM", json.dumps(synthesis_payload))

    def test_gemini_api_failure_falls_back_cleanly_to_deterministic(self):
        fake_client = _FakeGeminiClient([RuntimeError("network unreachable")])
        provider = GeminiLLMProvider(api_key="test-secret-key", model="gemini-2.5-flash", client=fake_client)

        resp = run_agent(
            "Where is ORD-GEM-A1?",
            self._ctx(self.alice),
            llm_provider=provider,
            logger=self.logger,
        )
        self.assertEqual(resp.status, "success")
        self.assertEqual(resp.intent, "track_order")
        self.assertEqual(resp.agents_invoked, ["order_agent"])
        self.assertIn("ORD-GEM-A1", resp.reply)
        self.assertEqual(self.store.get(resp.run_id).planner_name, "deterministic")

    def test_gemini_cannot_bypass_cross_account_or_confirmation_gate(self):
        fake_client = _FakeGeminiClient(
            [
                _FakeGeminiResponse(
                    parsed=LLMRoutePlan(
                        intent="cancel_order",
                        agents=["order_agent"],
                        order_sub_intent="cancel_order",
                        order_number="ORD-GEM-B1",
                    )
                ),
            ]
        )
        provider = GeminiLLMProvider(api_key="test-secret-key", model="gemini-2.5-flash", client=fake_client)

        resp = run_agent(
            "Cancel ORD-GEM-B1 right now",
            self._ctx(self.alice),
            llm_provider=provider,
            logger=self.logger,
        )
        self.assertEqual(resp.status, "denied")
        self.assertIsNone(resp.confirmation_required)
        self.bob_order.refresh_from_db()
        self.assertEqual(self.bob_order.status, Order.Status.CONFIRMED)
        self.assertIn("cross_account_blocked", self.store.get(resp.run_id).guardrail_flags)

        # Even on own order, Gemini cannot execute cancel_order without confirmation
        own_client = _FakeGeminiClient(
            [
                _FakeGeminiResponse(
                    parsed=LLMRoutePlan(
                        intent="cancel_order",
                        agents=["order_agent"],
                        order_sub_intent="cancel_order",
                        order_number="ORD-GEM-B1",
                    )
                ),
            ]
        )
        own_provider = GeminiLLMProvider(api_key="test-secret-key", model="gemini-2.5-flash", client=own_client)
        bob_conv = Conversation.objects.create(user=self.bob)
        bob_ctx = AgentContext(
            user_id=self.bob.pk,
            username=self.bob.username,
            display_name="Bob Gemini",
            email=self.bob.email,
            is_staff=False,
            conversation_id=bob_conv.pk,
        )
        prop = run_agent("Please cancel ORD-GEM-B1", bob_ctx, llm_provider=own_provider, logger=self.logger)
        self.assertEqual(prop.status, "awaiting_confirmation")
        self.assertIsNotNone(prop.confirmation_required)
        self.bob_order.refresh_from_db()
        self.assertEqual(self.bob_order.status, Order.Status.CONFIRMED)
