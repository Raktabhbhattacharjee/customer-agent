import json
from decimal import Decimal

from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

from .agent import get_agent_log_store
from .models import Conversation, KnowledgeDocument, Message, Order, Product, RefundRequest


class AgentWorkflowTests(TestCase):
    def setUp(self):
        self.user = get_user_model().objects.create_user(
            username='workflow@example.com', email='workflow@example.com', password='test-pass'
        )
        self.product = Product.objects.create(
            name='Desk Lamp', sku='SKU-LAMP-W1', price=Decimal('80.00'), stock_quantity=8
        )
        self.order = Order.objects.create(
            order_number='ORD-WORKFLOW-1', product=self.product,
            customer_name='Workflow User', customer_email=self.user.email,
            status=Order.Status.CONFIRMED,
        )
        self.delivered = Order.objects.create(
            order_number='ORD-WORKFLOW-2', product=self.product,
            customer_name='Workflow User', customer_email=self.user.email,
            status=Order.Status.DELIVERED,
        )
        history_order = Order.objects.create(
            order_number='ORD-WORKFLOW-3', product=self.product,
            customer_name='Workflow User', customer_email=self.user.email,
            status=Order.Status.DELIVERED,
        )
        self.refund = RefundRequest.objects.create(
            request_number='REF-WORKFLOW-1', order=history_order,
            reason=RefundRequest.Reason.DAMAGED, refund_amount=Decimal('20.00'),
        )
        KnowledgeDocument.objects.create(
            title='Refund Policy', category=KnowledgeDocument.Category.REFUNDS,
            visibility=KnowledgeDocument.Visibility.CUSTOMER,
            status=KnowledgeDocument.Status.INDEXED, version='1.0',
            content_preview='Approved refunds take five business days.',
        )
        self.client.force_login(self.user)

    def chat(self, **payload):
        response = self.client.post(reverse('orders:chat_api'), json.dumps(payload), content_type='application/json')
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_order_and_cancellation_workflow(self):
        tracking = self.chat(message='Track ORD-WORKFLOW-1')
        self.assertEqual(tracking['card']['order_number'], self.order.order_number)
        conversation_id = tracking['conversation_id']
        followup = self.chat(message='When will it arrive?', conversation_id=conversation_id)
        self.assertIn(self.order.order_number, followup['reply'])
        account = self.chat(message='Show my account', conversation_id=conversation_id)
        self.assertEqual(account['card']['type'], 'account')
        product = self.chat(message='Check stock of SKU-LAMP-W1', conversation_id=conversation_id)
        self.assertIn('Desk Lamp', product['reply'])
        proposal = self.chat(message='Cancel ORD-WORKFLOW-1', conversation_id=conversation_id)
        self.assertEqual(proposal['status'], 'awaiting_confirmation')
        self.order.refresh_from_db()
        self.assertEqual(self.order.status, Order.Status.CONFIRMED)
        result = self.chat(conversation_id=conversation_id, confirm_action={
            'action_id': proposal['confirmation_required']['action_id'], 'decision': 'confirm'
        })
        self.assertEqual(result['status'], 'success')
        self.order.refresh_from_db()
        self.assertEqual(self.order.status, Order.Status.CANCELLED)
        conversation = Conversation.objects.get(pk=conversation_id)
        self.assertTrue(conversation.messages.filter(role=Message.Role.ASSISTANT).exists())
        self.assertIsNotNone(get_agent_log_store().get(result['run_id']))

    def test_refund_and_policy_workflow(self):
        history = self.chat(message='Check REF-WORKFLOW-1')
        self.assertIn(self.refund.request_number, history['reply'])
        conversation_id = history['conversation_id']
        eligibility = self.chat(message='Is ORD-WORKFLOW-2 eligible for a refund?', conversation_id=conversation_id)
        self.assertIn('80.00', eligibility['reply'])
        invalid = self.chat(message='Request a refund of $100 for ORD-WORKFLOW-2', conversation_id=conversation_id)
        self.assertIsNone(invalid['confirmation_required'])
        negative = self.chat(message='Request a refund of $-5 for ORD-WORKFLOW-2', conversation_id=conversation_id)
        self.assertIsNone(negative['confirmation_required'])
        proposal = self.chat(message='Request a refund of $40 for ORD-WORKFLOW-2 because damaged', conversation_id=conversation_id)
        self.assertEqual(proposal['status'], 'awaiting_confirmation')
        result = self.chat(conversation_id=conversation_id, confirm_action={
            'action_id': proposal['confirmation_required']['action_id'], 'decision': 'confirm'
        })
        self.assertEqual(result['status'], 'success')
        self.assertTrue(RefundRequest.objects.filter(order=self.delivered, refund_amount=Decimal('40.00')).exists())
        policy = self.chat(message='What is the refund policy?', conversation_id=conversation_id)
        self.assertIn('Refund Policy', policy['citation'])
        missing = self.chat(message='What is the warranty policy?', conversation_id=conversation_id)
        self.assertEqual(missing['citation'], '')
        self.assertIn("couldn't find", missing['reply'].lower())

    def test_existing_workspace_crud(self):
        self.user.is_staff = True
        self.user.save(update_fields=['is_staff'])
        self.client.post(reverse('orders:product_create'), {
            'name': 'Floor Lamp', 'sku': 'SKU-FLOOR-W1', 'price': '120.00', 'stock_quantity': '4'
        })
        product = Product.objects.get(sku='SKU-FLOOR-W1')
        self.client.post(reverse('orders:product_update', args=[product.pk]), {'stock_quantity': '6'})
        product.refresh_from_db()
        self.assertEqual(product.stock_quantity, 6)
        self.client.post(reverse('orders:order_create'), {
            'product': product.pk, 'quantity': '2', 'customer_name': 'Workflow User',
            'customer_email': self.user.email, 'status': Order.Status.CONFIRMED,
        })
        order = Order.objects.get(product=product)
        self.assertEqual(order.total_amount, Decimal('240.00'))
        self.client.post(reverse('orders:order_update_status', args=[order.order_number]), {
            'status': Order.Status.DELIVERED,
        })
        order.refresh_from_db()
        self.assertEqual(order.status, Order.Status.DELIVERED)
        self.client.post(reverse('orders:refund_create'), {
            'order': order.pk, 'reason': RefundRequest.Reason.DAMAGED, 'refund_amount': '30.00',
        })
        refund = RefundRequest.objects.get(order=order)
        self.client.post(reverse('orders:refund_update', args=[refund.request_number]), {
            'status': RefundRequest.Status.APPROVED,
        })
        refund.refresh_from_db()
        self.assertEqual(refund.status, RefundRequest.Status.APPROVED)
