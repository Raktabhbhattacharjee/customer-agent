from unittest.mock import patch

from django.test import SimpleTestCase

from .agent.log_dashboard import dashboard_data
from .agent.logger import InMemoryAgentLogStore
from .agent.types import AgentRunRecord


class LogDashboardPresentationTests(SimpleTestCase):
    def setUp(self):
        self.store = InMemoryAgentLogStore()
        self.store_patch = patch('orders.agent.log_dashboard.get_agent_log_store', return_value=self.store)
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)

    def test_empty_summary(self):
        data = dashboard_data()
        self.assertEqual(data['runs'], [])
        self.assertEqual(data['metrics'][0]['value'], 0)

    def test_summary_and_status(self):
        self.store.append(AgentRunRecord(
            run_id='run-1', status='error', total_duration_ms=24,
            agents_invoked=['order_agent'],
            steps=[{'event': 'tool_call', 'data': {'tool': 'get_order_details'}},
                   {'event': 'tool_result', 'data': {'tool': 'get_order_details',
                    'ok': False, 'duration_ms': 12, 'error_code': 'not_found'}}],
        ))
        data = dashboard_data(status='error')
        self.assertEqual([m['value'] for m in data['metrics']], [1, 1, '24.0 ms', 1])
        self.assertEqual(data['runs'][0]['status'], 'error')
        self.assertIn('not_found', data['runs'][0]['timeline'][1])
        self.assertEqual(dashboard_data(status='success')['runs'], [])

    def test_filter_choices_and_selection(self):
        self.store.append(AgentRunRecord(
            run_id='run-filter', actor_role='staff', agents_invoked=['policy_agent'],
            status='awaiting_confirmation',
        ))
        data = dashboard_data(status='awaiting_confirmation', role='staff', subagent='policy_agent')
        self.assertEqual(len(data['runs']), 1)
        self.assertEqual([f['selected'] for f in data['filters']],
                         ['awaiting_confirmation', 'staff', 'policy_agent'])
        self.assertIn({'value': 'policy_agent', 'label': 'Policy Agent'}, data['filters'][2]['options'])
