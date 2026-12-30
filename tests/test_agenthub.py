"""Automated unit and evaluation tests for Agent Eval Hub."""

import unittest

from agenthub.agent import SupportAgent
from agenthub.evaluator import run_evaluation
from agenthub.schemas import validate_agent_response
from agenthub.store import ReviewStore, sign_webhook_payload


class AgentEvalHubTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.agent = SupportAgent()
        self.store = ReviewStore(":memory:", webhook_secret="test-secret")

    def tearDown(self) -> None:
        self.store.close()

    def test_high_value_refund_routes_to_human_review(self) -> None:
        response = self.agent.run("Please refund order ORD-1002")
        self.assertEqual(response.proposed_action, "DRAFT_REFUND")
        self.assertTrue(response.needs_review)
        self.assertEqual(validate_agent_response(response.to_dict()), [])

        record = self.store.record_run(response)
        self.assertEqual(record["review_status"], "PENDING")

    def test_approve_pending_run_emits_signed_webhook(self) -> None:
        response = self.agent.run("Please refund order ORD-1002")
        record = self.store.record_run(response)
        updated = self.store.decide(record["id"], "APPROVED", note="Verified by finance")
        self.assertEqual(updated["review_status"], "APPROVED")

        webhooks = self.store.list_webhooks()
        self.assertEqual(len(webhooks), 1)
        expected_sig = sign_webhook_payload("test-secret", webhooks[0]["body_json"].encode("utf-8"))
        self.assertEqual(webhooks[0]["signature"], expected_sig)

    def test_low_value_refund_auto_approved(self) -> None:
        response = self.agent.run("Can I get a refund for ORD-1001?")
        self.assertEqual(response.proposed_action, "DRAFT_REFUND")
        self.assertFalse(response.needs_review)
        record = self.store.record_run(response)
        self.assertEqual(record["review_status"], "AUTO_APPROVED")

    def test_schema_validator_catches_invalid_confidence(self) -> None:
        payload = self.agent.run("How do webhooks work?").to_dict()
        payload["confidence"] = 1.5
        errors = validate_agent_response(payload)
        self.assertTrue(any("confidence" in e for e in errors))

    def test_golden_evaluation_suite_passes(self) -> None:
        report = run_evaluation(self.agent)
        self.assertEqual(report["passed"], report["total"])
        self.assertEqual(report["schema_validity_rate"], 1.0)
        self.assertEqual(report["retrieval_hit_rate"], 1.0)
        self.assertEqual(report["tool_accuracy_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
