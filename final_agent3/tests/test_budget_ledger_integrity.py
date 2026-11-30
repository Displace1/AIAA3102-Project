"""Spent money must be recorded even when it exceeds the budget.

The defect this guards against
------------------------------
`record_successful_call` used to raise BudgetExceededError *before* appending to
the ledger. But it runs after the API call has already returned, so the tokens
were already paid for. The exception meant:

  * the money was spent
  * the ledger had no entry for it
  * every later `spent_rmb()` under-reported actual spend

The bug is small per call (about RMB 0.0002) but systematic: any run that
overshoots silently loses the overshoot, and the course inspects these logs.

What is asserted here
---------------------
1. an over-budget call still writes its ledger line
2. the line is marked over_budget so the overshoot is findable
3. the exception is still raised, so no further calls are authorised
4. `spent_rmb()` afterwards includes the overshoot
5. a normal call does not change behaviour
"""
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from superagent.llm.budget_manager import (
    BudgetExceededError,
    BudgetManager,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRICING = PROJECT_ROOT / "configs" / "model_pricing.json"
MODEL = "DeepSeek-V4.1-Flash"


class OvershootRecordedTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.ledger = Path(self.temp.name) / "budget_ledger.jsonl"
        self.manager = BudgetManager(
            pricing_config_path=PRICING,
            ledger_path=self.ledger,
            model_name=MODEL,
        )

    def tearDown(self):
        self.temp.cleanup()

    def lines(self):
        if not self.ledger.exists():
            return []
        return [json.loads(line) for line in
                self.ledger.read_text(encoding="utf-8").splitlines()
                if line.strip()]

    def test_normal_call_is_recorded_and_returns(self):
        record = self.manager.record_successful_call(
            call_id="c1", purpose="exploration",
            input_tokens=100, output_tokens=10)
        self.assertEqual(len(self.lines()), 1)
        self.assertFalse(record["over_budget"])
        self.assertGreater(Decimal(record["total_cost_rmb"]), Decimal("0"))

    def test_overshoot_is_recorded_before_raising(self):
        """The regression: the ledger must contain the call that overshot."""
        # One enormous call that blows past the RMB 20 limit in a single go.
        with self.assertRaises(BudgetExceededError):
            self.manager.record_successful_call(
                call_id="big", purpose="exploration",
                input_tokens=50_000_000, output_tokens=1_000_000)

        lines = self.lines()
        self.assertEqual(len(lines), 1,
                         "the over-budget call must still be in the ledger")
        self.assertTrue(lines[0]["over_budget"])
        self.assertEqual(lines[0]["call_id"], "big")

    def test_spend_after_overshoot_includes_it(self):
        with self.assertRaises(BudgetExceededError):
            self.manager.record_successful_call(
                call_id="big", purpose="exploration",
                input_tokens=50_000_000, output_tokens=1_000_000)
        # spent_rmb reads the ledger, so it now reflects the real outflow.
        spent = self.manager.spent_rmb()
        self.assertGreater(spent, self.manager.hard_limit)
        self.assertGreater(spent, Decimal("50"))

    def test_remaining_goes_negative_after_overshoot(self):
        with self.assertRaises(BudgetExceededError):
            self.manager.record_successful_call(
                call_id="big", purpose="exploration",
                input_tokens=50_000_000, output_tokens=1_000_000)
        self.assertLess(self.manager.remaining_rmb(), Decimal("0"))

    def test_overshoot_does_not_authorise_further_calls(self):
        with self.assertRaises(BudgetExceededError):
            self.manager.record_successful_call(
                call_id="big", purpose="exploration",
                input_tokens=50_000_000, output_tokens=1_000_000)
        # After overshoot the next authorisation must be refused, because the
        # ledger now shows spend above the hard limit.
        with self.assertRaises(BudgetExceededError):
            self.manager.authorize_call(
                estimated_input_tokens=100,
                maximum_output_tokens=16,
                purpose="exploration")

    def test_ledger_survives_and_accumulates_across_instances(self):
        """A resumed run builds a new manager on the same ledger."""
        self.manager.record_successful_call(
            call_id="a", purpose="exploration",
            input_tokens=1000, output_tokens=100)
        first = self.manager.spent_rmb()

        second = BudgetManager(
            pricing_config_path=PRICING, ledger_path=self.ledger,
            model_name=MODEL)
        self.assertEqual(second.spent_rmb(), first,
                         "a new manager must read existing spend")

        second.record_successful_call(
            call_id="b", purpose="exploration",
            input_tokens=1000, output_tokens=100)
        self.assertGreater(second.spent_rmb(), first)
        self.assertEqual(len(self.lines()), 2)


if __name__ == "__main__":
    unittest.main()
