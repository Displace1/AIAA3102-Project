"""A locked model must not be reported as a result if it cannot beat guessing.

Why this exists
---------------
try_6 measured an LLM zero-shot classifier at 0.4811 on a task whose majority
class is 0.5030. It scored below "always predict the commonest class". Nothing
in the pipeline noticed: the model would have locked, exported and been written
down as a result.

The check added here does not block the lock, for a deliberate reason: a run
that produced something usable must still submit, and the assignment scores
valid partial results. What changes is that the number is labelled.

The distinction the tests care about most is "passed the check" versus "was
never checked". A silent pass and a skipped check look identical in a boolean,
which is how a guard quietly stops guarding.
"""
import unittest

from adapters.base import ExperimentResult
from superagent.controller import _majority_baseline_check


def result(accuracy, baseline):
    return ExperimentResult(
        experiment_id="exp_001",
        model_name="m",
        status="success",
        validation_accuracy=accuracy,
        training_time_seconds=1.0,
        artifact_path=None,
        majority_class_accuracy=baseline,
    )


class MajorityBaselineCheckTest(unittest.TestCase):
    def test_a_model_above_the_baseline_passes(self):
        report = _majority_baseline_check(result(0.720, 0.503))
        self.assertTrue(report["checked"])
        self.assertFalse(report["below_baseline"])
        self.assertAlmostEqual(report["margin_pp"], 21.7, places=1)

    def test_the_recorded_try_6_failure_is_flagged(self):
        """0.4811 against a 0.5030 majority class: the case that motivated this."""
        report = _majority_baseline_check(result(0.4811, 0.5030))
        self.assertTrue(report["checked"])
        self.assertTrue(report["below_baseline"])
        self.assertLess(report["margin_pp"], 0)

    def test_a_tie_counts_as_below(self):
        """Reproducing the class prior is not learning, so a tie is not a pass."""
        report = _majority_baseline_check(result(0.503, 0.503))
        self.assertTrue(report["below_baseline"])
        self.assertEqual(report["margin_pp"], 0.0)

    def test_a_missing_baseline_is_reported_as_unchecked_not_as_passed(self):
        report = _majority_baseline_check(result(0.720, None))
        self.assertFalse(report["checked"])
        self.assertIsNone(report["below_baseline"])
        self.assertIn("not recorded", report["reason"])

    def test_a_missing_accuracy_is_also_unchecked(self):
        report = _majority_baseline_check(result(None, 0.5))
        self.assertFalse(report["checked"])
        self.assertIsNone(report["below_baseline"])

    def test_the_report_is_json_safe(self):
        import json
        report = _majority_baseline_check(result(0.72, 0.503))
        json.dumps(report)  # must not raise

    def test_it_does_not_mutate_the_result(self):
        original = result(0.72, 0.503)
        _majority_baseline_check(original)
        self.assertEqual(original.validation_accuracy, 0.72)
        self.assertEqual(original.majority_class_accuracy, 0.503)

    def test_a_perfect_score_on_a_balanced_task_passes(self):
        report = _majority_baseline_check(result(1.0, 0.5))
        self.assertTrue(report["checked"])
        self.assertFalse(report["below_baseline"])

    def test_float_precision_does_not_create_a_false_pass(self):
        """0.7000 against 0.7000 must be a tie, not a win by rounding."""
        report = _majority_baseline_check(result(0.7, 0.7))
        self.assertTrue(report["below_baseline"])


if __name__ == "__main__":
    unittest.main()
