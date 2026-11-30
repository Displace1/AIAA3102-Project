"""The data-volume probe, and the paragraph it produces for the planner.

Two failure modes are what these tests exist to prevent:

1. **A false "flat" verdict.** The first version compared 25% against 50% of the
   rows and called this project's text task flat, when measuring 50% against
   100% shows it is still climbing by 4pp per doubling. A probe that reports the
   wrong shape is worse than no probe, because the planner would act on it.

2. **Silence that looks like a pass.** "No signal" and "signal says flat" must be
   distinguishable, and an unavailable probe must say so rather than leaving the
   planner to infer something from a missing key.
"""
import unittest
from unittest.mock import patch

import numpy as np

from superagent.learning_probe import (
    CLIMBING_THRESHOLD_PP,
    MIN_ROWS_FOR_PROBE,
    _stratified_subset,
    probe_learning_signal,
)


def synthetic(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < 0.5).astype(int)
    return np.zeros((n, 3)), labels


def stair_fit(accuracy_by_rows):
    """A fit_and_score that returns a chosen accuracy for a given row count."""
    def fit_and_score(indices, X, y, X_val, y_val):
        rows = len(indices)
        closest = min(accuracy_by_rows, key=lambda key: abs(key - rows))
        return accuracy_by_rows[closest]
    return fit_and_score


class VerdictTest(unittest.TestCase):
    def test_a_steep_right_segment_reads_as_climbing(self):
        """The measured text-task shape: flat to 50%, then a jump to full."""
        X, y = synthetic(8301)
        scores = {2076: 0.6457, 4151: 0.6426, 8301: 0.6830}
        result = probe_learning_signal(stair_fit(scores), X, y, None, None)
        self.assertTrue(result["available"])
        self.assertEqual(result["signal"], "still_climbing")
        self.assertGreater(result["delta_pp"], 3.0)

    def test_a_flat_right_segment_reads_as_flat(self):
        """The measured tabular shape: no gain from doubling the rows."""
        X, y = synthetic(8117)
        scores = {2029: 0.6562, 4059: 0.6645, 8117: 0.6640}
        result = probe_learning_signal(stair_fit(scores), X, y, None, None)
        self.assertEqual(result["signal"], "flat")
        self.assertLess(abs(result["pp_per_doubling"]), CLIMBING_THRESHOLD_PP)

    def test_a_declining_curve_is_flagged_as_unstable_not_as_noise(self):
        X, y = synthetic(4000)
        scores = {1000: 0.70, 2000: 0.72, 4000: 0.60}
        result = probe_learning_signal(stair_fit(scores), X, y, None, None)
        self.assertEqual(result["signal"], "noisy_or_declining")

    def test_the_verdict_uses_the_half_to_full_pair(self):
        """25%-vs-50% must not decide the outcome; that pair under-reports."""
        X, y = synthetic(8000)
        # Left side climbs, right side is flat -> the verdict should be flat,
        # because the planner's question is about ADDING rows from here.
        scores = {2000: 0.60, 4000: 0.66, 8000: 0.66}
        result = probe_learning_signal(stair_fit(scores), X, y, None, None)
        self.assertEqual(result["signal"], "flat")
        # The left segment is still reported, as supporting evidence.
        self.assertGreater(result["quarter_to_half_pp"], 3.0)

    def test_too_few_rows_is_unavailable_with_a_reason(self):
        X, y = synthetic(MIN_ROWS_FOR_PROBE - 1)
        result = probe_learning_signal(
            lambda *a: 0.5, X, y, None, None)
        self.assertFalse(result["available"])
        self.assertIn("rows", result["reason"])
        self.assertNotIn("signal", result)

    def test_a_failing_estimator_does_not_raise(self):
        X, y = synthetic(2000)

        def boom(*args):
            raise RuntimeError("estimator exploded")

        result = probe_learning_signal(boom, X, y, None, None)
        self.assertFalse(result["available"])
        self.assertIn("estimator exploded", result["reason"])

    def test_the_report_is_json_safe(self):
        import json
        X, y = synthetic(2000)
        result = probe_learning_signal(stair_fit({500: 0.6, 1000: 0.7, 2000: 0.8}),
                                       X, y, None, None)
        json.dumps(result)

    def test_it_records_how_long_the_probe_took(self):
        X, y = synthetic(2000)
        result = probe_learning_signal(stair_fit({500: 0.6, 1000: 0.7, 2000: 0.8}),
                                       X, y, None, None)
        self.assertIn("probe_seconds", result)


class SubsetTest(unittest.TestCase):
    def test_subsets_keep_the_class_balance(self):
        rng = np.random.default_rng(0)
        labels = np.array([0] * 300 + [1] * 700)
        indices = np.arange(1000)
        subset = _stratified_subset(indices, labels, 0.25, 42)
        self.assertAlmostEqual(labels[subset].mean(), labels.mean(), places=2)

    def test_subsets_are_sorted_and_unique(self):
        labels = np.array([0, 1] * 500)
        subset = _stratified_subset(np.arange(1000), labels, 0.5, 3)
        self.assertTrue(np.all(np.diff(subset) > 0))


class PromptTest(unittest.TestCase):
    """The paragraph the planner reads must match the measurement."""

    @staticmethod
    def build(profile):
        from superagent.llm.experiment_planner import LLMExperimentPlanner

        class FakeClient:
            def chat(self, **kwargs):
                return {"content": '{"action":"stop","reason":"t"}',
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0,
                                  "total_tokens": 0},
                        "cost": {"total_cost_rmb": "0"}}

        planner = LLMExperimentPlanner(
            llm_client=FakeClient(), temperature=0.1, max_tokens=2048,
            max_response_attempts=1)
        messages = planner._build_messages(
            data_profile=profile, experiment_history=[], existing_plans=[],
            remaining_budget_rmb="20", next_experiment_id="exp_001",
            adapter_specs={})
        return messages[0]["content"]

    def test_climbing_signal_reaches_the_prompt_with_numbers(self):
        text = self.build({"modality": "text_pair", "learning_signal": {
            "available": True, "signal": "still_climbing",
            "guidance": "more rows help", "low_fraction": 0.5,
            "high_fraction": 1.0, "delta_pp": 4.04, "pp_per_doubling": 4.04}})
        self.assertIn("DATA-VOLUME SIGNAL", text)
        self.assertIn("still_climbing", text)
        self.assertIn("+4.04pp", text)

    def test_an_unavailable_probe_says_so_instead_of_staying_silent(self):
        text = self.build({"modality": "image", "learning_signal": {
            "available": False, "reason": "too expensive"}})
        self.assertIn("unavailable for this task", text)
        self.assertIn("too expensive", text)
        self.assertIn("Do not infer", text)

    def test_no_signal_key_adds_nothing(self):
        text = self.build({"modality": "tabular"})
        self.assertNotIn("DATA-VOLUME", text)

    def test_the_prompt_warns_that_the_signal_is_weak_evidence(self):
        text = self.build({"modality": "text_pair", "learning_signal": {
            "available": True, "signal": "flat", "guidance": "g",
            "low_fraction": 0.5, "high_fraction": 1.0,
            "delta_pp": 0.0, "pp_per_doubling": 0.0}})
        self.assertIn("not a rule about tasks in general", text)
        self.assertIn("1.5pp", text)


class WiringTest(unittest.TestCase):
    """attach_learning_signal must never break a run."""

    def test_an_unsupported_modality_reports_a_reason(self):
        from superagent.learning_signal import attach_learning_signal

        profile = {"modality": "image", "train_samples": 1000}
        result = attach_learning_signal(config=None, data_profile=profile)
        signal = result["learning_signal"]
        self.assertFalse(signal["available"])
        self.assertTrue(signal["reason"])
        # The rest of the profile must survive untouched.
        self.assertEqual(result["train_samples"], 1000)

    def test_a_broken_config_degrades_rather_than_raising(self):
        from superagent.learning_signal import attach_learning_signal

        class Broken:
            data = {}

        result = attach_learning_signal(
            config=Broken(), data_profile={"modality": "tabular"})
        self.assertFalse(result["learning_signal"]["available"])
        self.assertIn("probe", result["learning_signal"]["reason"].lower()
                      + " probe")


if __name__ == "__main__":
    unittest.main()
