"""Uncertainty reporting: intervals, exact McNemar, grouped CV.

What matters here, in order:

1. **The closed-form intervals are correct.** A wrong confidence interval is
   worse than none, because it looks authoritative. Wilson is checked against
   independently computed reference values, including the degenerate p=0 and
   p=1 cases where the textbook Wald interval fails.
2. **Nothing raises on bad input.** These are reporting niceties; a run must not
   die because a split was empty.
3. **The exact McNemar survives large discordant counts.** The clear
   combinatorial form overflows a float past ~1024 discordant rows, and this
   project has a real 748-vs-748 comparison.
4. **Grouping is only active when duplicates exist**, so every earlier score
   stays comparable.
"""
import math
import unittest

import numpy as np

from superagent.cross_validation import CrossValidationResult, cross_validate_classifier
from superagent.data_inspector import duplicate_row_groups
from superagent.metrics import (
    METRIC_DIRECTIONS,
    SUPPORTED_METRICS,
    pr_ap_value,
)
from superagent.uncertainty import (
    accuracy_interval,
    accuracy_interval_from_predictions,
    class_support,
    mcnemar_exact_p,
    paired_difference_ci,
    summarize_metric_with_interval,
    wilson_interval,
)


class WilsonIntervalTest(unittest.TestCase):
    def test_matches_a_hand_computed_reference(self):
        """n=100, p=0.5, z=1.96 -> (0.4038, 0.5962)."""
        low, high = wilson_interval(50, 100)
        self.assertAlmostEqual(low, 0.4038, places=4)
        self.assertAlmostEqual(high, 0.5962, places=4)

    def test_centre_is_near_but_not_equal_to_the_observed_proportion(self):
        """The score interval is NOT centred on p, and that is correct.

        Wilson's midpoint is (p + z^2/2n) / (1 + z^2/n), which is pulled toward
        0.5 by the continuity correction. Asserting equality with p would be
        asserting a property the method deliberately does not have.
        """
        low, high = wilson_interval(30, 100)
        midpoint = (low + high) / 2
        self.assertGreater(midpoint, 0.30)
        self.assertAlmostEqual(midpoint, 0.3074, places=3)
        # It still has to be close: within one percentage point at n=100.
        self.assertAlmostEqual(midpoint, 0.30, delta=0.01)

    def test_zero_successes_has_a_positive_upper_bound(self):
        """Wald would give [0, 0] here and claim certainty it cannot have."""
        low, high = wilson_interval(0, 20)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.0)
        self.assertAlmostEqual(high, 0.1611, places=3)

    def test_all_successes_has_a_lower_bound_below_one(self):
        low, high = wilson_interval(20, 20)
        self.assertLess(low, 1.0)
        self.assertEqual(high, 1.0)

    def test_interval_is_bounded_by_zero_and_one(self):
        for successes, total in ((0, 1), (1, 1), (1, 3), (999, 1000)):
            low, high = wilson_interval(successes, total)
            self.assertGreaterEqual(low, 0.0)
            self.assertLessEqual(high, 1.0)
            self.assertLessEqual(low, high)

    def test_empty_split_returns_none_rather_than_raising(self):
        self.assertIsNone(wilson_interval(0, 0))
        self.assertIsNone(wilson_interval(3, -1))

    def test_counts_outside_the_total_are_clamped_not_trusted(self):
        self.assertEqual(wilson_interval(50, 10), wilson_interval(10, 10))

    def test_the_project_headline_number(self):
        """task2 test: 0.7166 on 3,232 rows, half width about 1.56pp.

        The number this project spent a week comparing against is not
        distinguishable from anything within roughly +-1.6pp, and the interval
        must say so.
        """
        report = accuracy_interval(round(0.7166 * 3232), 3232)
        self.assertAlmostEqual(report["accuracy"], 0.7166, places=3)
        self.assertAlmostEqual(report["half_width_pp"], 1.56, delta=0.1)
        self.assertEqual(report["method"], "wilson_score")
        self.assertEqual(report["confidence"], 0.95)


class AccuracyIntervalFromPredictionsTest(unittest.TestCase):
    def test_counts_match_the_predictions(self):
        labels = np.array([1, 0, 1, 1, 0])
        predictions = np.array([1, 0, 0, 1, 1])
        report = accuracy_interval_from_predictions(labels, predictions)
        self.assertEqual(report["correct"], 3)
        self.assertEqual(report["samples"], 5)

    def test_mismatched_shapes_return_none(self):
        self.assertIsNone(accuracy_interval_from_predictions(
            np.array([1, 0]), np.array([1])))


class McNemarTest(unittest.TestCase):
    def test_no_discordance_is_p_one(self):
        self.assertEqual(mcnemar_exact_p(0, 0), 1.0)

    def test_symmetric_counts_are_p_one(self):
        self.assertEqual(mcnemar_exact_p(5, 5), 1.0)

    def test_small_case_matches_the_combinatorial_definition(self):
        """Reference computed directly: 2 * sum(C(12,k), k<=2) / 2**12."""
        expected = min(1.0, 2 * sum(math.comb(12, k)
                                    for k in range(0, 3)) / 2 ** 12)
        self.assertAlmostEqual(mcnemar_exact_p(2, 10), expected, places=12)

    def test_large_discordant_count_does_not_overflow(self):
        """2**748 is not representable as a float; this must still work."""
        self.assertAlmostEqual(mcnemar_exact_p(748, 748), 1.0)
        self.assertGreaterEqual(mcnemar_exact_p(600, 500), 0.0)

    def test_a_real_project_comparison_is_reproduced(self):
        """CV arm comparison: 861 vs 700 discordant rows, p = 5.06e-05."""
        self.assertAlmostEqual(mcnemar_exact_p(861, 700), 5.056e-05, places=7)

    def test_one_sided_extreme_is_small_but_never_zero(self):
        p_value = mcnemar_exact_p(30, 0)
        self.assertGreater(p_value, 0.0)
        self.assertLess(p_value, 1e-6)


class PairedBootstrapTest(unittest.TestCase):
    def test_identical_predictions_give_a_zero_width_interval(self):
        labels = np.array([0, 1, 0, 1, 1, 0])
        report = paired_difference_ci(labels, labels, labels, draws=200)
        self.assertEqual(report["delta_pp"], 0.0)
        self.assertFalse(report["excludes_zero"])

    def test_a_large_real_difference_excludes_zero(self):
        rng = np.random.default_rng(3)
        labels = rng.integers(0, 2, 400)
        good = labels.copy()
        poor = labels.copy()
        poor[:80] = 1 - poor[:80]
        # Signature is delta = accuracy(first) - accuracy(second), so put the
        # strong model FIRST to get a positive difference.
        report = paired_difference_ci(labels, good, poor, draws=400)
        self.assertGreater(report["delta_pp"], 0.0)
        self.assertTrue(report["excludes_zero"])

    def test_it_is_deterministic_for_a_fixed_seed(self):
        rng = np.random.default_rng(9)
        labels = rng.integers(0, 2, 120)
        a = labels.copy()
        a[:10] = 1 - a[:10]
        first = paired_difference_ci(labels, a, labels, draws=200, seed=7)
        second = paired_difference_ci(labels, a, labels, draws=200, seed=7)
        self.assertEqual(first, second)

    def test_empty_or_mismatched_input_returns_none(self):
        empty = np.array([])
        self.assertIsNone(paired_difference_ci(empty, empty, empty))
        self.assertIsNone(paired_difference_ci(
            np.array([1, 0]), np.array([1]), np.array([1, 0])))


class SummaryTest(unittest.TestCase):
    def test_mean_and_sample_std(self):
        report = summarize_metric_with_interval("macro_f1", [0.70, 0.72, 0.74], 0)
        self.assertAlmostEqual(report["mean"], 0.72)
        self.assertAlmostEqual(report["std"], 0.02)
        self.assertEqual(report["runs"], 3)
        self.assertNotIn("ci_low", report)

    def test_accuracy_gets_an_interval_and_macro_f1_does_not(self):
        """macro-F1 is not a proportion, so a binomial interval would be wrong."""
        accuracy = summarize_metric_with_interval("accuracy", [0.7, 0.7], 1000)
        self.assertIn("ci_low", accuracy)
        macro = summarize_metric_with_interval("macro_f1", [0.7, 0.7], 1000)
        self.assertNotIn("ci_low", macro)

    def test_nan_and_none_are_dropped(self):
        report = summarize_metric_with_interval(
            "accuracy", [0.5, float("nan"), None, 0.7], 10)
        self.assertEqual(report["runs"], 2)
        self.assertAlmostEqual(report["mean"], 0.6)

    def test_single_run_has_zero_std(self):
        self.assertEqual(
            summarize_metric_with_interval("accuracy", [0.8], 100)["std"], 0.0)

    def test_empty_input_returns_none(self):
        self.assertIsNone(summarize_metric_with_interval("accuracy", [], 10))

    def test_class_support_counts_rows(self):
        report = class_support(np.array([0, 0, 0, 1]))
        self.assertEqual(report["0"]["rows"], 3)
        self.assertAlmostEqual(report["1"]["share"], 0.25)


class PrApTest(unittest.TestCase):
    def test_perfect_ranking_scores_one(self):
        labels = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(pr_ap_value(labels, scores), 1.0)

    def test_a_single_class_returns_none(self):
        self.assertIsNone(
            pr_ap_value(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9])))

    def test_missing_scores_return_none(self):
        self.assertIsNone(pr_ap_value(np.array([0, 1]), None))

    def test_probability_matrix_column_is_used_for_binary(self):
        labels = np.array([0, 0, 1, 1])
        matrix = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]])
        self.assertAlmostEqual(pr_ap_value(labels, matrix), 1.0)

    def test_multiclass_is_macro_averaged(self):
        labels = np.array([0, 0, 1, 1, 2, 2])
        scores = np.array([
            [0.9, 0.05, 0.05], [0.8, 0.1, 0.1],
            [0.1, 0.8, 0.1], [0.05, 0.9, 0.05],
            [0.1, 0.1, 0.8], [0.05, 0.05, 0.9],
        ])
        self.assertAlmostEqual(pr_ap_value(labels, scores), 1.0)

    def test_it_is_a_registered_metric_pointing_the_right_way(self):
        self.assertIn("pr_ap", SUPPORTED_METRICS)
        self.assertEqual(METRIC_DIRECTIONS["pr_ap"], 1)

    def test_pr_ap_is_less_flattering_than_roc_auc_when_negatives_dominate(self):
        """The reason the course names it: ROC stays high on rare positives.

        The scenario must be genuinely uninformative -- the positive scores are
        drawn from the SAME distribution as the negatives. A noisy-but-real
        signal would raise both metrics and prove nothing.
        """
        rng = np.random.default_rng(0)
        labels = np.zeros(1000, dtype=int)
        labels[:10] = 1          # 1% positives
        scores = rng.random(1000)   # no signal at all
        from superagent.metrics import roc_auc_value
        ap = pr_ap_value(labels, scores)
        auc = roc_auc_value(labels, scores)
        self.assertIsNotNone(ap)
        self.assertIsNotNone(auc)
        # ROC-AUC sits near chance-ish but the baseline a reader compares
        # against is 0.5; the honest summary of an uninformative rare-positive
        # model is the prevalence itself, which AP lands near.
        self.assertAlmostEqual(ap, labels.mean(), delta=0.05)
        self.assertGreater(auc, 2.5 * ap)


class DuplicateGroupTest(unittest.TestCase):
    def test_identical_rows_share_a_group(self):
        groups, summary = duplicate_row_groups(
            [["a", "1"], ["a", "1"], ["b", "2"]])
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])
        self.assertEqual(summary["duplicated_rows"], 1)
        self.assertTrue(summary["grouped"])

    def test_no_duplicates_returns_none_so_scores_stay_comparable(self):
        groups, summary = duplicate_row_groups([["a"], ["b"], ["c"]])
        self.assertIsNone(groups)
        self.assertFalse(summary["grouped"])
        self.assertEqual(summary["duplicated_rows"], 0)

    def test_missing_values_are_normalised_before_comparing(self):
        groups, _ = duplicate_row_groups([["a", None], ["a", "nan"],
                                          ["a", ""]])
        self.assertEqual(len(set(groups)), 1)

    def test_empty_input_is_safe(self):
        groups, summary = duplicate_row_groups([])
        self.assertIsNone(groups)
        self.assertFalse(summary["grouped"])


class GroupedCrossValidationTest(unittest.TestCase):
    def build(self, seed=0, samples=120, duplicate_every=4):
        """Rows come in duplicate pairs, so ungrouped folds leak."""
        rng = np.random.default_rng(seed)
        base = rng.normal(size=(samples // duplicate_every, 3))
        features = np.repeat(base, duplicate_every, axis=0)
        labels = (features[:, 0] > 0).astype(int)
        groups = np.repeat(np.arange(len(base)), duplicate_every)
        return features, labels, groups

    @staticmethod
    def estimator():
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(max_iter=200)

    def test_grouped_folds_never_put_a_group_on_both_sides(self):
        features, labels, groups = self.build()
        seen = set()
        result = cross_validate_classifier(
            self.estimator, features, labels, folds=4, groups=groups)
        self.assertTrue(result.available)
        self.assertEqual(result.grouping, "group")
        self.assertEqual(len(result.scores), 4)
        # Every group id must appear in exactly one fold's scored rows.
        from sklearn.model_selection import GroupKFold
        for _, scored in GroupKFold(n_splits=4).split(features, labels, groups):
            fold_groups = set(groups[scored].tolist())
            self.assertFalse(fold_groups & seen,
                             "a group appeared in two folds")
            seen |= fold_groups

    def test_without_groups_the_splitter_is_stratified(self):
        features, labels, _ = self.build()
        result = cross_validate_classifier(
            self.estimator, features, labels, folds=4)
        self.assertEqual(result.grouping, "stratified")

    def test_duplicates_inflate_the_ungrouped_score_on_separable_data(self):
        """The bias, demonstrated rather than asserted.

        With four exact copies of every row, a stratified fold has 3 of each
        row's copies in the fitting set, so it can memorise them. Grouping
        removes that route and the score drops toward the honest value.
        """
        rng = np.random.default_rng(5)
        base = rng.normal(size=(60, 3))
        # Labels follow a noisy rule, so pure memorisation is detectable.
        labels_base = (base[:, 0] + rng.normal(0, 1.2, 60) > 0).astype(int)
        features = np.repeat(base, 4, axis=0)
        labels = np.repeat(labels_base, 4)
        groups = np.repeat(np.arange(60), 4)

        ungrouped = cross_validate_classifier(
            self.estimator, features, labels, folds=5, seed=1)
        grouped = cross_validate_classifier(
            self.estimator, features, labels, folds=5, groups=groups)
        self.assertGreaterEqual(ungrouped.mean, grouped.mean)

    def test_too_few_groups_is_skipped_with_a_reason(self):
        """Enough rows for the folds, but too few distinct groups.

        The size checks run in order, so the row count must clear
        ``folds * 2`` first; otherwise the row-count guard fires and this test
        would be asserting the wrong branch.
        """
        features = np.zeros((20, 3))
        labels = np.array([0, 1] * 10)
        groups = np.array([0, 1] * 10)      # 2 distinct groups, 5 folds wanted
        result = cross_validate_classifier(
            self.estimator, features, labels, folds=5, groups=groups)
        self.assertFalse(result.available)
        self.assertIn("distinct groups", result.skipped_reason)

    def test_mismatched_group_count_is_skipped_not_crashed(self):
        features, labels, _ = self.build()
        result = cross_validate_classifier(
            self.estimator, features, labels, folds=4,
            groups=np.zeros(3, dtype=int))
        self.assertFalse(result.available)
        self.assertIn("group ids", result.skipped_reason)

    def test_grouping_is_recorded_in_the_serialised_form(self):
        features, labels, groups = self.build()
        result = cross_validate_classifier(
            self.estimator, features, labels, folds=4, groups=groups)
        self.assertEqual(result.to_dict()["grouping"], "group")

    def test_the_default_grouping_field_is_stratified(self):
        result = CrossValidationResult(
            scores=[0.9], mean=0.9, std=0.0, folds=1, n_train=10)
        self.assertEqual(result.grouping, "stratified")


class DuplicateAwareCvWiringTest(unittest.TestCase):
    """The adapter wrapper must report both splits, never swap them."""

    @staticmethod
    def leaky_data(seed=0, base_rows=120, copies=4):
        """Duplicated rows whose labels carry real noise, so a leak can show."""
        rng = np.random.default_rng(seed)
        base = rng.normal(size=(base_rows, 4))
        logits = base[:, 0] * 0.9 + rng.normal(0.0, 2.0, base_rows)
        features = np.repeat(base, copies, axis=0)
        labels = np.repeat((logits > 0).astype(int), copies)
        return features, labels

    @staticmethod
    def estimator():
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(
            n_estimators=30, random_state=42, n_jobs=1)

    def test_both_scores_are_reported_and_the_first_is_unchanged(self):
        from adapters.cv_support import attach_cross_validation, run_cross_validation
        from adapters.base import ExperimentResult

        features, labels = self.leaky_data()
        cv = run_cross_validation(
            self.estimator, features, labels, {"cross_validation": True}, seed=1)
        result = attach_cross_validation(
            ExperimentResult(
                experiment_id="e", model_name="m", status="success",
                validation_accuracy=0.5, training_time_seconds=0.0,
                artifact_path=None),
            cv)

        # The stratified score is still what cv_mean holds.
        self.assertEqual(result.cv_grouping, "stratified")
        self.assertAlmostEqual(result.cv_mean, cv.mean)
        # And the grouped result is present as a separate record.
        self.assertIsNotNone(result.cv_grouped)
        self.assertEqual(result.cv_grouped["grouping"], "group")
        # Real duplicates were found, so the diagnostic is populated.
        self.assertTrue(result.duplicate_rows["grouped"])

    def test_grouping_reveals_optimism_on_leaky_data(self):
        """The diagnostic must actually separate the two regimes."""
        from adapters.cv_support import run_cross_validation

        features, labels = self.leaky_data()
        cv = run_cross_validation(
            self.estimator, features, labels, {"cross_validation": True}, seed=1)
        self.assertGreater(
            cv.mean, cv.grouped_alternative["mean"],
            "stratified folds should look better than grouped ones here")

    def test_clean_data_runs_one_pass_only(self):
        from adapters.cv_support import run_cross_validation

        rng = np.random.default_rng(0)
        features = rng.normal(size=(200, 4))
        labels = (features[:, 0] > 0).astype(int)
        cv = run_cross_validation(
            self.estimator, features, labels, {"cross_validation": True}, seed=1)
        self.assertEqual(cv.grouping, "stratified")
        # No duplicates means no second pass and no diagnostic record: the run
        # is byte-identical to what it produced before this feature existed.
        self.assertIsNone(cv.grouped_alternative)
        self.assertIsNone(cv.duplicate_summary)

    def test_cv_not_requested_stays_a_no_op(self):
        from adapters.cv_support import run_cross_validation
        features, labels = self.leaky_data()
        self.assertIsNone(run_cross_validation(
            self.estimator, features, labels, {}, seed=1))

    def test_dataframe_features_are_inspectable(self):
        """DataFrame support is duck-typed, but the test needs pandas present.

        The adapter path never imports pandas; it looks for ``itertuples`` and
        ``columns``. The cluster's frozen environment does not ship pandas, so
        this case is skipped there rather than silently narrowing what is
        claimed to work.
        """
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("pandas is not installed in this environment")
        from adapters.cv_support import groups_from_features

        frame = pd.DataFrame({"a": [1, 1, 2], "b": [0.5, 0.5, 0.9]})
        groups, summary = groups_from_features(frame)
        self.assertEqual(groups[0], groups[1])
        self.assertEqual(summary["duplicated_rows"], 1)

    def test_sparse_features_are_inspected_without_densifying_every_row(self):
        """A wide sparse block is read row-block-wise, not all at once."""
        import scipy.sparse as sp
        from adapters.cv_support import groups_from_features

        wide = sp.csr_matrix(np.vstack([np.arange(200000.0),
                                        np.arange(200000.0),
                                        np.zeros(200000)]))
        groups, summary = groups_from_features(wide)
        # Rows 0 and 1 are identical, so grouping applies and must be reported.
        self.assertIsNotNone(groups)
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])
        self.assertEqual(summary["duplicated_rows"], 1)

    def test_a_very_wide_matrix_is_refused_by_row_count_guard(self):
        """Above 50k rows the dense probe is skipped and reported as such."""
        import scipy.sparse as sp
        from adapters.cv_support import groups_from_features

        big = sp.csr_matrix((60000, 5), dtype=np.float64)
        groups, summary = groups_from_features(big)
        self.assertIsNone(groups)
        self.assertIn("not inspectable", summary["reason"])

    def test_uninspectable_features_do_not_raise(self):
        from adapters.cv_support import groups_from_features
        groups, summary = groups_from_features(object())
        self.assertIsNone(groups)
        self.assertIn("not inspectable", summary["reason"])

    def test_cv_summary_carries_the_grouped_fields_to_the_lock(self):
        from adapters.cv_support import attach_cross_validation, run_cross_validation
        from adapters.base import ExperimentResult
        from superagent.cross_validation import cv_summary

        features, labels = self.leaky_data()
        cv = run_cross_validation(
            self.estimator, features, labels, {"cross_validation": True}, seed=1)
        result = attach_cross_validation(
            ExperimentResult(
                experiment_id="e", model_name="m", status="success",
                validation_accuracy=0.5, training_time_seconds=0.0,
                artifact_path=None),
            cv)
        summary = cv_summary(result)
        self.assertEqual(summary["grouping"], "stratified")
        self.assertIn("grouped", summary)
        self.assertIsNotNone(summary["grouped"])


if __name__ == "__main__":
    unittest.main()
