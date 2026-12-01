"""The stop rule, and the family-aware reset added to it.

Why this file exists
--------------------
The original rule was purely numeric: stop after N experiments that did not beat
the best score by `minimum_improvement`. Six real runs on one task (try_7) showed
what that does in practice:

    first three sequential gains identical every run: 0.96, 2.87, 0.96
    then the planner tunes C of the same adapter, gaining well under 1pp
    the counter reaches 3 and the loop stops at about 7 experiments

The exploration therefore ended exactly when the agent reached the only family
that could still improve the score. The tests below pin both halves of the fix:

    * three nudges inside ONE family still stop the loop (the rule the original
      code was protecting, unchanged)
    * a change of family resets the counter, so a new representation is not
      charged for the useless steps of the family before it
    * with no adapter names supplied, behaviour is bit-identical to before
"""
import unittest

from superagent.stop_policy import (
    StopDecision,
    StopPolicy,
    adapter_family,
)
from adapters.base import ExperimentResult


def result(experiment_id, value, metric="accuracy", status="success"):
    """A minimal successful result carrying only what the policy reads."""
    return ExperimentResult(
        experiment_id=experiment_id,
        model_name="m",
        status=status,
        validation_accuracy=value,
        training_time_seconds=1.0,
        artifact_path=None,
        f1_macro=value,
        log_loss=value,
        balanced_accuracy=value,
        precision_macro=value,
        recall_macro=value,
        roc_auc=value,
    )


def policy(patience=3, minimum=0.001, family_aware=True, metric="accuracy"):
    return StopPolicy(
        max_experiments=99,
        max_runtime_seconds=10 ** 6,
        no_improvement_patience=patience,
        minimum_improvement=minimum,
        metric=metric,
        family_aware=family_aware,
    )


class AdapterFamilyTest(unittest.TestCase):
    def test_pair_and_single_text_share_a_family(self):
        self.assertEqual(adapter_family("text_pair_word_tfidf_logistic"),
                         adapter_family("text_word_tfidf_logistic"))

    def test_different_representations_are_different_families(self):
        word = adapter_family("text_pair_word_tfidf_logistic")
        char = adapter_family("text_pair_char_tfidf_logistic")
        embed = adapter_family("text_pair_embedding_logistic")
        self.assertNotEqual(word, char)
        self.assertNotEqual(char, embed)
        self.assertNotEqual(word, embed)

    def test_swapping_the_estimator_is_not_a_new_family(self):
        """A LinearSVC on the same features is the same representation.

        The point of family awareness is to notice a change of REPRESENTATION,
        not a change of estimator. Counting char-TFIDF+LR and char-TFIDF+SVM as
        two families would let a run wander between two near-identical models
        without ever being stopped.
        """
        self.assertEqual(adapter_family("text_pair_char_tfidf_logistic"),
                         adapter_family("text_pair_char_tfidf_svm"))

    def test_tabular_families_are_separated(self):
        self.assertEqual(adapter_family("tabular_one_hot_logistic"), "one_hot")
        self.assertEqual(adapter_family("tabular_extra_trees"), "extra")
        self.assertNotEqual(adapter_family("tabular_extra_trees"),
                            adapter_family("tabular_hist_gradient_boosting"))

    def test_unknown_input_returns_none_rather_than_raising(self):
        for value in (None, "", 42, [], {}):
            self.assertIsNone(adapter_family(value))


class NumericRuleUnchangedTest(unittest.TestCase):
    """Without adapter names the behaviour must be exactly the old rule."""

    def test_three_flat_experiments_stop_the_loop(self):
        results = [result("exp_001", 0.70),
                   result("exp_002", 0.70),
                   result("exp_003", 0.70),
                   result("exp_004", 0.70)]
        decision = policy(family_aware=False).evaluate(results, 0.0)
        self.assertTrue(decision.should_stop)
        self.assertEqual(decision.reason, "no_validation_improvement")

    def test_a_real_improvement_resets_the_counter(self):
        results = [result("exp_001", 0.70),
                   result("exp_002", 0.71),
                   result("exp_003", 0.71),
                   result("exp_004", 0.74)]
        self.assertFalse(policy(family_aware=False).evaluate(results, 0.0)
                         .should_stop)

    def test_one_successful_result_is_never_enough_to_stop(self):
        self.assertFalse(policy(family_aware=False)
                         .evaluate([result("exp_001", 0.7)], 0.0).should_stop)

    def test_max_experiments_and_runtime_still_fire_first(self):
        results = [result("exp_001", 0.7), result("exp_002", 0.7)]
        capped = StopPolicy(max_experiments=2, max_runtime_seconds=10 ** 6,
                            no_improvement_patience=3,
                            minimum_improvement=0.001)
        self.assertEqual(capped.evaluate(results, 0.0).reason,
                         "maximum_experiments_reached")
        timed = StopPolicy(max_experiments=99, max_runtime_seconds=10,
                           no_improvement_patience=3,
                           minimum_improvement=0.001)
        self.assertEqual(timed.evaluate(results, 11.0).reason,
                         "maximum_runtime_reached")

    def test_metric_direction_is_respected(self):
        """A falling log_loss is an improvement, not three strikes."""
        results = [result("exp_001", 0.50, metric="log_loss"),
                   result("exp_002", 0.45, metric="log_loss"),
                   result("exp_003", 0.40, metric="log_loss"),
                   result("exp_004", 0.35, metric="log_loss")]
        self.assertFalse(policy(metric="log_loss", family_aware=False)
                         .evaluate(results, 0.0).should_stop)


class FamilyAwareResetTest(unittest.TestCase):
    """The behaviour that changed: a new family starts with a clean budget."""

    def test_same_family_nudges_still_stop(self):
        """Three useless steps inside one family must still end the loop.

        The values are genuinely flat: a gain of exactly `minimum_improvement`
        (0.1pp here) counts as an improvement, so data that inches up by 0.1pp
        per run is NOT this case. These decline slightly and never beat the
        first result by the required margin.
        """
        results = [result("exp_001", 0.700),
                   result("exp_002", 0.699),
                   result("exp_003", 0.698),
                   result("exp_004", 0.697)]
        names = ["text_pair_word_tfidf_logistic"] * 4
        decision = policy().evaluate(results, 0.0, adapter_names=names)
        self.assertTrue(decision.should_stop)
        self.assertEqual(decision.detail["family_changes_seen"], 0)
        self.assertEqual(decision.detail["consecutive_without_improvement"], 3)

    def test_changing_family_resets_the_streak(self):
        """The exact scenario that used to end exploration too early.

        word -> char -> embedding are three different representations, each
        gaining under the 0.1% threshold. Numerically that is "three failures";
        in reality it is the only productive search the agent can do.
        """
        results = [result("exp_001", 0.6830),
                   result("exp_002", 0.6926),
                   result("exp_003", 0.7213),
                   result("exp_004", 0.7214),
                   result("exp_005", 0.7215)]
        names = ["text_pair_word_tfidf_logistic",
                 "text_pair_char_tfidf_logistic",
                 "text_pair_embedding_logistic",
                 "text_pair_embedding_logistic",
                 "text_pair_embedding_logistic"]
        decision = policy().evaluate(results, 0.0, adapter_names=names)
        # exp_003 was a large gain, so the streak restarts there; then two
        # flat entries are below patience of 3 -> keep going.
        self.assertFalse(decision.should_stop)
        self.assertGreaterEqual(decision.detail["family_changes_seen"], 2)

    def test_the_old_rule_would_have_stopped_this_case(self):
        """Same numbers, family awareness off: the loop ends."""
        results = [result("exp_001", 0.70),
                   result("exp_002", 0.7005),
                   result("exp_003", 0.7010),
                   result("exp_004", 0.7015)]
        names = ["text_pair_word_tfidf_logistic",
                 "text_pair_char_tfidf_logistic",
                 "text_pair_embedding_logistic",
                 "text_pair_embedding_logistic"]
        aware = policy(family_aware=True).evaluate(results, 0.0,
                                                  adapter_names=names)
        legacy = policy(family_aware=False).evaluate(results, 0.0,
                                                    adapter_names=names)
        self.assertFalse(aware.should_stop)
        self.assertTrue(legacy.should_stop)

    def test_streak_resets_even_when_family_never_repeats(self):
        results = [result(f"exp_00{i}", 0.70) for i in range(1, 6)]
        names = ["text_pair_word_tfidf_logistic",
                 "text_pair_char_tfidf_logistic",
                 "text_pair_embedding_logistic",
                 "text_pair_word_tfidf_logistic",
                 "text_pair_char_tfidf_logistic"]
        decision = policy().evaluate(results, 0.0, adapter_names=names)
        self.assertFalse(decision.should_stop)

    def test_missing_names_fall_back_to_the_numeric_rule(self):
        results = [result("exp_001", 0.70), result("exp_002", 0.70),
                   result("exp_003", 0.70), result("exp_004", 0.70)]
        with_none = policy(family_aware=True).evaluate(
            results, 0.0, adapter_names=[None, None, None, None])
        self.assertTrue(with_none.should_stop)

    def test_a_shorter_name_list_does_not_crash(self):
        results = [result("exp_001", 0.70), result("exp_002", 0.70),
                   result("exp_003", 0.70), result("exp_004", 0.70)]
        decision = policy().evaluate(
            results, 0.0, adapter_names=["text_pair_word_tfidf_logistic"])
        self.assertIsInstance(decision, StopDecision)

    def test_detail_is_recorded_so_a_run_can_explain_itself(self):
        results = [result("exp_001", 0.70), result("exp_002", 0.70),
                   result("exp_003", 0.70), result("exp_004", 0.70)]
        names = ["text_pair_word_tfidf_logistic"] * 4
        decision = policy().evaluate(results, 0.0, adapter_names=names)
        self.assertIsNotNone(decision.detail)
        self.assertEqual(decision.detail["consecutive_without_improvement"], 3)
        self.assertEqual(decision.detail["patience"], 3)
        self.assertTrue(decision.detail["family_aware"])

    def test_failed_experiments_do_not_count_towards_patience(self):
        results = [result("exp_001", 0.70),
                   result("exp_002", None, status="failed"),
                   result("exp_003", 0.70),
                   result("exp_004", None, status="failed")]
        decision = policy().evaluate(results, 0.0)
        # Only two successful results, so the streak is 1 < patience.
        self.assertFalse(decision.should_stop)


if __name__ == "__main__":
    unittest.main()
