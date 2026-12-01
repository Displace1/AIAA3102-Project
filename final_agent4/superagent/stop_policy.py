"""When to stop the autonomous loop.

The rule that matters here, and why it changed
----------------------------------------------
The original rule was purely numeric: stop after `patience` consecutive
experiments that did not beat the best score by `minimum_improvement`.

Measured consequence, from six real runs on the same task (try_7):

    the first three experiments' sequential gains were byte-identical every time
        0.96, 2.87, 0.96
    after that the planner moves to "tune C of the same embedding adapter"
    those steps gain well under 1pp, so the patience counter reaches 3
    the loop stops at about 7 experiments

So the agent's exploration ended the moment it arrived at the only family that
could still improve the score. The counter could not tell "three useless
hyper-parameter nudges" apart from "three genuinely different representations,
each of which happened to move the score by less than 1pp".

`family_aware=True` fixes exactly that: the patience counter resets whenever the
proposed adapter FAMILY changes. Three nudges inside one family still stop the
loop (which is the behaviour the original rule was protecting), but trying a
different representation does not silently consume the budget of the family
before it.

What counts as the same family
------------------------------
Two identifiers are the same family when they share their stem after removing
the `text_` / `text_pair_` prefix and any trailing estimator suffix. So

    text_pair_word_tfidf_logistic   -> word_tfidf
    text_word_tfidf_logistic        -> word_tfidf   (same family)
    text_pair_char_tfidf_svm        -> char_tfidf   (different family)
    text_pair_embedding_logistic    -> embedding    (different family)

The mapping is deliberately textual rather than a hard-coded table, so a new
adapter added later lands in a sensible family without editing this module.
A caller that cannot supply adapter names gets the old behaviour exactly:
family awareness is opt-in and off by default at the constructor level only
because callers must pass the plan list for it to mean anything.
"""
from dataclasses import dataclass

from superagent.metrics import (
    is_metric_better,
    metric_improvement,
    result_metric_value,
)

# Prefixes stripped before comparing families. Longest first so
# "text_pair_" is removed before "text_".
_PREFIXES = ("text_pair_", "tabular_", "image_", "text_")

# Trailing estimator names. Removing them makes "word_tfidf_logistic" and
# "word_tfidf_svm" land in different families anyway (the middle differs), but
# stripping keeps the family label readable in logs.
_ESTIMATOR_SUFFIXES = (
    "_logistic", "_svm", "_regression", "_boosting",
    "_trees", "_forest", "_classifier",
)


def adapter_family(adapter_name):
    """Family label for an adapter name, or None when it cannot be derived."""
    if not isinstance(adapter_name, str) or not adapter_name:
        return None
    stem = adapter_name
    for prefix in _PREFIXES:
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    for suffix in _ESTIMATOR_SUFFIXES:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return stem or None


@dataclass(frozen=True)
class StopDecision:
    should_stop: bool
    reason: str | None
    # Which counter fired, and how far it got. Recorded so a run's
    # stop_reason.json can show WHY it stopped rather than only that it did.
    detail: dict | None = None


class StopPolicy:
    def __init__(
        self,
        max_experiments,
        max_runtime_seconds,
        no_improvement_patience,
        minimum_improvement,
        metric="accuracy",
        family_aware=True,
    ):
        self.max_experiments = max_experiments
        self.max_runtime_seconds = max_runtime_seconds
        self.no_improvement_patience = no_improvement_patience
        self.minimum_improvement = minimum_improvement
        self.metric = metric
        self.family_aware = family_aware

    def evaluate(self, results, elapsed_seconds, adapter_names=None):
        """Decide whether the loop should stop.

        ``adapter_names`` (optional) is one adapter name per result, in the same
        order. When supplied and ``family_aware`` is on, the patience counter
        resets at every family change. Without it the behaviour is exactly the
        original numeric rule.
        """
        if len(results) >= self.max_experiments:
            return StopDecision(
                should_stop=True,
                reason="maximum_experiments_reached",
                detail={"experiments": len(results),
                        "limit": self.max_experiments},
            )

        if elapsed_seconds >= self.max_runtime_seconds:
            return StopDecision(
                should_stop=True,
                reason="maximum_runtime_reached",
                detail={"elapsed_seconds": round(elapsed_seconds, 1),
                        "limit_seconds": self.max_runtime_seconds},
            )

        pairs = [
            (result, adapter_names[index] if adapter_names
             and index < len(adapter_names) else None)
            for index, result in enumerate(results)
            if result.status == "success"
            and result_metric_value(result, self.metric) is not None
        ]

        if len(pairs) <= 1:
            return StopDecision(False, None)

        streak, family_changes = self._consecutive_no_improvement(pairs)
        if streak >= self.no_improvement_patience:
            return StopDecision(
                should_stop=True,
                reason="no_validation_improvement",
                detail={
                    "consecutive_without_improvement": streak,
                    "patience": self.no_improvement_patience,
                    "minimum_improvement": self.minimum_improvement,
                    "family_changes_seen": family_changes,
                    "family_aware": bool(self.family_aware
                                         and adapter_names),
                },
            )

        return StopDecision(
            False, None,
            detail={"consecutive_without_improvement": streak,
                    "family_changes_seen": family_changes},
        )

    def _consecutive_no_improvement(self, pairs):
        """Trailing run of experiments that did not beat the best score.

        Returns ``(streak, family_changes)``. With family awareness on, the
        streak resets at a family change, so a new representation starts with a
        clean budget instead of inheriting the "useless nudges" count of the
        family before it.
        """
        best_before = result_metric_value(pairs[0][0], self.metric)
        streak = 0
        family_changes = 0
        previous_family = (
            adapter_family(pairs[0][1]) if self.family_aware else None
        )

        for result, adapter_name in pairs[1:]:
            family = adapter_family(adapter_name) if self.family_aware else None
            changed_family = (
                family is not None
                and previous_family is not None
                and family != previous_family
            )
            if changed_family:
                family_changes += 1
                streak = 0
            previous_family = family if family is not None else previous_family

            value = result_metric_value(result, self.metric)
            # Direction-aware: a drop in log_loss counts as an improvement even
            # though the raw number got smaller.
            improvement = metric_improvement(best_before, value, self.metric)

            if improvement >= self.minimum_improvement:
                best_before = value
                streak = 0
            else:
                if is_metric_better(value, best_before, self.metric):
                    best_before = value
                streak += 1

        return streak, family_changes
