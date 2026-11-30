"""Uncertainty for the numbers this project reports.

Why this module exists
----------------------
The course's own metric slide states the rule directly:

    "Classification: Few positives => PR-AP ... Always: report Confidence
     Interval (CI) or CV mean+-std. Disclose threshold."

and its hyper-parameter protocol adds: "Report ... the final test estimate with
Confidence Interval (CI) or mean+-std."

Before this module the system reported point estimates only. A test accuracy of
0.7166 on 3,232 rows was written down without saying that its own sampling
error is about +-1.6pp, which is larger than most of the differences the project
then argued about. This module supplies the missing quantity.

Design rules
------------
1. **No new dependency.** statsmodels is absent from the cluster environment and
   adding it to a frozen submission for one interval would be a bad trade. Each
   formula below is short enough to read and to verify by hand.
2. **Every function is total.** Given nonsense input (no rows, all one class,
   mismatched lengths) it returns ``None`` rather than raising, because a
   reporting nicety must never be able to fail a run. Callers must handle
   ``None``.
3. **Deterministic.** Nothing here resamples except ``bootstrap_interval``, which
   is seeded; the closed-form intervals are exact.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

# 1.96 is the two-sided 95% normal quantile. Written out rather than derived
# from scipy so this module stays importable in a bare interpreter.
Z_95 = 1.959963984540054


def wilson_interval(successes: int, total: int,
                    z: float = Z_95) -> Optional[tuple]:
    """95% score interval for a binomial proportion.

    Preferred over the textbook Wald interval (p +- z*sqrt(p(1-p)/n)) because
    Wald collapses to zero width at p=0 or p=1, which is exactly what happens on
    the saturated tasks in this project (credit_card at 0.9996, sms_spam at
    0.9928). Reporting "0.9996 +- 0.0000" would be a false claim of precision.

    ``returns`` (low, high) clipped to [0, 1], or None when ``total`` is 0.
    """
    total = int(total)
    if total <= 0:
        return None
    successes = int(min(max(int(successes), 0), total))
    proportion = successes / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    half = (z * math.sqrt(
        proportion * (1.0 - proportion) / total + z * z / (4.0 * total * total)
    )) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def accuracy_interval(correct: int, total: int) -> Optional[dict]:
    """Accuracy with its Wilson interval, ready for a JSON report."""
    interval = wilson_interval(correct, total)
    if interval is None:
        return None
    low, high = interval
    return {
        "method": "wilson_score",
        "confidence": 0.95,
        "samples": int(total),
        "correct": int(correct),
        "accuracy": correct / total,
        "ci_low": low,
        "ci_high": high,
        # The half-width in percentage points: the number a reader needs to
        # judge whether two reported scores are actually distinguishable.
        "half_width_pp": (high - low) / 2.0 * 100.0,
    }


def accuracy_interval_from_predictions(labels, predictions) -> Optional[dict]:
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    if labels.shape != predictions.shape or labels.size == 0:
        return None
    return accuracy_interval(int(np.sum(labels == predictions)), int(labels.size))


def mcnemar_exact_p(only_first: int, only_second: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts.

    Exact (binomial) rather than the chi-square approximation because the
    discordant counts are frequently small here: try_3 found that 76% of
    champion-vs-runner-up comparisons differ by less than measurement error, so
    the tail counts are commonly single digits, where the approximation is
    unreliable.

    Computed in log space. The direct form ``sum(comb(n, k) ...) / 2 ** n``
    looks clear but raises OverflowError once the discordant count passes ~1024
    (``2 ** 748`` does not fit a float), and that is not a hypothetical: the
    character-block comparison in this project has 748 discordant rows on each
    side. Every term is therefore summed as ``exp(log C(n,k) - n log 2)``.
    """
    only_first = int(max(only_first, 0))
    only_second = int(max(only_second, 0))
    discordant = only_first + only_second
    if discordant == 0:
        return 1.0
    smaller = min(only_first, only_second)
    log_denominator = discordant * math.log(2.0)
    total = 0.0
    for k in range(0, smaller + 1):
        log_term = (math.lgamma(discordant + 1) - math.lgamma(k + 1)
                    - math.lgamma(discordant - k + 1) - log_denominator)
        total += math.exp(log_term)
    return float(min(1.0, 2.0 * total))


def paired_difference_ci(labels, predictions_a, predictions_b,
                         draws: int = 2000, seed: int = 42,
                         confidence: float = 0.95) -> Optional[dict]:
    """Bootstrap CI for accuracy(A) - accuracy(B) on the same rows.

    Rows are resampled WITH their pair of predictions kept together, which is
    what makes the interval paired. Resampling the two models independently
    would widen it and answer a different question.

    Used instead of a closed form because the difference of two correlated
    proportions has no clean small-sample interval, and because the same routine
    works for any pair of prediction vectors regardless of how they were made.
    """
    labels = np.asarray(labels)
    predictions_a = np.asarray(predictions_a)
    predictions_b = np.asarray(predictions_b)
    if not (labels.shape == predictions_a.shape == predictions_b.shape):
        return None
    if labels.size == 0:
        return None

    correct_a = (predictions_a == labels).astype(np.float64)
    correct_b = (predictions_b == labels).astype(np.float64)
    delta = correct_a - correct_b

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, delta.size, size=(draws, delta.size))
    samples = delta[indices].mean(axis=1)

    alpha = (1.0 - confidence) / 2.0
    low = float(np.quantile(samples, alpha)) * 100.0
    high = float(np.quantile(samples, 1.0 - alpha)) * 100.0
    point = float(delta.mean()) * 100.0
    return {
        "method": "paired_bootstrap",
        "confidence": confidence,
        "draws": int(draws),
        "seed": int(seed),
        "samples": int(delta.size),
        "delta_pp": point,
        "ci_low_pp": low,
        "ci_high_pp": high,
        # A difference whose interval excludes zero is the only kind this
        # project should describe as an improvement.
        "excludes_zero": bool(low > 0.0 or high < 0.0),
    }


def class_support(labels) -> Optional[dict]:
    """Rows per class, for judging whether a macro average is even meaningful."""
    labels = np.asarray(labels)
    if labels.size == 0:
        return None
    values, counts = np.unique(labels, return_counts=True)
    total = int(labels.size)
    return {
        str(int(value) if float(value).is_integer() else value): {
            "rows": int(count),
            "share": float(count) / total,
        }
        for value, count in zip(values, counts)
    }


def summarize_metric_with_interval(name: str, values: Sequence[float],
                                   sample_count: int) -> Optional[dict]:
    """Mean +- std of repeated scores, plus the Wilson interval when it applies.

    ``values`` is the per-fold or per-seed sequence. Reporting mean +- std is the
    course's stated norm; the interval is only added for a metric that is a
    proportion, which accuracy is and macro-F1 is not.
    """
    values = [float(value) for value in values
              if value is not None and not math.isnan(float(value))]
    if not values:
        return None
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    summary = {
        "metric": name,
        "runs": len(values),
        "mean": mean,
        "std": std,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }
    if name == "accuracy" and sample_count > 0:
        interval = wilson_interval(round(mean * sample_count), sample_count)
        if interval is not None:
            summary["ci_low"] = interval[0]
            summary["ci_high"] = interval[1]
    return summary
