"""Estimate whether more training data is likely to help, before any experiment runs.

Why this exists
---------------
The planner decides what to try next from the data profile and the scores of
completed experiments. It has no signal about the SHAPE of the learning problem:
a run where 2,000 rows already reach the ceiling and a run where 8,000 rows are
still climbing look identical in the profile.

That distinction should change what the planner does. If the curve is still
climbing, more rows or more capacity is the binding constraint and switching
model family wastes the budget. If it has flattened, more of the same will not
help and a different representation is the only remaining lever. try_3
established that these are the two distinct routes; this probe tells the planner
which route applies before it spends anything.

Cost and honesty
----------------
The probe is deliberately cheap: two fits of the fastest baseline on 25% and 50%
of the training rows, scored on the validation split. On text the TF-IDF
vectorizer dominates and both fits reuse the same construction, so it costs a
couple of seconds; on tabular it is under a second.

It is a coarse instrument and is reported as such. Two points cannot distinguish
a curve from a straight line, so the output is a *signal* with explicit
uncertainty, never a fitted curve. The planner is told to treat it as weak
evidence, and the probe is skipped when the data is too small for a split to
mean anything.
"""
from __future__ import annotations

import time

import numpy as np

LOW_FRACTION = 0.25
HIGH_FRACTION = 0.5

# Why these fractions are not enough on their own
# ------------------------------------------------
# Measured on this project's text task, word TF-IDF word-pair baseline:
#
#     fraction 0.25 -> 0.6457
#     fraction 0.50 -> 0.6500   (+0.43pp)
#     fraction 1.00 -> 0.6830   (+3.30pp)
#
# The curve is nearly flat across the left half and rises steeply at the right.
# Probing only 0.25 vs 0.50 therefore reported "flat" for a task that is in fact
# strongly data-limited. So the probe measures 0.5 vs 1.0 as its PRIMARY pair,
# and keeps the low pair only as supporting evidence.

# The pair used for the verdict. Comparing the halves closest to the full data
# is what tells the planner whether adding rows (or the val split) would help.
PRIMARY_LOW = 0.5
PRIMARY_HIGH = 1.0

# Below this many training rows, halving the data leaves too few rows for the
# difference to carry information, so the probe reports "unavailable" rather
# than a number that would be noise.
MIN_ROWS_FOR_PROBE = 400

# A slope at or above this many percentage points per doubling counts as "still
# climbing". Chosen conservatively: this project's own text task gained 1.17pp
# going from 2,000 to 4,000 rows, while single-run noise is about 1.5pp, so
# anything below 1pp cannot be told apart from noise.
CLIMBING_THRESHOLD_PP = 1.0


def _stratified_subset(indices, labels, fraction, seed):
    """A stratified subset of ``indices``, keeping the class balance."""
    rng = np.random.default_rng(seed)
    chosen = []
    for klass in np.unique(labels[indices]):
        pool = indices[labels[indices] == klass]
        take = max(2, int(round(len(pool) * fraction)))
        chosen.append(rng.choice(pool, size=min(take, len(pool)),
                                 replace=False))
    return np.sort(np.concatenate(chosen))


def probe_learning_signal(fit_and_score, X, y, X_val, y_val, seed=42):
    """Two-point estimate of whether more rows would help.

    ``fit_and_score`` fits a fresh estimator on ``(X[train_idx], y[train_idx])``
    and returns its validation accuracy. Supplied by the caller so this module
    stays independent of any particular adapter.

    Returns a JSON-safe dict. ``available`` is False when the probe could not
    run, and ``reason`` says why, so a reader can tell "no signal" apart from
    "signal says flat".
    """
    labels = np.asarray(y)
    n = int(len(labels))
    if n < MIN_ROWS_FOR_PROBE:
        return {
            "available": False,
            "reason": f"only {n} training rows; a fraction split would be noise",
            "train_rows": n,
        }

    everything = np.arange(n)
    started = time.perf_counter()
    try:
        # Primary comparison: half the rows against all of them. This is the
        # interval where the curve actually moves, and it answers the question
        # the planner cares about -- would adding rows (including folding in the
        # validation split) buy anything.
        high_idx = _stratified_subset(everything, labels, PRIMARY_LOW, seed + 1)
        low_idx = high_idx
        full_idx = everything
        half_accuracy = float(fit_and_score(high_idx, X, y, X_val, y_val))
        full_accuracy = float(fit_and_score(full_idx, X, y, X_val, y_val))
        # Supporting point: a quarter of the rows, only to expose a steep left
        # segment. Never used for the verdict.
        quarter_idx = _stratified_subset(everything, labels, LOW_FRACTION, seed)
        quarter_accuracy = float(fit_and_score(quarter_idx, X, y, X_val, y_val))
    except Exception as error:  # noqa: BLE001 - a probe must never fail a run
        return {
            "available": False,
            "reason": (f"probe could not be fitted: "
                       f"{type(error).__name__}: {error}"),
            "train_rows": n,
        }
    elapsed = time.perf_counter() - started

    low_rows = int(len(high_idx))
    high_rows = int(len(full_idx))
    ratio = high_rows / max(1, low_rows)
    delta_pp = (full_accuracy - half_accuracy) * 100.0
    per_doubling = delta_pp / max(1e-9, float(np.log2(max(1.0, ratio))))

    if per_doubling >= CLIMBING_THRESHOLD_PP:
        signal = "still_climbing"
        guidance = ("validation accuracy rose materially between the low and "
                    "high data points, so more rows or more capacity is the "
                    "binding constraint; switching family is premature")
    elif per_doubling <= -CLIMBING_THRESHOLD_PP:
        signal = "noisy_or_declining"
        guidance = ("the larger subset scored LOWER, which cannot be a "
                    "data-volume effect; treat the split as unstable and rely "
                    "on repeated evidence rather than a single score")
    else:
        signal = "flat"
        guidance = ("the two data points are within noise of each other, so "
                    "more rows of the same kind are unlikely to help; a "
                    "different representation is the more promising lever")

    return {
        "available": True,
        "signal": signal,
        "guidance": guidance,
        "comparison": f"{PRIMARY_LOW:.0%} vs {PRIMARY_HIGH:.0%} of training rows",
        "low_fraction": PRIMARY_LOW,
        "high_fraction": PRIMARY_HIGH,
        "low_rows": low_rows,
        "high_rows": high_rows,
        "low_accuracy": half_accuracy,
        "high_accuracy": full_accuracy,
        "delta_pp": delta_pp,
        "pp_per_doubling": float(per_doubling),
        "threshold_pp": CLIMBING_THRESHOLD_PP,
        # Supporting evidence only: does the curve move on the low side too?
        "quarter_accuracy": quarter_accuracy,
        "quarter_to_half_pp": (half_accuracy - quarter_accuracy) * 100.0,
        "probe_seconds": round(elapsed, 2),
        "note": ("Three points, not a fitted curve. The verdict uses the "
                 "50%-vs-100% pair because that is the interval where this "
                 "project's text curve actually moves; a 25%-vs-50% comparison "
                 "reported 'flat' for a demonstrably data-limited task. Treat "
                 "as weak evidence regardless."),
    }
