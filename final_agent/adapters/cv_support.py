"""Attach cross-validation scores to an experiment result.

Adapters call these helpers so the CV wiring stays in one place instead of being
copy-pasted into ten files. Both helpers are no-ops when CV is not requested,
which keeps the default behaviour byte-identical to before.
"""
from __future__ import annotations

from superagent.cross_validation import (
    DEFAULT_FOLDS,
    CrossValidationResult,
    cross_validate_classifier,
)


def cv_requested(hyperparameters):
    """CV is opt-in per experiment so it can be enabled on a subset of runs."""
    return bool((hyperparameters or {}).get("cross_validation", False))


def cv_folds(hyperparameters):
    value = (hyperparameters or {}).get("cv_folds", DEFAULT_FOLDS)
    try:
        folds = int(value)
    except (TypeError, ValueError):
        return DEFAULT_FOLDS
    return max(2, min(folds, 10))


def attach_cross_validation(result, cv: CrossValidationResult):
    """Copy a CrossValidationResult onto an ExperimentResult in place."""
    if cv is None:
        return result
    result.cv_scores = list(cv.scores)
    result.cv_mean = None if cv.mean != cv.mean else float(cv.mean)
    result.cv_std = None if cv.std != cv.std else float(cv.std)
    result.cv_folds = int(cv.folds)
    result.cv_skipped_reason = cv.skipped_reason
    result.cv_grouping = getattr(cv, "grouping", "stratified")
    # Additive only: the stratified score above is what selection has always
    # read. These fields record what the same folds say once duplicate rows are
    # kept together, which is the leak the course's Group K-Fold slide warns
    # about. They are never substituted into ``cv_mean``.
    result.cv_grouped = getattr(cv, "grouped_alternative", None)
    result.cv_grouped_skipped_reason = getattr(cv, "grouped_skipped_reason", None)
    result.duplicate_rows = getattr(cv, "duplicate_summary", None)
    return result


def run_cross_validation(build_estimator, X, y, hyperparameters, seed=42):
    """Convenience wrapper: run CV if requested, else return None.

    When the training rows contain exact duplicates, a second CV pass is run on
    group-preserving folds and both scores are reported (see
    ``attach_cross_validation``). The stratified number stays first and
    unchanged, so a run that existed before this behaviour is still comparable;
    the grouped number is additive evidence that the stratified one is
    optimistic.
    """
    if not cv_requested(hyperparameters):
        return None
    folds = cv_folds(hyperparameters)
    primary = cross_validate_classifier(
        build_estimator, X, y,
        folds=folds,
        seed=seed,
    )
    if not primary.available:
        return primary

    groups, duplicate_summary = groups_from_features(X)
    if groups is None:
        return primary

    grouped = cross_validate_classifier(
        build_estimator, X, y,
        folds=folds,
        seed=seed,
        groups=groups,
    )
    # The result is a frozen dataclass, so the extra record is attached by
    # rebuilding it rather than mutating it. Frozen is what keeps a CV score
    # from being edited after the fact.
    from dataclasses import replace

    if not grouped.available:
        # Grouping was requested but could not be honoured; the stratified
        # result remains the reportable one, with the reason attached.
        return replace(
            primary,
            grouped_alternative=grouped.to_dict(),
            grouped_skipped_reason=grouped.skipped_reason,
            duplicate_summary=duplicate_summary,
        )

    return replace(
        primary,
        grouped_alternative=grouped.to_dict(),
        duplicate_summary=duplicate_summary,
    )


def groups_from_features(X):
    """Duplicate-based group ids for ``X``, or ``(None, summary)``.

    ``X`` may be a DataFrame, a 2-D array, or a sparse matrix. Only the case
    where duplicates actually exist returns ids, so a clean dataset keeps the
    stratified splitter and its score stays comparable with earlier runs.
    """
    from superagent.data_inspector import duplicate_row_groups

    try:
        rows = _feature_rows(X)
    except (TypeError, ValueError, AttributeError):
        return None, {"grouped": False, "reason": "features are not inspectable"}
    if rows is None:
        return None, {"grouped": False, "reason": "features are not inspectable"}
    return duplicate_row_groups(rows)


def _feature_rows(X):
    """Turn a feature matrix into plain row lists without densifying blindly."""
    # Sparse first: ``toarray()`` on a wide TF-IDF block is the exact memory
    # trap this project already hit in the refit path.
    if hasattr(X, "toarray") and hasattr(X, "nnz"):
        if X.shape[0] > 50000:
            return None
        dense = X.toarray()
        return dense.tolist()
    if hasattr(X, "itertuples") and hasattr(X, "columns"):
        # DataFrame: drop the pandas index, which is not a feature.
        return [list(row) for row in X.itertuples(index=False, name=None)]
    if hasattr(X, "tolist"):
        values = X.tolist()
        if values and not isinstance(values[0], list):
            return [[value] for value in values]
        return values
    return None
