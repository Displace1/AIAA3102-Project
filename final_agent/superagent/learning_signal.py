"""Attach the learning-curve probe to a run, for the modalities where it is cheap.

The probe must use a REPRESENTATIVE estimator, not the fastest one
-------------------------------------------------------------------
The first version of this module probed tabular data with
``tabular_one_hot_logistic`` because it fits in 0.2 seconds. That was wrong, and
measurably so: on task1 the same three data fractions gave

    logistic regression   25% 0.6586   50% 0.6622   100% 0.6640   (+0.18pp)
    ExtraTrees            25% 0.7125   50% 0.7312   100% 0.7483   (+1.71pp)

A linear model on 8k rows is already saturated, so it reports "flat" for a task
whose selected model is still climbing steeply. The probe then told the planner
that more data would not help, which is the opposite of the truth.

A learning-curve slope describes the model that will actually be used. Probing
with a cheap proxy answers a question nobody asked. So each modality is probed
with the family that the deterministic stage would select as its strongest
candidate:

    tabular   ExtraTrees  (the deterministic baseline's second step, and the
                           family that wins on tabular tasks here)
    text      the frozen embedding adapter, when the encoder and its cache are
              available; otherwise word TF-IDF, with that fallback recorded

The cost rises from ~0.2s to a few seconds per fit. That is the price of a
correct signal, and a wrong signal is worse than none.

Images are not probed at all: two CNN fits cost minutes and would consume budget
the planner needs. The planner is told the probe is unavailable and why.
"""
from __future__ import annotations

import numpy as np

from superagent.learning_probe import probe_learning_signal

UNSUPPORTED_REASONS = {
    "image": ("training costs minutes per fit, which would consume budget the "
              "planner needs; the data-volume question is left unanswered"),
}


def _tabular_fit_and_score(config, data_profile):
    """ExtraTrees, the family that actually wins on tabular tasks here.

    Linear regression is deliberately NOT used: measured on task1 it reports a
    flat curve for a task whose real model gains +1.7pp from 50% to 100% of the
    rows. Same preprocessing the shipped adapter uses (raw numerics, one-hot
    categories), so the probe describes the real pipeline.
    """
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.pipeline import Pipeline

    from superagent.tabular_data import build_tabular_preprocessor

    def fit_and_score(indices, X, y, X_val, y_val):
        pipeline = Pipeline([
            ("preprocessor", build_tabular_preprocessor(
                data_profile,
                numeric_preprocessing="none",
                categorical_preprocessing="onehot",
                ordinal_preprocessing="ordinal",
            )),
            ("classifier", ExtraTreesClassifier(
                n_estimators=400, max_features="sqrt", min_samples_leaf=2,
                class_weight=None, random_state=42, n_jobs=4)),
        ])
        pipeline.fit(X[indices], y[indices])
        return float(np.mean(pipeline.predict(X_val) == y_val))

    return fit_and_score


def _text_fit_and_score(config, data_profile):
    """Frozen-encoder features when available, else word TF-IDF.

    The embedding family is what the pipeline actually selects on text tasks, so
    it is what a learning-curve slope should describe. Two things make this
    affordable: the encoder is cached on disk, and the embedding block is built
    once outside the fit loop.

    If the encoder or its cache is missing the function degrades to word TF-IDF
    and says so in ``used_representation``, because a probe that silently
    describes a different model is the failure this module already made once.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    from adapters.text_pair_baseline import load_text_csv

    feature_columns = data_profile["feature_columns"]
    target_column = data_profile["target_column"]
    label_mapping = data_profile.get("label_mapping")

    train_columns, y_train = load_text_csv(
        config.data["train"], feature_columns, target_column, label_mapping)
    val_columns, y_val = load_text_csv(
        config.data["validation"], feature_columns, target_column,
        label_mapping)

    # --- try the embedding representation first ---------------------------
    embeddings = None
    try:
        from adapters.text_embedding_logistic import (
            DEFAULT_MODEL, encode_texts, load_encoder, pair_features)
        encoder = load_encoder(DEFAULT_MODEL)
        train_emb = [encode_texts(encoder, column) for column in train_columns]
        val_emb = [encode_texts(encoder, column) for column in val_columns]
        if len(train_columns) == 2:
            dense_train = pair_features(*train_emb)
            dense_val = pair_features(*val_emb)
        else:
            dense_train, dense_val = train_emb[0], val_emb[0]
        embeddings = (dense_train, dense_val)
    except Exception:  # noqa: BLE001 - encoder optional; fall back below
        embeddings = None

    if embeddings is not None:
        def fit_and_score(indices, _X, _y, _X_val, _y_val):
            model = LogisticRegression(C=10.0, max_iter=5000,
                                       random_state=42)
            model.fit(embeddings[0][indices], y_train[indices])
            return float(np.mean(model.predict(embeddings[1]) == y_val))
        fit_and_score.used_representation = "frozen_embedding"
        return fit_and_score, y_train, y_val

    def fit_and_score(indices, _X, _y, _X_val, _y_val):
        # The vectorizer is fitted on the SUBSET's texts only: fitting it on all
        # rows and then subsetting the classifier would answer a question about
        # the classifier alone, not about the pipeline.
        subset_columns = [[column[i] for i in indices]
                          for column in train_columns]
        vectorizer = TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), min_df=2, max_df=0.98,
            max_features=50000, sublinear_tf=True)
        vectorizer.fit([text for column in subset_columns for text in column])
        if len(subset_columns) == 2:
            X_train = (vectorizer.transform(subset_columns[0])
                       - vectorizer.transform(subset_columns[1]))
            X_score = (vectorizer.transform(val_columns[0])
                       - vectorizer.transform(val_columns[1]))
        else:
            X_train = vectorizer.transform(subset_columns[0])
            X_score = vectorizer.transform(val_columns[0])
        model = LogisticRegression(max_iter=1000, C=1.0,
                                   random_state=42).fit(
            X_train, y_train[indices])
        return float(np.mean(model.predict(X_score) == y_val))

    fit_and_score.used_representation = "word_tfidf_fallback"
    return fit_and_score, y_train, y_val


def attach_learning_signal(config, data_profile):
    """Run the probe and fold its verdict into the profile.

    Always returns a profile. Any failure degrades to
    ``{"available": False, "reason": ...}`` rather than raising, because a
    diagnostic must never be able to stop a run.
    """
    profile = dict(data_profile)
    modality = profile.get("modality")

    if modality in UNSUPPORTED_REASONS:
        profile["learning_signal"] = {
            "available": False,
            "reason": UNSUPPORTED_REASONS[modality],
        }
        return profile

    try:
        if modality == "tabular":
            from superagent.tabular_data import load_tabular_split

            X, y = load_tabular_split(config, profile, "train")
            X_val, y_val = load_tabular_split(config, profile, "validation")
            result = probe_learning_signal(
                _tabular_fit_and_score(config, profile),
                X, y, X_val, y_val)
            representation = "extratrees"
        elif modality in {"text", "text_pair"}:
            fit_and_score, y, y_val = _text_fit_and_score(config, profile)
            result = probe_learning_signal(
                fit_and_score, None, y, None, y_val)
            representation = getattr(fit_and_score, "used_representation",
                                     "unknown")
        else:
            result = {"available": False,
                      "reason": f"no probe for modality {modality!r}"}
            representation = None
    except Exception as error:  # noqa: BLE001
        result = {"available": False,
                  "reason": f"probe failed: {type(error).__name__}: {error}"}
        representation = None

    if representation is not None:
        # Which estimator produced the slope. A slope describes the model it was
        # measured on; recording it prevents a future reader from assuming the
        # probe used the cheapest available baseline.
        result["probe_representation"] = representation

    profile["learning_signal"] = result
    return profile
