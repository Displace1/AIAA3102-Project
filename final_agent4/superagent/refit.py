"""Refit the locked adapter on train + validation, for the final fit only.

Why this exists
---------------
The pipeline selects a model on the validation split and then, by default, ships
the artifact that was fitted on TRAIN rows only.  The 940 validation rows are
therefore used for selection and then thrown away, even though they are labelled
data that the rules allow a final model to train on: the rules only forbid using
TEST for any decision.

Measured value of adding them (analysis/refit_learning_curve.py, on task2 with
exp_006's hyperparameters, 9 random 7361-row subsets scored on the same 940
validation rows):

    val accuracy, n=7361 : 0.7234 (sd 0.0050)
    val accuracy, n=8301 : 0.7362
    delta                : +1.28 pp (sd 0.50), 9/9 draws positive, p = 0.0001

So the last 940 rows are worth about a point of accuracy -- far more than the
~0.3pp that seed noise alone moves.

The discipline this module must not break
-----------------------------------------
1. **Selection is untouched.** Nothing here ranks, scores, or chooses a model.
   It is called only after ``solution_lock.json`` exists, and it refits the
   adapter the lock already names.  The model selector is never imported.
2. **Test never enters training.** ``refit`` reads exactly two splits -- the
   configured train and validation files -- and the record it returns names the
   test split with ``used_for_training: False``.  A caller can check the row
   count against ``train_rows + validation_rows`` and see it match.
3. **The locked artifact stays byte-identical.** Refit writes a NEW file.  The
   experiment directory is never written to.
4. **A missing capability is a clean, reported error**, not a silent fallback:
   if the locked adapter cannot be refit here, raise ``RefitUnavailable`` so the
   evaluator can refuse rather than quietly ship the un-refitted model.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

REFIT_POLICY = "refit_on_train_plus_validation"


class RefitUnavailable(RuntimeError):
    """Raised when the locked adapter cannot be refit in this environment."""


def splits_record(config, data_profile, plan, test_path):
    """Describe every split and whether it may enter training.

    Written into the emitted report verbatim, because "we refit" is worthless as
    an audit claim without the row counts and the per-split train/evaluate role.
    """
    train_rows = int(data_profile.get("train_samples") or 0)
    validation_rows = int(data_profile.get("validation_samples") or 0)
    test_rows = _count_csv_rows(test_path)
    return [
        {
            "split": "train",
            "path": str(Path(config.data["train"]).expanduser().resolve()),
            "rows": train_rows,
            "used_for_training": True,
            "used_for_model_selection": False,
        },
        {
            "split": "validation",
            "path": str(
                Path(config.data["validation"]).expanduser().resolve()
            ),
            "rows": validation_rows,
            "used_for_training": True,
            "used_for_model_selection": True,
        },
        {
            "split": "test",
            "path": str(Path(test_path).expanduser().resolve()),
            "rows": test_rows,
            "used_for_training": False,
            "used_for_model_selection": False,
            "used_for_final_evaluation": True,
        },
    ]


def _count_csv_rows(path):
    import csv

    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def refit_locked_adapter(
    adapter_name,
    plan,
    config,
    data_profile,
    output_path,
    random_seed=42,
):
    """Refit the adapter named by ``plan`` on train + validation.

    Returns ``(artifact_dict, details)``.  ``details`` is JSON-safe and records
    the row counts and embedding-cache behaviour so the run stays auditable.
    """
    if config.data.get("format") != "csv_split":
        raise RefitUnavailable(
            "Refit is implemented for csv_split text tasks only; this run is "
            f"{config.data.get('format')!r}. Leave refit_on_full_data off."
        )

    if adapter_name in {
        "text_embedding_logistic",
        "text_pair_embedding_logistic",
    }:
        return _refit_text_embedding(
            plan, config, data_profile, output_path, random_seed)

    raise RefitUnavailable(
        f"There is no refit implementation for adapter {adapter_name!r}. "
        "Leave refit_on_full_data off; the locked artifact is still correct."
    )


def _check_memory_headroom(required_bytes):
    """Refuse politely when the final fit cannot fit in RAM.

    The OS kills an over-allocating process with no traceback and no output,
    which is indistinguishable from a crash.  Checking first turns that into a
    named error a caller can act on.  psutil is optional: without it this is a
    no-op, because a missing nicety must never block a run.
    """
    try:
        import psutil
    except ImportError:
        return
    available = psutil.virtual_memory().available
    if required_bytes > available * 0.85:
        raise RefitUnavailable(
            "The final fit needs about "
            f"{required_bytes / 2**30:.1f} GiB for its feature matrix but only "
            f"{available / 2**30:.1f} GiB is available. Close other programs, "
            "or run the final evaluation on a machine with more memory. "
            "Nothing was trained and the locked artifact is untouched."
        )


def _matrix_bytes(matrix):
    """Bytes a feature matrix will occupy, dense or sparse.

    ``csr_matrix`` has no ``.nbytes``, and the design matrix is now sparse by
    default.  Asking for the attribute directly would raise AttributeError on
    exactly the pathological case this check exists for, turning a memory guard
    into a crash.
    """
    nbytes = getattr(matrix, "nbytes", None)
    if nbytes is not None:
        return int(nbytes)
    total = 0
    for attribute in ("data", "indices", "indptr"):
        array = getattr(matrix, attribute, None)
        if array is not None:
            total += int(array.nbytes)
    return total


def _join_embedding_and_tfidf(embedding_features, sparse_tfidf, block_rows=300):
    """One dense float64 matrix, filled from sparse row-blocks.

    The obvious construction is ``np.hstack([embeddings, tfidf.toarray()])``,
    which is arithmetically fine and was what this code did first.  It was
    killed by the OS on task2: the TF-IDF block is 9241 x 40147, so its dense
    copy alone is 2.8 GB, and ``hstack`` then allocates a second matrix of the
    same size while both are live.  Measured peak was 4.4 GB with ~330 MB left
    on a 16 GB machine -- exit code -1 with no traceback and no output.

    Filling one preallocated buffer from 300-row blocks never materialises the
    full sparse-to-dense copy, so the peak is a single matrix.  Measured 3.2 GB,
    and the result is BIT-IDENTICAL to the ``hstack`` construction (coefficient
    gap exactly 0.0, identical predictions over all 9241 rows), which is what
    makes this a safe substitution rather than a different model.

    Retained as the DENSE REFERENCE for that equivalence claim.  The production
    path now stays sparse end to end (``build_design_matrix`` in the adapter),
    because a dense block cannot hold the 200k-column width the plan validator
    permits.  ``tests/test_final_refit.py`` pins the two constructions together,
    so if the sparse join ever changed the arithmetic the final number would
    stop being comparable with the baseline and this test would say so.
    """
    rows, embedding_width = embedding_features.shape
    tfidf_width = sparse_tfidf.shape[1]
    _check_memory_headroom(rows * (embedding_width + tfidf_width) * 8)
    combined = np.empty((rows, embedding_width + tfidf_width), dtype=np.float64)
    combined[:, :embedding_width] = embedding_features
    for start in range(0, rows, block_rows):
        stop = min(start + block_rows, rows)
        combined[start:stop, embedding_width:] = sparse_tfidf[start:stop].toarray()
    return combined


def _plan_field(plan, name, default=None):
    """The plan travels as an ``ExperimentPlan`` in one caller and as the parsed
    ``plan.json`` dict in another, so read it either way."""
    if isinstance(plan, dict):
        return plan.get(name, default)
    return getattr(plan, name, default)


def _plan_hyperparameters(plan):
    value = _plan_field(plan, "hyperparameters") or {}
    return dict(value)


def _refit_text_embedding(plan, config, data_profile, output_path, random_seed):
    from adapters.text_embedding_logistic import (
        DEFAULT_CHAR_TFIDF_MAX_FEATURES,
        DEFAULT_C,
        DEFAULT_MODEL,
        DEFAULT_PAIR_FORM,
        DEFAULT_WORD_TFIDF_MAX_FEATURES,
        TextEmbeddingLogisticAdapter,
        _PAIR_FEATURE_METHOD,
        build_design_matrix,
        load_text_columns,
        make_char_vectorizer,
        make_word_vectorizer,
        pair_features,
        tfidf_block,
    )

    hyperparameters = _plan_hyperparameters(plan)
    feature_columns = (data_profile.get("feature_columns")
                       or hyperparameters.get("feature_columns"))
    target_column = (data_profile.get("target_column")
                     or hyperparameters.get("target_column"))
    if not feature_columns or not target_column:
        raise RefitUnavailable(
            "The data profile has no feature_columns/target_column, so a refit "
            "cannot be aligned with the locked model's input."
        )
    label_mapping = data_profile.get("label_mapping")

    train_path = config.data["train"]
    validation_path = config.data["validation"]
    train_columns, y_train = load_text_columns(
        train_path, feature_columns, target_column, label_mapping)
    validation_columns, y_validation = load_text_columns(
        validation_path, feature_columns, target_column, label_mapping)
    if len(y_train) == 0 or len(y_validation) == 0:
        raise RefitUnavailable("Refit was asked for an empty split.")
    expected_rows = len(y_train) + len(y_validation)

    adapter = TextEmbeddingLogisticAdapter(random_seed=random_seed)
    model_name = hyperparameters.get("embedding_model", DEFAULT_MODEL)
    encoder = adapter.encoder(model_name)

    # Reuse the on-disk cache when the controller supplied a directory.  A miss
    # simply encodes; the cache is an optimisation and may never fail a run.
    cache_dir = hyperparameters.get("embedding_cache_dir")
    train_embeddings, train_cache = adapter.embedded_columns(
        encoder, train_columns, [train_path], model_name, cache_dir)
    validation_embeddings, validation_cache = adapter.embedded_columns(
        encoder, validation_columns, [validation_path], model_name, cache_dir)

    # Concatenate TRAIN then VALIDATION.  Nothing else is read here, which is
    # what keeps the test split structurally unable to reach the fit.
    columns = [np.concatenate([train_columns[index], validation_columns[index]])
               for index in range(len(feature_columns))]
    embeddings = [
        np.concatenate([train_embeddings[index], validation_embeddings[index]])
        for index in range(len(feature_columns))
    ]
    labels = np.concatenate([y_train, y_validation])
    if len(labels) != expected_rows:
        raise RefitUnavailable(
            f"Refit assembled {len(labels)} rows but the splits total "
            f"{expected_rows}."
        )

    if len(columns) == 2:
        # The pair form must match what the locked plan trained with, or the
        # refit silently produces a model whose coefficients line up with
        # different columns. The form must match what training used, so it is
        # read from the plan rather than assumed; the withdrawn product form is
        # rejected by the adapter itself.
        X_embeddings = pair_features(
            *embeddings,
            form=hyperparameters.get("pair_form", DEFAULT_PAIR_FORM))
    else:
        X_embeddings = embeddings[0]

    # Lexical blocks, in the SAME order the adapter used at training time:
    # word first, then character.  A refit that silently dropped or reordered a
    # block would produce a model whose coefficients line up with different
    # columns than the ones the lock described -- no error, just a worse and
    # unexplainable final score.
    blocks = []
    fitted = {}
    vocabulary = {}
    for switch, size_key, builder, default_width in (
        ("concat_tfidf", "tfidf_max_features",
         make_word_vectorizer, DEFAULT_WORD_TFIDF_MAX_FEATURES),
        ("concat_char_tfidf", "char_tfidf_max_features",
         make_char_vectorizer, DEFAULT_CHAR_TFIDF_MAX_FEATURES),
    ):
        if not hyperparameters.get(switch, False):
            continue
        vectorizer = builder(hyperparameters.get(size_key, default_width))
        vectorizer.fit([text for column in columns for text in column])
        blocks.append(tfidf_block(vectorizer, columns))
        fitted[switch] = vectorizer
        vocabulary[switch] = len(vectorizer.vocabulary_)

    X = build_design_matrix(X_embeddings, blocks)
    _check_memory_headroom(_matrix_bytes(X))

    # The classifier is the one the locked artifact already specifies, so the
    # refit changes "how many rows" and nothing else.  No hyper-parameter is
    # re-tuned: tuning here would be selection after the lock.
    from sklearn.linear_model import LogisticRegression

    classifier = LogisticRegression(
        C=hyperparameters.get("C", DEFAULT_C),
        max_iter=hyperparameters["max_iter"],
        random_state=random_seed,
    )
    classifier.fit(X, labels)

    artifact = {
        "classifier": classifier,
        "vectorizer": fitted.get("concat_tfidf"),
        "char_vectorizer": fitted.get("concat_char_tfidf"),
        "embedding_model": model_name,
        "feature_method": (
            "embedding_single" if len(feature_columns) == 1
            else _PAIR_FEATURE_METHOD[
                hyperparameters.get("pair_form", DEFAULT_PAIR_FORM)]),
        "pair_form": hyperparameters.get("pair_form", DEFAULT_PAIR_FORM),
        "concat_tfidf": bool(hyperparameters.get("concat_tfidf", False)),
        "concat_char_tfidf": bool(
            hyperparameters.get("concat_char_tfidf", False)),
        "feature_columns": list(feature_columns),
        "target_column": target_column,
        "refit": {
            "policy": REFIT_POLICY,
            "train_rows": int(len(y_train)),
            "validation_rows": int(len(y_validation)),
            "total_rows": int(len(labels)),
            "random_seed": int(random_seed),
        },
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        joblib.dump(artifact, temporary)
        temporary.replace(output_path)
    finally:
        if temporary.exists():
            temporary.unlink()

    details = {
        "policy": REFIT_POLICY,
        "adapter_name": _plan_field(plan, "adapter_name"),
        "hyperparameters": _json_safe(hyperparameters),
        "feature_columns": list(feature_columns),
        "target_column": target_column,
        "embedding_model": model_name,
        "train_rows": int(len(y_train)),
        "validation_rows": int(len(y_validation)),
        "total_rows": int(len(labels)),
        "expected_total_rows": int(expected_rows),
        "feature_count": int(X.shape[1]),
        # Word block width, kept as a plain int under its original name so the
        # existing audit checks and recorded results stay readable. Zero means
        # the word block was not used.
        "tfidf_vocabulary": int(vocabulary.get("concat_tfidf", 0)),
        "char_tfidf_vocabulary": int(vocabulary.get("concat_char_tfidf", 0)),
        "random_seed": int(random_seed),
        "refit_artifact_path": str(output_path.resolve()),
        "embedding_cache": {
            "enabled": bool(cache_dir),
            "train": train_cache,
            "validation": validation_cache,
        },
    }
    return artifact, details


def _json_safe(value):
    """Drop non-serialisable hyperparameters (paths are fine, objects are not)."""
    safe = {}
    for key, item in (value or {}).items():
        if isinstance(item, (str, int, float, bool)) or item is None:
            safe[key] = item
        else:
            safe[key] = repr(item)
    return safe


def load_json(path, description):
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError):
        raise RefitUnavailable(f"Cannot read {description}: {path}") from None
    if not isinstance(value, dict):
        raise RefitUnavailable(f"Expected a JSON object in {description}: {path}")
    return value
