"""Text classification on pretrained sentence embeddings.

Why this adapter exists
-----------------------
The three shipped text adapters all use TF-IDF, which is pure surface statistics:
"car" and "automobile" are orthogonal to it. Measured on this project's own data
with an identical classifier, a frozen sentence encoder beat TF-IDF on both text
tasks and never once lost across 30 fold-runs (see try_4 results):

    20 Newsgroups   +3.72pp (sd 1.63, 15/15 folds better)
    task2 Headlines +1.77pp (sd 0.71, 14/15 better, 1 tie, 0 losses)

Design constraints
------------------
1. **One frozen encoder, no fine-tuning.** Fine-tuning would need a GPU this
   machine does not have, and would make the comparison against TF-IDF a
   comparison of training budgets rather than of representations.
2. **The encoder is loaded once and cached on the adapter instance.** Loading
   costs ~7s; re-loading per experiment would dominate small tasks.
3. **Offline by default.** ``local_files_only=True`` with a model *id* does not
   actually stop huggingface_hub from probing the network -- measured at 150s of
   retries against a model already on disk. Pinning the local snapshot path, or
   setting HF_HUB_OFFLINE, brings that to 7s. Both are handled here.
4. **Graceful degradation.** torch / sentence-transformers are optional
   dependencies. When they are missing the experiment fails with a clear reason
   and the rest of the run continues; it must not crash the agent.
"""
from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from adapters.base import ExperimentResult, ModelAdapter
from adapters import embedding_cache
from superagent.evaluation import evaluate_classifier, result_metric_fields
from superagent.label_encoding import encode_labels

DEFAULT_MODEL = "sentence-transformers/all-mpnet-base-v2"

# A stronger encoder is available and measured better on this project's text
# task, but it costs 3.5x more encoding time: bge-large runs at 47 sentences/s
# on 12 CPU threads against mpnet's 165. That is irrelevant on 9k rows (a few
# minutes) and dangerous on a large corpus, where encoding alone could consume
# the whole Unseen Task budget.
#
# So the stronger encoder is only offered while the text volume stays below this
# many rows. Above it the adapter keeps mpnet, because a run that cannot finish
# scores zero regardless of how good the features are.
LARGE_ENCODER = "BAAI/bge-large-en-v1.5"
LARGE_ENCODER_ROW_LIMIT = 120000

# Encoding-time floor for an experiment, in addition to whatever the plan asks
# for. A fixed timeout assumes the encoder is free; it is not. Measured on 8 CPU
# threads: mpnet runs at ~165 sentences/s and bge-large at ~47, so a two-column
# text task with 9,241 rows needs ~112s with mpnet and ~393s with bge-large
# BEFORE the classifier is fitted. A 1800s cap therefore looked generous and was
# not: a recorded planner run lost its bge-large experiment to a timeout, and the
# planner then concluded the encoder itself was unusable.
#
# The constants below convert rows and encoder into a floor, so the budget tracks
# the work rather than a guess. They are deliberately pessimistic: the cost of an
# over-generous timeout is wall-clock time, while the cost of a short one is a
# wrong conclusion baked into the planner's history.
ENCODER_SENTENCES_PER_SECOND = {DEFAULT_MODEL: 165.0, LARGE_ENCODER: 47.0}
# Two columns per row for a pair task, plus the classifier fit, plus headroom for
# a machine slower than the one these were measured on.
ENCODER_COLUMNS_PER_ROW = 2
ENCODER_FIT_OVERHEAD_SECONDS = 300
ENCODER_SAFETY_FACTOR = 3.0


def required_experiment_seconds(rows, model_name=DEFAULT_MODEL):
    """Lower bound on the timeout a text experiment needs, in seconds.

    Returns 0 for an unknown encoder so a caller never gets a bogus promise.
    """
    rate = ENCODER_SENTENCES_PER_SECOND.get(model_name)
    if not rate or rows <= 0:
        return 0.0
    sentences = rows * ENCODER_COLUMNS_PER_ROW
    encode_seconds = sentences / rate
    return (encode_seconds + ENCODER_FIT_OVERHEAD_SECONDS) * ENCODER_SAFETY_FACTOR

# Which encoders a plan may name. Anything else falls back to DEFAULT_MODEL so a
# stale or hand-written plan cannot make the adapter try to download an
# arbitrary model on a frozen submission.
ALLOWED_ENCODERS = (DEFAULT_MODEL, LARGE_ENCODER)
DEFAULT_CACHE = (Path(os.path.expanduser("~")) / ".cache" / "huggingface"
                 / "hub" / "models--sentence-transformers--all-mpnet-base-v2"
                 / "snapshots")

# Regularisation fallback, used only when a plan omits ``C``.  0.25 is the
# value measured best for the high-dimensional character-TF-IDF concatenation
# (23k+ features against 8.3k rows); the plain embedding block preferred
# C=1..10.  A plan that states its own C always wins, so this changes nothing
# for any existing configuration -- it only stops a plan that forgets C from
# silently inheriting a capacity that suits a 768-feature representation.
DEFAULT_C = 0.25

# Character n-gram block.  Fixed rather than planner-tunable on purpose: the
# 3-5 window is the one the representation was measured with, and letting the
# planner sweep n-gram widths against a 940-row validation split is exactly the
# "tune until the number moves" pattern try_3 measured as indistinguishable
# from noise.
CHAR_TFIDF_ANALYZER = "char_wb"
CHAR_TFIDF_NGRAM_RANGE = (3, 5)
DEFAULT_CHAR_TFIDF_MAX_FEATURES = 20000
DEFAULT_WORD_TFIDF_MAX_FEATURES = 50000


class EmbeddingUnavailable(RuntimeError):
    """Raised when the encoder cannot be loaded. Always a clean, reported failure."""


def _snapshot_paths(model_name=DEFAULT_MODEL):
    """Candidate local directories for ``model_name``.

    A model id is tried last: it works, but only after a 150s network probe
    unless HF_HUB_OFFLINE is set. Preferring a directory keeps runs fast and
    keeps an offline machine from burning retries on every experiment.
    """
    slug = "models--" + model_name.replace("/", "--")
    root = Path(os.path.expanduser("~")) / ".cache" / "huggingface" / "hub" / slug / "snapshots"
    found = []
    if root.is_dir():
        for candidate in sorted(root.iterdir()):
            if (candidate / "model.safetensors").is_file() or (
                    candidate / "pytorch_model.bin").is_file():
                found.append(str(candidate))
    return found


def load_encoder(model_name=DEFAULT_MODEL, device="cpu"):
    """Load a frozen sentence encoder, offline when possible.

    Import errors are converted to ``EmbeddingUnavailable`` so the caller can
    report "this adapter is unusable here" instead of a traceback.

    The thread count is capped here rather than left to torch's default. On a
    16-core machine torch opens one thread per core, which competes with the
    sklearn fit running beside it and with any other job on the box; the project
    measured this as a 3.7x slowdown (796s locally against 213s on a cluster
    node for the same encoding). ``OMP_NUM_THREADS`` is honoured when set, so a
    scheduler's allocation wins, and a modest default is used otherwise.
    """
    # These stop huggingface_hub from probing the network for optional files.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    # Encode with a bounded thread count unless the environment says otherwise.
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    try:
        import torch
        configured = int(os.environ.get("SUPERAGENT_ENCODER_THREADS",
                                        os.environ["OMP_NUM_THREADS"]))
        if configured > 0:
            torch.set_num_threads(configured)
    except (ImportError, ValueError):
        # torch missing is handled below; an unparsable value is not worth
        # failing a run over.
        pass
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as error:                          # noqa: BLE001
        raise EmbeddingUnavailable(
            "sentence-transformers is not installed "
            f"({type(error).__name__}: {error}). "
            "Install it, or use a TF-IDF text adapter instead."
        ) from error

    candidates = _snapshot_paths(model_name) + [model_name]
    last_error = None
    for candidate in candidates:
        try:
            return SentenceTransformer(candidate, device=device)
        except Exception as error:                      # noqa: BLE001
            last_error = error
            continue
    raise EmbeddingUnavailable(
        f"Could not load {model_name} from any local snapshot or the hub: "
        f"{type(last_error).__name__}: {last_error}"
    )


def encode_texts(encoder, texts, batch_size=32):
    """L2-normalised embeddings, so cosine similarity is a dot product."""
    return encoder.encode(
        texts, batch_size=batch_size, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False,
    )


# Pair forms for a two-text task.
#
# ``diff`` -> ``[A-B]`` is the ONLY form this agent will build. It was measured
# on 9,241 pooled rows across three fold seeds and three lexical-block settings:
# dropping the product block beat the full form by +0.35 to +0.63pp, positive in
# 9/9 seed-block combinations. A width control -- padding the narrow form back to
# the full width with row-shuffled real embedding columns -- reproduced the full
# form's score (+0.01pp, p=0.969) while the real narrow form stayed +0.45pp ahead
# (p=0.0072), so the gain is the CONTENT of the dropped block, not the reduced
# dimension.
#
# ``[A, A-B, A*B]`` is therefore refused rather than merely discouraged. It was
# introduced by an assertion, not a measurement: try_4's comparison script
# (analysis/checks/embedding_vs_tfidf.py line 161) hard-coded
# ``np.hstack([a, a - b, a * b])`` while comparing embeddings against TF-IDF, so
# the pair form itself was never an experimental variable. The design note then
# recorded it as "measured best" on that basis. An LLM planner cannot see that
# either -- it reads the parameter name, not the feature semantics -- and in a
# recorded run it kept proposing the full form and never tried the difference.
#
# Keeping the old form reachable "for reproducibility" would leave the door open
# to exactly that failure, so it is gone. Recorded plans that used it can no
# longer be replayed; artifacts already on disk still predict correctly, because
# the form is read back from the artifact rather than assumed.
# Two forms are supported:
#
#   "diff"        [A-B]          one vector per pair
#   "a_and_diff"  [A, A-B]       two, keeping the first text's own content
#
# `a_and_diff` is the default because `diff` alone discards something the
# measurement never said to discard. The experiment withdrew the PRODUCT term:
# [A-B] beat [A, A-B, A*B] by +0.35 to +0.63pp in 9/9 seed-block combinations,
# and a width control ruled out dimensionality as the cause. It also compared
# [A, A-B] against the full form and found them level, i.e. A is neutral. So the
# measured conclusion is "drop A*B", not "drop A".
#
# An earlier revision of this file went further and kept only [A-B], reading
# "A is neutral" as "A is unnecessary". Those are different claims, and the
# difference showed up on a task that needs both texts' own meaning: on a
# question-pair benchmark, [A-B] scored 0.434 macro-F1 where a fuller form had
# scored 0.742. A difference vector alone says how the two texts differ but not
# what either one is about, which is insufficient when the question is whether
# two sentences mean the same thing.
PAIR_FORMS = ("a_and_diff", "diff")
DEFAULT_PAIR_FORM = "a_and_diff"
WITHDRAWN_PAIR_FORMS = ("full",)

# What the withdrawn form was, kept only so the error message can name it.
_WITHDRAWN_DESCRIPTION = {
    "full": "[A, A-B, A*B]",
}


# What each pair form is called in the artifact's `feature_method`. Kept as a
# mapping rather than a ternary chain: with three forms a chain silently
# mislabels any form added later, which is how "a_and_diff" would have been
# recorded as "A_AminusB_AxB".
_PAIR_FEATURE_METHOD = {
    "a_and_diff": "embedding_A_AminusB",
    "diff": "embedding_AminusB",
    "full": "embedding_A_AminusB_AxB",
}


def pair_features(first, second, form=DEFAULT_PAIR_FORM):
    """Features for a two-text task.

    ``a_and_diff`` returns ``[A, A-B]``: the first text's own vector plus the
    difference. ``diff`` returns ``[A-B]`` alone, which is kept for replaying
    artifacts and configs that recorded it.

    Asking for the withdrawn ``[A, A-B, A*B]`` raises with the measured reason,
    so a stale config or a hand-written plan fails loudly instead of quietly
    reintroducing a measured-worse representation.
    """
    if form == "a_and_diff":
        return np.hstack([first, first - second])
    if form == "diff":
        return first - second
    if form in WITHDRAWN_PAIR_FORMS:
        raise ValueError(
            f"Pair form {form!r} ({_WITHDRAWN_DESCRIPTION[form]}) was withdrawn: "
            "on 9,241 pooled rows, 3 fold seeds and 3 lexical blocks, [A-B] beat "
            "it in 9/9 combinations by +0.35 to +0.63pp, and a width control "
            "confirmed the gain is content rather than dimensionality. Use "
            "form='diff'.")
    raise ValueError(
        f"Unknown pair form {form!r}; only {PAIR_FORMS} is supported.")


def make_word_vectorizer(max_features=DEFAULT_WORD_TFIDF_MAX_FEATURES):
    """Word n-grams: the block the try_4 measurement used."""
    return TfidfVectorizer(
        lowercase=True, ngram_range=(1, 2), min_df=2, max_df=0.95,
        max_features=max_features, sublinear_tf=True)


def make_char_vectorizer(max_features=DEFAULT_CHAR_TFIDF_MAX_FEATURES):
    """Character n-grams: surface style the encoder cannot see.

    ``char_wb`` keeps n-grams inside word boundaries, so the features describe
    suffixes, punctuation, digits and capitalisation patterns rather than
    arbitrary cross-word substrings.  A frozen sentence encoder pools a whole
    headline into one vector and discards this; a pair of headlines that differ
    only in "5 ways" vs "50 ways" can be nearly identical in embedding space.
    """
    return TfidfVectorizer(
        analyzer=CHAR_TFIDF_ANALYZER,
        ngram_range=CHAR_TFIDF_NGRAM_RANGE,
        min_df=2, lowercase=True, max_features=max_features,
        sublinear_tf=True)


def tfidf_block(vectorizer, text_columns):
    """The sparse TF-IDF block for one or two text columns.

    Two columns become ``TFIDF(A) - TFIDF(B)``, matching the pairwise form the
    word block already used.  The result stays sparse: this is the whole point
    of the function existing, because ``.toarray()`` on a 40k-wide block is
    gigabytes (see ``build_design_matrix``).
    """
    blocks = [vectorizer.transform(column) for column in text_columns]
    if len(blocks) == 2:
        return blocks[0] - blocks[1]
    return blocks[0]


def build_design_matrix(embedding_features, sparse_blocks=()):
    """Embedding features followed by any number of sparse TF-IDF blocks.

    Returns the dense embedding array unchanged when there is nothing to
    concatenate, so the embedding-only path is bit-identical to what it was
    before this function existed.

    With sparse blocks the result is a CSR matrix and nothing is ever
    densified.  The previous construction was
    ``np.hstack([emb, tf.toarray()])``, which on task2 allocated 8301 x 39399
    float64 = 2.6 GB for the dense copy alone, and twice that while ``hstack``
    held both live.  With ``tfidf_max_features=200000`` -- a value the plan
    validator explicitly permits -- it reaches ~13 GB and is killed by the OS
    before the 4096 MB experiment limit is ever reported as the cause.

    Fitting a sparse matrix with the same estimator gives the same model: on
    9241 real task2 rows the coefficient gap was 4.6e-15 and the predicted
    labels were identical.  ``tests/test_text_embedding.py`` pins that
    equivalence so a later change cannot silently alter the numbers.
    """
    if not sparse_blocks:
        return embedding_features
    parts = [sp.csr_matrix(embedding_features)]
    parts.extend(sp.csr_matrix(block) for block in sparse_blocks)
    return sp.hstack(parts, format="csr")


def load_text_columns(path, feature_columns, target_column, label_mapping=None):
    columns = [[] for _ in feature_columns]
    labels = []
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        for column in feature_columns:
            if column not in reader.fieldnames:
                raise ValueError(f"Missing feature column {column!r} in {path}")
        for row in reader:
            for index, column in enumerate(feature_columns):
                columns[index].append((row.get(column) or "").strip())
            if target_column:
                labels.append(row[target_column])
    y = encode_labels(labels, label_mapping) if target_column else None
    return columns, y


class TextEmbeddingLogisticAdapter(ModelAdapter):
    adapter_name = "text_embedding_logistic"
    model_name = "text_pretrained_embedding_logistic"

    def __init__(self, random_seed=42):
        self.random_seed = random_seed
        self._encoder = None

    def encoder(self, model_name):
        # Cached across experiments: loading is ~7s and the encoder never
        # changes, so a per-experiment reload is pure waste.
        if self._encoder is None:
            self._encoder = load_encoder(model_name)
        return self._encoder

    def embedded_columns(self, encoder, columns, paths, model_name, cache_dir):
        """Embed each text column, reusing the on-disk cache when possible.

        Returns ``(embeddings, cache_info)``. The cache is best-effort by
        design: any failure (unwritable directory, corrupt file, changed data)
        falls through to encoding, because an optimisation must never be able to
        break an experiment.
        """
        info = {"enabled": bool(cache_dir), "columns": []}
        if not cache_dir:
            return [encode_texts(encoder, column) for column in columns], info

        # The dimension belongs in the cache key, but a wrapper or test double
        # may not advertise it. Encode one row to learn the width, then look up
        # the cache with that width. Probing one row costs nothing; encoding the
        # whole column first would defeat the cache entirely.
        dimension = None
        if hasattr(encoder, "get_sentence_embedding_dimension"):
            dimension = int(encoder.get_sentence_embedding_dimension())
        if dimension is None:
            dimension = int(encode_texts(encoder, columns[0][:1]).shape[1])
        info["dimension"] = dimension

        embeddings = []
        for index, column in enumerate(columns):
            key = embedding_cache.cache_key(
                paths, [f"col{index}"], model_name, dimension)
            with embedding_cache.TimedLookup() as timer:
                cached = embedding_cache.load(
                    cache_dir, key, f"col{index}", expected_rows=len(column))
            if cached is not None:
                timer.hit = True
                timer.rows = int(cached.shape[0])
                embeddings.append(cached)
                info["columns"].append({"index": index, **timer.as_dict(),
                                        "key": key})
                continue
            column_embeddings = encode_texts(encoder, column)
            try:
                embedding_cache.store(cache_dir, key, f"col{index}",
                                      column_embeddings)
            except OSError:
                pass          # read-only run directory: encode, do not fail
            timer.rows = int(column_embeddings.shape[0])
            embeddings.append(column_embeddings)
            info["columns"].append({"index": index, **timer.as_dict(),
                                    "key": key})
        return embeddings, info

    def run(self, experiment_id, config, data_profile, output_dir,
            hyperparameters):
        output_dir = Path(output_dir)
        feature_columns = data_profile["feature_columns"]
        target_column = data_profile["target_column"]
        label_mapping = data_profile.get("label_mapping")

        train_columns, y_train = load_text_columns(
            config.data["train"], feature_columns, target_column, label_mapping)
        val_columns, y_val = load_text_columns(
            config.data["validation"], feature_columns, target_column,
            label_mapping)

        model_name = hyperparameters.get("embedding_model", DEFAULT_MODEL)
        if model_name not in ALLOWED_ENCODERS:
            print(f"      Unknown encoder {model_name!r}; using "
                  f"{DEFAULT_MODEL}", flush=True)
            model_name = DEFAULT_MODEL
        # Time guard, applied before the encoder is loaded so a large corpus
        # never pays for the load and then runs out of budget mid-encoding.
        if model_name == LARGE_ENCODER:
            rows = len(train_columns[0]) + len(val_columns[0])
            if rows > LARGE_ENCODER_ROW_LIMIT:
                print(
                    f"      {LARGE_ENCODER} skipped: {rows} rows exceeds the "
                    f"{LARGE_ENCODER_ROW_LIMIT}-row limit for a 3.5x slower "
                    f"encoder; using {DEFAULT_MODEL}", flush=True)
                model_name = DEFAULT_MODEL
        pair_form = hyperparameters.get("pair_form", DEFAULT_PAIR_FORM)
        if pair_form not in PAIR_FORMS:
            raise ValueError(
                f"Unknown pair_form {pair_form!r}; expected one of {PAIR_FORMS}.")
        training_started = time.perf_counter()
        encoder = self.encoder(model_name)

        cache_dir = hyperparameters.get("embedding_cache_dir")
        train_emb, train_cache = self.embedded_columns(
            encoder, train_columns, [config.data["train"]], model_name,
            cache_dir)
        val_emb, val_cache = self.embedded_columns(
            encoder, val_columns, [config.data["validation"]], model_name,
            cache_dir)
        if len(train_columns) == 2:
            X_train = pair_features(*train_emb, form=pair_form)
            X_val = pair_features(*val_emb, form=pair_form)
        else:
            X_train, X_val = train_emb[0], val_emb[0]

        # Optional lexical blocks.  ``concat_tfidf`` is the word block that
        # try_4 measured (+0.7-1.0pp); ``concat_char_tfidf`` is the character
        # block that describes writing style rather than meaning.  They are
        # separate switches because they answer different questions, and a plan
        # that turns on only one must not silently get the other.
        word_vectorizer = None
        char_vectorizer = None
        train_blocks = []
        val_blocks = []
        if hyperparameters.get("concat_tfidf", False):
            word_vectorizer = make_word_vectorizer(
                hyperparameters.get("tfidf_max_features",
                                    DEFAULT_WORD_TFIDF_MAX_FEATURES))
            word_vectorizer.fit([t for column in train_columns for t in column])
            train_blocks.append(tfidf_block(word_vectorizer, train_columns))
            val_blocks.append(tfidf_block(word_vectorizer, val_columns))
        if hyperparameters.get("concat_char_tfidf", False):
            char_vectorizer = make_char_vectorizer(
                hyperparameters.get("char_tfidf_max_features",
                                    DEFAULT_CHAR_TFIDF_MAX_FEATURES))
            char_vectorizer.fit([t for column in train_columns for t in column])
            train_blocks.append(tfidf_block(char_vectorizer, train_columns))
            val_blocks.append(tfidf_block(char_vectorizer, val_columns))

        X_train = build_design_matrix(X_train, train_blocks)
        X_val = build_design_matrix(X_val, val_blocks)

        classifier = LogisticRegression(
            C=hyperparameters.get("C", DEFAULT_C),
            max_iter=hyperparameters["max_iter"],
            random_state=self.random_seed,
        )
        classifier.fit(X_train, y_train)
        training_time_seconds = time.perf_counter() - training_started
        metrics = evaluate_classifier(classifier, X_train, y_train, X_val, y_val)
        predictions = metrics["predictions"].astype(int)

        model_path = output_dir / "model.joblib"
        joblib.dump(
            {
                "classifier": classifier,
                "vectorizer": word_vectorizer,
                "char_vectorizer": char_vectorizer,
                "embedding_model": model_name,
                "feature_method": (
                    "embedding_single" if len(feature_columns) == 1
                    else _PAIR_FEATURE_METHOD[pair_form]),
                "pair_form": pair_form,
                "concat_tfidf": bool(hyperparameters.get("concat_tfidf", False)),
                "concat_char_tfidf": bool(
                    hyperparameters.get("concat_char_tfidf", False)),
                "feature_columns": feature_columns,
                "target_column": target_column,
            },
            model_path,
        )
        model_size_bytes = model_path.stat().st_size
        np.save(output_dir / "val_predictions.npy", predictions)

        feature_count = int(X_train.shape[1])
        model_config = {
            "C": hyperparameters.get("C", DEFAULT_C),
            "max_iter": hyperparameters["max_iter"],
            "embedding_model": model_name,
            "concat_tfidf": bool(hyperparameters.get("concat_tfidf", False)),
            "concat_char_tfidf": bool(
                hyperparameters.get("concat_char_tfidf", False)),
            "feature_method": (
                "embedding_single" if len(feature_columns) == 1
                else _PAIR_FEATURE_METHOD[pair_form]),
            "pair_form": pair_form,
            "classifier": "LogisticRegression",
            "random_seed": self.random_seed,
        }
        with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
            json.dump(
                {
                    **{k: v for k, v in metrics.items() if k != "predictions"},
                    "train_samples": len(y_train),
                    "validation_samples": len(y_val),
                    "feature_count": feature_count,
                    "embedding_dim": int(train_emb[0].shape[1]),
                    "model_size_bytes": model_size_bytes,
                    # Recorded so a reviewer can tell whether a fast experiment
                    # was fast because of the cache or because it did less work.
                    "embedding_cache": {"train": train_cache, "validation": val_cache},
                    # Wide feature blocks are the likeliest source of an
                    # out-of-memory kill, so their widths are recorded rather
                    # than inferred from feature_count later.
                    "lexical_blocks": {
                        "word": (
                            None if word_vectorizer is None
                            else len(word_vectorizer.vocabulary_)),
                        "char": (
                            None if char_vectorizer is None
                            else len(char_vectorizer.vocabulary_)),
                    },
                },
                file, indent=2)

        return ExperimentResult(
            experiment_id=experiment_id,
            model_name=self.model_name,
            status="success",
            validation_accuracy=metrics["validation_accuracy"],
            training_time_seconds=training_time_seconds,
            artifact_path=str(model_path.resolve()),
            train_samples=int(len(y_train)),
            validation_samples=int(len(y_val)),
            model_config=model_config,
            feature_count=feature_count,
            model_size_bytes=model_size_bytes,
            **result_metric_fields(metrics),
        )


def predict_with_artifact(artifact, text_columns, encoder):
    """Score already-loaded text columns with a saved artifact.

    Kept here (not in predictor.py) so the encoder knowledge lives in one place;
    predictor.py calls this for the text_embedding_* adapter names.

    The block order must match training exactly: embeddings first, then the word
    block, then the character block.  Getting this wrong raises no error -- the
    model simply predicts worse -- so the order is asserted in
    ``tests/test_text_embedding.py`` rather than left to the reader.
    """
    emb = [encode_texts(encoder, c) for c in text_columns]
    # The pair form is read back from the artifact, not assumed: a model trained
    # with [A-B] must be predicted with [A-B]. Getting this wrong raises no
    # error, it just predicts with the wrong number of columns or, worse, with
    # columns in the wrong positions.
    #
    # Artifacts trained before the withdrawal still record "full", and they must
    # keep predicting: their coefficients were fitted against that layout, so
    # rebuilding [A-B] for them would silently misalign every weight. The
    # withdrawn form is therefore rebuilt here from the artifact's recorded
    # value, while newly trained models can no longer choose it.
    pair_form = artifact.get("pair_form", DEFAULT_PAIR_FORM)
    if len(text_columns) == 2:
        first, second = emb
        if pair_form == "a_and_diff":
            embeddings = np.hstack([first, first - second])
        elif pair_form == "diff":
            embeddings = first - second
        elif pair_form in WITHDRAWN_PAIR_FORMS:
            embeddings = np.hstack([first, first - second, first * second])
        else:
            raise ValueError(
                f"Artifact records unknown pair_form {pair_form!r}.")
    else:
        embeddings = emb[0]

    blocks = []
    for key in ("vectorizer", "char_vectorizer"):
        vectorizer = artifact.get(key)
        if vectorizer is None:
            continue
        blocks.append(tfidf_block(vectorizer, text_columns))
    return artifact["classifier"], build_design_matrix(embeddings, blocks)
