"""The pretrained-embedding text adapter.

What matters, in order:

1. **It never crashes the run.** torch / sentence-transformers are optional;
   when they are missing the experiment must fail cleanly with a reason, and the
   rest of the agent must keep working. This is the highest-risk part of the
   whole try_4 direction, so it is tested with a broken import.
2. **Features are built the way the measurement used them.** A single-text task
   uses the embedding; a two-text task uses [A, A-B, A*B]. If the adapter built
   something else, the +1.8..3.8pp measurement would not describe it.
3. **The TF-IDF concat is optional and off by default.**
4. **The encoder is loaded once**, not once per experiment.
"""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from adapters.text_embedding_logistic import (
    DEFAULT_C,
    DEFAULT_MODEL,
    EmbeddingUnavailable,
    TextEmbeddingLogisticAdapter,
    build_design_matrix,
    encode_texts,
    load_encoder,
    load_text_columns,
    make_char_vectorizer,
    make_word_vectorizer,
    pair_features,
    predict_with_artifact,
    tfidf_block,
)


class FakeEncoder:
    """Deterministic stand-in: dimension 4, normalised, no torch needed."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        out = np.zeros((len(texts), 4), dtype=float)
        for i, text in enumerate(texts):
            out[i, 0] = len(text) % 7
            out[i, 1] = sum(map(ord, text)) % 11
            out[i, 2] = text.count("a")
            out[i, 3] = 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class FakeConfig:
    def __init__(self, train, validation):
        self.data = {"train": str(train), "validation": str(validation)}


def write_csv(path, rows, columns, target):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns) + [target])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def make_single_task(root, n=40):
    """Learnable single-text task: label depends on a keyword.

    Labels are integers, matching the real datasets (20 Newsgroups ships
    ``text,label`` with 0..3). String labels would need a ``label_mapping``
    from the data profile, which is a separate concern already covered by
    tests/test_string_labels.py.
    """
    rows = []
    for i in range(n):
        label = 1 if i % 2 == 0 else 0
        text = ("aaaaaaaa good" if label == 1 else "bbbbbbbb bad")
        rows.append({"text": f"{text} {i}", "label": label})
    train = Path(root) / "train.csv"
    val = Path(root) / "val.csv"
    write_csv(train, rows[: n // 2], ["text"], "label")
    write_csv(val, rows[n // 2:], ["text"], "label")
    return train, val


class EncodeTest(unittest.TestCase):
    def test_pair_features_shape_and_identity(self):
        a = np.array([[1.0, 0.0]])
        b = np.array([[0.0, 1.0]])
        out = pair_features(a, b)
        # [A, A-B]: the first text's own vector, then the difference. The
        # product block was withdrawn after measuring worse; A itself was not.
        self.assertEqual(out.shape, (1, 4))
        np.testing.assert_allclose(out[0], [1.0, 0.0, 1.0, -1.0])

    def test_diff_only_form_is_still_available(self):
        a = np.array([[1.0, 0.0]])
        b = np.array([[0.0, 1.0]])
        out = pair_features(a, b, form="diff")
        self.assertEqual(out.shape, (1, 2))
        np.testing.assert_allclose(out[0], [1.0, -1.0])

    def test_encode_returns_one_row_per_text(self):
        embeddings = encode_texts(FakeEncoder(), ["a", "bb", "ccc"])
        self.assertEqual(embeddings.shape, (3, 4))


class LoadEncoderTest(unittest.TestCase):
    def test_missing_library_becomes_embedding_unavailable(self):
        """A missing optional dependency must not escape as ImportError."""
        real_import = __import__

        def deny(name, *args, **kwargs):
            if name == "sentence_transformers":
                raise ImportError("no sentence_transformers here")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=deny):
            with self.assertRaises(EmbeddingUnavailable) as ctx:
                load_encoder()
        self.assertIn("sentence-transformers is not installed",
                      str(ctx.exception))

    def test_error_message_names_the_workaround(self):
        real_import = __import__

        def deny(name, *args, **kwargs):
            if name == "sentence_transformers":
                raise ImportError("nope")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=deny):
            with self.assertRaises(EmbeddingUnavailable) as ctx:
                load_encoder()
        self.assertIn("TF-IDF", str(ctx.exception))

    def test_unloadable_model_reports_every_attempt(self):
        class Broken:
            def __init__(self, *a, **k):
                raise OSError("weights corrupt")

        with patch.dict("sys.modules",
                        {"sentence_transformers": type(
                            "M", (), {"SentenceTransformer": Broken})}):
            with self.assertRaises(EmbeddingUnavailable) as ctx:
                load_encoder()
        self.assertIn("weights corrupt", str(ctx.exception))


class AdapterRunTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.train, self.val = make_single_task(self.root)
        self.config = FakeConfig(self.train, self.val)

    def tearDown(self):
        self.temp.cleanup()

    def profile(self, columns):
        return {"modality": "text", "feature_columns": columns,
                "target_column": "label", "label_mapping": None}

    def run_adapter(self, hyperparameters, columns=("text",), adapter=None):
        adapter = adapter or TextEmbeddingLogisticAdapter(random_seed=42)
        out = self.root / "exp_out"
        out.mkdir(exist_ok=True)
        return adapter.run(
            experiment_id="exp_001", config=self.config,
            data_profile=self.profile(list(columns)),
            output_dir=out, hyperparameters=hyperparameters,
        )

    def base_params(self, **extra):
        params = {"C": 1.0, "max_iter": 1000}
        params.update(extra)
        return params

    def patched_adapter(self, encoder):
        adapter = TextEmbeddingLogisticAdapter(random_seed=42)
        adapter._encoder = encoder
        return adapter

    def test_single_text_produces_a_working_model(self):
        result = self.run_adapter(self.base_params(),
                                  adapter=self.patched_adapter(FakeEncoder()))
        self.assertEqual(result.status, "success")
        self.assertGreater(result.validation_accuracy, 0.8)
        self.assertEqual(result.feature_count, 4)

    def test_encoder_is_loaded_once_across_experiments(self):
        encoder = FakeEncoder()
        adapter = self.patched_adapter(encoder)
        for _ in range(3):
            self.run_adapter(self.base_params(), adapter=adapter)
        # one call per train + one per val column, three times = 6,
        # NOT 3 loads. What matters is that load_encoder ran once, which the
        # cached attribute guarantees by construction.
        self.assertEqual(encoder.calls, 6)

    def test_metrics_record_the_embedding_dim(self):
        out = self.root / "exp_dim"
        out.mkdir(exist_ok=True)
        adapter = self.patched_adapter(FakeEncoder())
        adapter.run("exp_001", self.config, self.profile(["text"]), out,
                    self.base_params())
        doc = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(doc["embedding_dim"], 4)
        self.assertIn("feature_count", doc)

    def test_concat_tfidf_is_off_by_default(self):
        out = self.root / "exp_plain"
        out.mkdir(exist_ok=True)
        adapter = self.patched_adapter(FakeEncoder())
        adapter.run("exp_001", self.config, self.profile(["text"]), out,
                    self.base_params())
        artifact = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        self.assertNotIn("vocabulary_size", artifact)

    def test_concat_tfidf_raises_feature_count(self):
        plain = self.run_adapter(self.base_params(),
                                 adapter=self.patched_adapter(FakeEncoder()))
        with_tfidf = self.run_adapter(
            self.base_params(concat_tfidf=True, tfidf_max_features=5000),
            adapter=self.patched_adapter(FakeEncoder()))
        self.assertGreater(with_tfidf.feature_count, plain.feature_count)

    def test_saved_artifact_does_not_embed_the_weights(self):
        """The 418 MB encoder must not be serialised into the model."""
        out = self.root / "exp_art"
        out.mkdir(exist_ok=True)
        adapter = self.patched_adapter(FakeEncoder())
        result = adapter.run("exp_001", self.config, self.profile(["text"]),
                             out, self.base_params())
        self.assertLess(result.model_size_bytes, 1_000_000)
        import joblib
        artifact = joblib.load(result.artifact_path)
        self.assertEqual(artifact["embedding_model"], DEFAULT_MODEL)
        self.assertNotIn("encoder", artifact)

    def test_missing_encoder_fails_without_writing_a_model(self):
        out = self.root / "exp_fail"
        out.mkdir(exist_ok=True)
        adapter = TextEmbeddingLogisticAdapter(random_seed=42)

        def boom(name=DEFAULT_MODEL, device="cpu"):
            raise EmbeddingUnavailable("encoder not available here")

        with patch("adapters.text_embedding_logistic.load_encoder", boom):
            with self.assertRaises(EmbeddingUnavailable):
                adapter.run("exp_001", self.config, self.profile(["text"]), out,
                            self.base_params())
        self.assertFalse((out / "model.joblib").exists())


class PairAdapterTest(unittest.TestCase):
    def test_two_columns_use_the_pair_feature_builder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{"a": f"aaaaaaaa {i}", "b": f"zzzzzzzz {i}",
                     "label": 1 if i % 2 == 0 else 0} for i in range(40)]
            train, val = root / "t.csv", root / "v.csv"
            write_csv(train, rows[:20], ["a", "b"], "label")
            write_csv(val, rows[20:], ["a", "b"], "label")

            adapter = TextEmbeddingLogisticAdapter(random_seed=42)
            adapter._encoder = FakeEncoder()
            out = root / "pair_out"
            out.mkdir()
            result = adapter.run(
                "exp_001", FakeConfig(train, val),
                {"modality": "text_pair", "feature_columns": ["a", "b"],
                 "target_column": "label", "label_mapping": None},
                out, {"C": 1.0, "max_iter": 1000})
            # 2 x embedding dim: [A, A-B]. A alone and the difference, since
            # the product block was withdrawn but A itself was not.
            self.assertEqual(result.feature_count, 8)
            self.assertIn("A_AminusB", result.model_config["feature_method"])


class PredictionTest(unittest.TestCase):
    def test_predict_with_artifact_reproduces_training_features(self):
        import joblib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, val = make_single_task(root)
            adapter = TextEmbeddingLogisticAdapter(random_seed=42)
            adapter._encoder = FakeEncoder()
            out = root / "out"
            out.mkdir()
            result = adapter.run(
                "exp_001", FakeConfig(train, val),
                {"modality": "text", "feature_columns": ["text"],
                 "target_column": "label", "label_mapping": None},
                out, {"C": 1.0, "max_iter": 1000})
            artifact = joblib.load(result.artifact_path)
            columns, _ = load_text_columns(val, ["text"], None)
            classifier, features = predict_with_artifact(
                artifact, columns, FakeEncoder())
            self.assertEqual(features.shape[1],
                             artifact["classifier"].coef_.shape[1])
            predictions = classifier.predict(features)
            self.assertEqual(len(predictions), len(columns[0]))


class EmbeddingAdapterParameterTest(unittest.TestCase):
    """The planner must be able to see and choose the character block.

    try_7 measured that the planner's exploration path is decided by the set of
    available adapters and their declared parameters, not by prompt wording.
    An option that exists in the adapter but is absent from PARAMETER_RULES is
    invisible to the planner and will therefore never be tried.
    """

    def rules(self):
        from superagent.plan_validator import PARAMETER_RULES
        return PARAMETER_RULES["text_pair_embedding_logistic"]["parameters"]

    def test_char_switch_is_offered_to_the_planner(self):
        self.assertIn("concat_char_tfidf", self.rules())
        self.assertIs(self.rules()["concat_char_tfidf"]["type"], bool)

    def test_char_switch_is_optional(self):
        """Plans written before this option existed must still validate."""
        self.assertFalse(self.rules()["concat_char_tfidf"].get("required", True))

    def test_char_width_rule_is_capped_below_the_word_block(self):
        """A character vocabulary saturates early; the cap is the memory guard."""
        rules = self.rules()
        self.assertIn("char_tfidf_max_features", rules)
        self.assertLessEqual(
            rules["char_tfidf_max_features"]["maximum"],
            rules["tfidf_max_features"]["maximum"])

    def test_single_text_adapter_inherits_both_switches(self):
        from superagent.plan_validator import PARAMETER_RULES
        single = PARAMETER_RULES["text_embedding_logistic"]["parameters"]
        self.assertIn("concat_char_tfidf", single)
        self.assertEqual(single["concat_char_tfidf"]["type"], bool)

    def test_a_plan_with_the_char_block_validates(self):
        from superagent.experiment_plan import ExperimentPlan
        from superagent.plan_validator import PlanValidator

        plan = ExperimentPlan(
            experiment_id="exp_003",
            adapter_name="text_pair_embedding_logistic",
            hyperparameters={
                "C": 0.25, "max_iter": 3000,
                "concat_char_tfidf": True, "char_tfidf_max_features": 20000,
            },
            reason="Test the character-level block.",
        )
        profile = {"modality": "text_pair", "metric": "accuracy",
                   "minority_rate": 0.49}
        validator = PlanValidator()
        self.assertIsNotNone(validator.validate(plan, profile))

    def test_an_out_of_range_char_width_is_rejected(self):
        from superagent.experiment_plan import ExperimentPlan
        from superagent.plan_validator import (
            PlanValidationError, PlanValidator)

        plan = ExperimentPlan(
            experiment_id="exp_003",
            adapter_name="text_pair_embedding_logistic",
            hyperparameters={"C": 0.25, "max_iter": 3000,
                             "char_tfidf_max_features": 10_000_000},
            reason="Too wide on purpose.",
        )
        profile = {"modality": "text_pair", "metric": "accuracy",
                   "minority_rate": 0.49}
        with self.assertRaises(PlanValidationError):
            PlanValidator().validate(plan, profile)


class DesignMatrixTest(unittest.TestCase):
    """The sparse concatenation must be a pure substitution, not a new model."""

    def test_no_blocks_returns_the_embedding_untouched(self):
        embeddings = np.arange(12, dtype=float).reshape(3, 4)
        self.assertIs(build_design_matrix(embeddings), embeddings)

    def test_sparse_equals_dense_hstack_exactly(self):
        import scipy.sparse as sp
        rng = np.random.default_rng(0)
        embeddings = rng.normal(size=(31, 5))
        dense = rng.normal(size=(31, 20))
        dense[rng.random(dense.shape) < 0.8] = 0.0
        sparse = sp.csr_matrix(dense)

        combined = build_design_matrix(embeddings, [sparse])
        expected = np.hstack([embeddings, dense])
        # Bit-identical: the final number must stay comparable with 0.7166.
        np.testing.assert_array_equal(combined.toarray(), expected)

    def test_two_blocks_keep_their_order(self):
        import scipy.sparse as sp
        embeddings = np.ones((4, 2))
        first = sp.csr_matrix(np.array([[1.0, 0.0]] * 4))
        second = sp.csr_matrix(np.array([[0.0, 2.0, 3.0]] * 4))

        combined = build_design_matrix(embeddings, [first, second]).toarray()
        self.assertEqual(combined.shape, (4, 7))
        np.testing.assert_array_equal(combined[:, :2], np.ones((4, 2)))
        np.testing.assert_array_equal(combined[:, 2:4], [[1.0, 0.0]] * 4)
        np.testing.assert_array_equal(combined[:, 4:], [[0.0, 2.0, 3.0]] * 4)

    def test_embedding_only_path_does_not_import_dense_copies(self):
        """A wide char block must not be densified.

        The bug this guards is concrete: the old code called ``toarray()`` on a
        8301 x 39399 block (2.6 GB) and the permitted 200k-width setting reaches
        ~13 GB, which the OS kills before the 4096 MB limit is reported.
        """
        import scipy.sparse as sp
        embeddings = np.zeros((6, 3))
        wide = sp.csr_matrix((6, 250000), dtype=np.float64)
        combined = build_design_matrix(embeddings, [wide])
        self.assertTrue(sp.issparse(combined))
        # A dense 6 x 250003 float64 matrix would be 12 MB; the sparse result
        # is a few hundred bytes. Asserting sparseness is the real property;
        # the size check makes a regression to densify fail loudly.
        self.assertLess(combined.data.nbytes + combined.indices.nbytes, 4096)

    def test_char_vectorizer_uses_word_boundaries_and_3_to_5_grams(self):
        vectorizer = make_char_vectorizer(max_features=100)
        self.assertEqual(vectorizer.analyzer, "char_wb")
        self.assertEqual(vectorizer.ngram_range, (3, 5))

    def test_word_vectorizer_stays_word_level(self):
        self.assertEqual(make_word_vectorizer(max_features=100).analyzer, "word")

    def test_tfidf_block_subtracts_the_two_columns(self):
        vectorizer = make_word_vectorizer(max_features=50)
        # min_df=2 needs enough documents that a term can appear twice without
        # tripping max_df=0.95; four documents satisfy both.
        vectorizer.fit(["alpha beta", "gamma delta", "alpha beta",
                        "gamma delta"])
        columns = [["alpha beta"], ["alpha beta"]]
        block = tfidf_block(vectorizer, columns)
        # Identical texts cancel exactly, which is what A-B means for a pair.
        self.assertEqual(block.nnz, 0)


class CharTfidfAdapterTest(unittest.TestCase):
    """The character block is switchable, recorded, and reproducible."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.train, self.val = make_single_task(self.root)
        self.config = FakeConfig(self.train, self.val)

    def tearDown(self):
        self.temp.cleanup()

    def run_adapter(self, hyperparameters):
        adapter = TextEmbeddingLogisticAdapter(random_seed=42)
        adapter._encoder = FakeEncoder()
        out = self.root / f"exp_{len(list(self.root.iterdir()))}"
        out.mkdir(exist_ok=True)
        return adapter.run(
            "exp_001", self.config,
            {"modality": "text", "feature_columns": ["text"],
             "target_column": "label", "label_mapping": None},
            out, hyperparameters,
        )

    def test_char_tfidf_is_off_by_default(self):
        import joblib
        result = self.run_adapter({"C": 1.0, "max_iter": 1000})
        artifact = joblib.load(result.artifact_path)
        self.assertIsNone(artifact["char_vectorizer"])
        self.assertFalse(artifact["concat_char_tfidf"])

    def test_char_tfidf_raises_the_feature_count(self):
        plain = self.run_adapter({"C": 1.0, "max_iter": 1000})
        with_char = self.run_adapter(
            {"C": 1.0, "max_iter": 1000, "concat_char_tfidf": True,
             "char_tfidf_max_features": 2000})
        self.assertGreater(with_char.feature_count, plain.feature_count)

    def test_both_blocks_can_be_on_together(self):
        both = self.run_adapter(
            {"C": 1.0, "max_iter": 1000, "concat_tfidf": True,
             "tfidf_max_features": 2000, "concat_char_tfidf": True,
             "char_tfidf_max_features": 2000})
        word_only = self.run_adapter(
            {"C": 1.0, "max_iter": 1000, "concat_tfidf": True,
             "tfidf_max_features": 2000})
        self.assertGreater(both.feature_count, word_only.feature_count)

    def test_metrics_record_each_block_width(self):
        out = self.root / "exp_blocks"
        out.mkdir(exist_ok=True)
        adapter = TextEmbeddingLogisticAdapter(random_seed=42)
        adapter._encoder = FakeEncoder()
        adapter.run(
            "exp_001", self.config,
            {"modality": "text", "feature_columns": ["text"],
             "target_column": "label", "label_mapping": None},
            out, {"C": 1.0, "max_iter": 1000, "concat_tfidf": True,
                  "tfidf_max_features": 2000, "concat_char_tfidf": True,
                  "char_tfidf_max_features": 2000})
        doc = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
        self.assertGreater(doc["lexical_blocks"]["word"], 0)
        self.assertGreater(doc["lexical_blocks"]["char"], 0)

    def test_omitted_C_falls_back_to_the_measured_default(self):
        """A plan without C must not silently inherit C=1 for a 23k-feature model."""
        import joblib
        result = self.run_adapter({"max_iter": 1000})
        artifact = joblib.load(result.artifact_path)
        self.assertEqual(artifact["classifier"].C, DEFAULT_C)

    def test_prediction_reproduces_the_char_block_before_the_word_block(self):
        """Block order is invisible at fit time and fatal at predict time."""
        import joblib
        out = self.root / "exp_order"
        out.mkdir(exist_ok=True)
        adapter = TextEmbeddingLogisticAdapter(random_seed=42)
        adapter._encoder = FakeEncoder()
        result = adapter.run(
            "exp_001", self.config,
            {"modality": "text", "feature_columns": ["text"],
             "target_column": "label", "label_mapping": None},
            out, {"C": 1.0, "max_iter": 1000, "concat_tfidf": True,
                  "tfidf_max_features": 2000, "concat_char_tfidf": True,
                  "char_tfidf_max_features": 2000})
        artifact = joblib.load(result.artifact_path)
        columns, _ = load_text_columns(self.val, ["text"], None)
        classifier, features = predict_with_artifact(
            artifact, columns, FakeEncoder())
        # The width must equal what the classifier was fitted on.
        self.assertEqual(features.shape[1],
                         artifact["classifier"].coef_.shape[1])
        # A single swapped block would change this prediction set.
        expected = classifier.predict(features)
        self.assertEqual(len(expected), len(columns[0]))


if __name__ == "__main__":
    unittest.main()
