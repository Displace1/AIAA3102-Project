"""The new pair form and encoder must survive training, refit and prediction.

Why this file exists
--------------------
Two changes were added to the embedding adapter at once:

    pair_form="diff"          [A-B] instead of [A, A-B, A*B]
    embedding_model=...       bge-large is now nameable

Both change the number and meaning of the model's input columns. That is the
exact shape of failure this project has met before: try_4 shipped an adapter that
trained, validated and locked correctly, passed every test, and then could not
predict at all because one dispatch branch was missing. A column-count or
column-order mismatch is quieter still -- the model predicts, just with the wrong
numbers.

So the tests below do not check that the code runs. They check that the SAME
columns are produced at training time, at refit time, and at prediction time, and
that a wrong pair form raises instead of silently mis-aligning.
"""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from adapters.text_embedding_logistic import (
    ALLOWED_ENCODERS,
    DEFAULT_PAIR_FORM,
    LARGE_ENCODER,
    LARGE_ENCODER_ROW_LIMIT,
    PAIR_FORMS,
    WITHDRAWN_PAIR_FORMS,
    TextEmbeddingLogisticAdapter,
    pair_features,
    predict_with_artifact,
)


class FakeEncoder:
    """Deterministic stand-in, dimension 6, L2-normalised."""

    def __init__(self, dimension=6):
        self.dimension = dimension

    def get_sentence_embedding_dimension(self):
        return self.dimension

    def encode(self, texts, **kwargs):
        out = np.zeros((len(texts), self.dimension), dtype=float)
        for index, text in enumerate(texts):
            out[index, 0] = len(text) % 5
            out[index, 1] = sum(map(ord, text)) % 7
            out[index, 2] = text.count("a")
            out[index, 3] = text.count("b")
            out[index, 4] = len(text.split())
            out[index, 5] = 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


def write_pair_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["headline_A", "headline_B", "label_pairwise"])
        writer.writeheader()
        for first, second, label in rows:
            writer.writerow({"headline_A": first, "headline_B": second,
                             "label_pairwise": label})


def make_rows(count=60):
    rows = []
    for index in range(count):
        if index % 2 == 0:
            rows.append((f"great deal {index}", f"awful waste {index}", 1))
        else:
            rows.append((f"awful waste {index}", f"great deal {index}", 0))
    return rows


class PairFormTest(unittest.TestCase):
    def test_the_supported_forms(self):
        self.assertEqual(PAIR_FORMS, ("a_and_diff", "diff"))
        self.assertEqual(DEFAULT_PAIR_FORM, "a_and_diff")
        self.assertEqual(WITHDRAWN_PAIR_FORMS, ("full",))

    def test_a_and_diff_keeps_the_first_text_and_the_difference(self):
        """[A, A-B]: the first text's own content must survive.

        Keeping only the difference discards what either text is about, which
        is information a same-or-different judgement needs.
        """
        first = np.array([[1.0, 2.0]])
        second = np.array([[3.0, 1.0]])
        out = pair_features(first, second, form="a_and_diff")
        self.assertEqual(out.shape, (1, 4))
        np.testing.assert_allclose(out[0], [1.0, 2.0, -2.0, 1.0])

    def test_diff_form_is_the_difference_only(self):
        first = np.array([[1.0, 2.0]])
        second = np.array([[3.0, 1.0]])
        out = pair_features(first, second, form="diff")
        self.assertEqual(out.shape, (1, 2))
        np.testing.assert_allclose(out[0], [-2.0, 1.0])

    def test_the_default_keeps_the_first_text(self):
        """A caller that names no form gets [A, A-B], not [A-B].

        The measurement withdrew the product term, not the first text: [A, A-B]
        was level with [A, A-B, A*B], so A is neutral and there was never a
        result supporting its removal.
        """
        first = np.array([[1.0, 2.0]])
        second = np.array([[3.0, 4.0]])
        np.testing.assert_allclose(
            pair_features(first, second),
            pair_features(first, second, form="a_and_diff"))

    def test_the_withdrawn_product_form_is_refused(self):
        """[A, A-B, A*B] must fail loudly, not quietly come back.

        It was never an experimental variable: try_4 hard-coded it while
        comparing embeddings against TF-IDF. Nine seed-block combinations
        measured it worse, and an LLM planner cannot see the semantics well
        enough to avoid it, so leaving it reachable is how it returns.
        """
        first = np.zeros((1, 2))
        second = np.zeros((1, 2))
        with self.assertRaises(ValueError) as context:
            pair_features(first, second, form="full")
        message = str(context.exception)
        self.assertIn("withdrawn", message)
        self.assertIn("form='diff'", message)

    def test_an_unknown_form_is_refused(self):
        with self.assertRaises(ValueError):
            pair_features(np.zeros((1, 2)), np.zeros((1, 2)), form="product")


class EncoderWhitelistTest(unittest.TestCase):
    def test_only_known_encoders_are_allowed(self):
        self.assertIn(LARGE_ENCODER, ALLOWED_ENCODERS)
        self.assertIn("sentence-transformers/all-mpnet-base-v2",
                      ALLOWED_ENCODERS)
        self.assertEqual(len(ALLOWED_ENCODERS), 2)

    def test_row_limit_is_finite_and_sane(self):
        """The gate exists because bge-large encodes 3.5x slower."""
        self.assertGreater(LARGE_ENCODER_ROW_LIMIT, 10000)
        self.assertLess(LARGE_ENCODER_ROW_LIMIT, 1000000)


class TrainingMatchesPredictionTest(unittest.TestCase):
    """The column count and order must agree across the three entry points."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        rows = make_rows()
        self.train = self.root / "train.csv"
        self.val = self.root / "val.csv"
        write_pair_csv(self.train, rows[:30])
        write_pair_csv(self.val, rows[30:])

    def tearDown(self):
        self.temp.cleanup()

    def run_adapter(self, hyperparameters):
        class Config:
            data = {"train": str(self.train), "validation": str(self.val)}

        out = self.root / f"out_{hyperparameters.get('pair_form', 'full')}"
        out.mkdir(exist_ok=True)
        adapter = TextEmbeddingLogisticAdapter(random_seed=42)
        adapter._encoder = FakeEncoder()
        profile = {"modality": "text_pair",
                   "feature_columns": ["headline_A", "headline_B"],
                   "target_column": "label_pairwise",
                   "label_mapping": None}
        return adapter.run("exp_001", Config(), profile, out, hyperparameters)

    def test_diff_form_trains_and_predicts_with_the_same_width(self):
        import joblib
        result = self.run_adapter({
            "C": 1.0, "max_iter": 1000, "pair_form": "diff",
            "concat_char_tfidf": True, "char_tfidf_max_features": 500,
        })
        artifact = joblib.load(result.artifact_path)
        self.assertEqual(artifact["pair_form"], "diff")
        self.assertEqual(artifact["feature_method"], "embedding_AminusB")

        from adapters.text_embedding_logistic import load_text_columns
        columns, _ = load_text_columns(self.val, ["headline_A", "headline_B"],
                                       None)
        classifier, features = predict_with_artifact(
            artifact, columns, FakeEncoder())
        self.assertEqual(features.shape[1],
                         artifact["classifier"].coef_.shape[1])
        self.assertEqual(features.shape[1],
                         result.feature_count)

    def test_a_and_diff_trains_and_predicts_with_the_same_width(self):
        """The default form must round-trip through the artifact too.

        Training and prediction build the pair features in two different places
        (the adapter and `predict_with_artifact`). When those disagree about
        the form, prediction raises a shape error only at inference time, after
        the run has already locked a model -- the failure mode this test exists
        to catch.
        """
        import joblib
        result = self.run_adapter({"C": 1.0, "max_iter": 1000})
        artifact = joblib.load(result.artifact_path)
        self.assertEqual(artifact["pair_form"], "a_and_diff")
        self.assertEqual(artifact["feature_method"],
                         "embedding_A_AminusB")

        from adapters.text_embedding_logistic import load_text_columns
        columns, _ = load_text_columns(self.val, ["headline_A", "headline_B"],
                                       None)
        classifier, features = predict_with_artifact(
            artifact, columns, FakeEncoder())
        self.assertEqual(features.shape[1],
                         artifact["classifier"].coef_.shape[1])
        self.assertEqual(features.shape[1], result.feature_count)

    def test_artifact_records_the_default_pair_form(self):
        import joblib
        result = self.run_adapter({"C": 1.0, "max_iter": 1000})
        artifact = joblib.load(result.artifact_path)
        self.assertEqual(artifact["pair_form"], DEFAULT_PAIR_FORM)

    def test_a_plan_asking_for_the_withdrawn_form_is_refused(self):
        with self.assertRaises(ValueError):
            self.run_adapter({"C": 1.0, "max_iter": 1000,
                              "pair_form": "full"})

    def test_unknown_encoder_falls_back_instead_of_downloading(self):
        result = self.run_adapter({
            "C": 1.0, "max_iter": 1000,
            "embedding_model": "some/unknown-model"})
        import joblib
        artifact = joblib.load(result.artifact_path)
        self.assertEqual(artifact["embedding_model"],
                         "sentence-transformers/all-mpnet-base-v2")

    def test_oversized_input_falls_back_to_the_small_encoder(self):
        """The row gate must be applied before the encoder is loaded."""
        class Config:
            data = {"train": str(self.train), "validation": str(self.val)}

        out = self.root / "out_gate"
        out.mkdir(exist_ok=True)
        adapter = TextEmbeddingLogisticAdapter(random_seed=42)
        adapter._encoder = FakeEncoder()
        profile = {"modality": "text_pair",
                   "feature_columns": ["headline_A", "headline_B"],
                   "target_column": "label_pairwise", "label_mapping": None}

        # Patch the limit down so the small fixture trips it.
        import adapters.text_embedding_logistic as module
        original = module.LARGE_ENCODER_ROW_LIMIT
        module.LARGE_ENCODER_ROW_LIMIT = 1
        try:
            result = adapter.run("exp_001", Config(), profile, out, {
                "C": 1.0, "max_iter": 1000,
                "embedding_model": LARGE_ENCODER})
        finally:
            module.LARGE_ENCODER_ROW_LIMIT = original

        import joblib
        artifact = joblib.load(result.artifact_path)
        self.assertEqual(artifact["embedding_model"],
                         "sentence-transformers/all-mpnet-base-v2")


class RegistryPlanTest(unittest.TestCase):
    def test_both_pair_forms_are_reachable_deterministically(self):
        """Both forms must be in the fixed list, as a controlled pair.

        A deterministic run must be able to compare [A, A-B] against [A-B]
        without relying on the planner proposing one of them. Across every
        recorded run it never did, so the comparison that is worth +12pp and
        +25pp of macro-F1 on the text pairs measured was never made.
        """
        from superagent.experiment_registry import ExperimentRegistry
        plans = ExperimentRegistry(random_seed=42).default_plans_for(
            {"modality": "text_pair"})
        names = [plan.adapter_name for plan in plans]
        self.assertIn("text_pair_embedding_logistic", names)

        forms = {plan.hyperparameters.get("pair_form") for plan in plans}
        self.assertIn(DEFAULT_PAIR_FORM, forms)
        self.assertIn("diff", forms)

    def test_the_two_forms_differ_only_in_pair_form(self):
        """Otherwise a difference between their scores is unattributable."""
        from superagent.experiment_registry import ExperimentRegistry
        plans = ExperimentRegistry(random_seed=42).default_plans_for(
            {"modality": "text_pair"})
        embedding = [plan for plan in plans
                     if plan.hyperparameters.get("pair_form")]
        by_form = {plan.hyperparameters["pair_form"]: plan.hyperparameters
                   for plan in embedding}
        self.assertEqual(set(by_form), {DEFAULT_PAIR_FORM, "diff"})

        left = dict(by_form[DEFAULT_PAIR_FORM])
        right = dict(by_form["diff"])
        left.pop("pair_form")
        right.pop("pair_form")
        self.assertEqual(left, right)
        self.assertEqual(left["embedding_model"], LARGE_ENCODER)
        self.assertTrue(left["concat_char_tfidf"])

    def test_the_candidate_plan_validates(self):
        from superagent.experiment_plan import ExperimentPlan
        from superagent.plan_validator import PlanValidator
        plan = ExperimentPlan(
            experiment_id="exp_005",
            adapter_name="text_pair_embedding_logistic",
            hyperparameters={
                "C": 0.5, "max_iter": 5000,
                "embedding_model": LARGE_ENCODER,
                "pair_form": "diff",
                "concat_char_tfidf": True,
                "char_tfidf_max_features": 20000,
            },
            reason="Measured-best text configuration.",
        )
        profile = {"modality": "text_pair", "metric": "accuracy",
                   "minority_rate": 0.49}
        self.assertIsNotNone(PlanValidator().validate(plan, profile))


if __name__ == "__main__":
    unittest.main()
