"""Refit-on-train-plus-validation: the flag, the safety rails, the audit trail.

What has to be true, in order of how badly it would hurt to get wrong:

1. **Off by default, and off means byte-identical.** A checkout that never
   mentions the flag must behave exactly as before.  This is checked by
   comparing the actual artifact bytes and the prediction arrays of a real
   final evaluation, not by inspecting a code path.
2. **On means the model saw train + validation, and nothing else.** The row
   count must equal train_rows + validation_rows exactly.  That number is the
   only mechanical proof that the test split did not enter the fit.
3. **The lock's provenance assertions still fire.** ``test_used_for_selection``
   and ``test_evaluation_completed`` are what make the lock meaningful; the
   refit path must not be a way around them.
4. **Selection is untouched.** ``select_best_model`` is not imported by the
   refit module, so no refit code can re-rank candidates.
5. **Test rows cannot reach the training matrix** even if the test file is
   present and readable -- the refit reads exactly two configured paths.
"""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from adapters.text_embedding_logistic import (
    TextEmbeddingLogisticAdapter,
    pair_features,
)
from superagent.final_evaluator import FinalEvaluationError, FinalEvaluator
from superagent.recovery import configuration_sha256
from superagent.refit import REFIT_POLICY, RefitUnavailable, refit_locked_adapter
from superagent.task_config import load_task_config

# The helper lives with the other task-config tests; importing it keeps one
# definition of "load a shipped config without the dataset present".
from tests.test_task_config import load_shipped_config


# --------------------------------------------------------------------------
# A deterministic stand-in for the frozen encoder.  Real embeddings cost
# minutes on CPU; the code path under test is identical either way.
# --------------------------------------------------------------------------
class FakeEncoder:
    dimension = 8

    def __init__(self):
        self.encoded_texts = []

    def get_sentence_embedding_dimension(self):
        return self.dimension

    def encode(self, texts, **kwargs):
        self.encoded_texts.extend(texts)
        out = np.zeros((len(texts), self.dimension), dtype=float)
        for index, text in enumerate(texts):
            out[index, 0] = len(text) % 7
            out[index, 1] = sum(map(ord, text)) % 11
            out[index, 2] = text.count("a")
            out[index, 3] = text.count("b")
            out[index, 4] = text.count("g")
            out[index, 5] = len(text.split())
            out[index, 6] = (sum(map(ord, text)) % 5) / 5.0
            out[index, 7] = 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


def write_pair_csv(path, rows, with_labels=True):
    """rows: list of (headline_A, headline_B, label)."""
    fields = ["headline_A", "headline_B"]
    if with_labels:
        fields.append("label_pairwise")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for first, second, label in rows:
            record = {"headline_A": first, "headline_B": second}
            if with_labels:
                record["label_pairwise"] = label
            writer.writerow(record)


def make_rows(count, offset=0, seed=0):
    """A learnable pairwise task: A wins if it is the 'good' phrase."""
    rng = np.random.default_rng(seed)
    good = ["great value deal", "amazing offer today", "wonderful savings now",
            "excellent bargain here", "superb price drop"]
    bad = ["awful waste money", "terrible pointless buy", "dreadful useless",
           "horrible rubbish thing", "miserable rip off"]
    rows = []
    for index in range(count):
        first = good[index % 5] + f" story {index + offset}"
        second = bad[index % 5] + f" story {index + offset}"
        if rng.random() < 0.5:
            first, second = second, first
        label = 1 if first.startswith(tuple(good)) else 0
        rows.append((first, second, label))
    return rows


class RefitFixture(unittest.TestCase):
    """Builds a real run directory: train/val/test CSVs, a trained lock."""

    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self._encoder = FakeEncoder()

    def tearDown(self):
        self.temporary_directory.cleanup()

    @staticmethod
    def patch_encoder(test_case, encoder):
        """Point both the adapter and the predictor at the fake encoder."""
        import adapters.text_embedding_logistic as module
        original = module.load_encoder
        module.load_encoder = lambda *args, **kwargs: encoder

        def restore():
            module.load_encoder = original
        test_case.addCleanup(restore)

    def build_run(
        self,
        train_count=120,
        val_count=40,
        test_count=30,
        hyperparameters=None,
        write_run_manifest=True,
        refit_flag=None,
        name="run",
    ):
        """Train the locked model on TRAIN ONLY, exactly as the pipeline does."""
        rows = make_rows(train_count + val_count + test_count, seed=7)
        train_rows = rows[:train_count]
        val_rows = rows[train_count:train_count + val_count]
        test_rows = rows[train_count + val_count:]

        data_directory = self.root / name / "data"
        data_directory.mkdir(parents=True, exist_ok=True)
        train_path = data_directory / "train.csv"
        val_path = data_directory / "val.csv"
        test_path = data_directory / "test.csv"
        write_pair_csv(train_path, train_rows)
        write_pair_csv(val_path, val_rows)
        # The real test.csv carries the label column; the evaluator reads it to
        # score.  Prediction only ever touches the feature columns.
        write_pair_csv(test_path, test_rows, with_labels=True)

        execution = {
            "random_seed": 42,
            "planner_mode": "deterministic",
            "initial_deterministic_experiments": 0,
        }
        if refit_flag is not None:
            execution["refit_on_full_data"] = refit_flag
        config_path = self.root / name / "task.json"
        config_path.write_text(json.dumps({
            "task": {"name": "synthetic_pair", "metric": "accuracy"},
            "data": {
                "format": "csv_split",
                "train": "data/train.csv",
                "validation": "data/val.csv",
                "test": "data/test.csv",
                "target_column": "label_pairwise",
                "columns": {"text": ["headline_A", "headline_B"]},
            },
            "execution": execution,
        }), encoding="utf-8")
        config = load_task_config(config_path)

        defaults = {"C": 1.0, "max_iter": 2000, "concat_tfidf": True,
                    "tfidf_max_features": 5000}
        hyperparameters = {**defaults, **(hyperparameters or {})}

        # Fit on TRAIN ONLY, through the real adapter.
        run_directory = self.root / name / "run"
        experiment_directory = run_directory / "experiments" / "exp_001"
        experiment_directory.mkdir(parents=True)
        adapter = TextEmbeddingLogisticAdapter(random_seed=42)
        adapter._encoder = self._encoder
        profile = {
            "modality": "text_pair",
            "feature_columns": ["headline_A", "headline_B"],
            "target_column": "label_pairwise",
            "label_mapping": None,
        }
        result = adapter.run(
            "exp_001", config, profile, experiment_directory, hyperparameters)

        (experiment_directory / "plan.json").write_text(json.dumps({
            "experiment_id": "exp_001",
            "adapter_name": "text_pair_embedding_logistic",
            "hyperparameters": hyperparameters,
            "reason": "Synthetic refit test.",
        }), encoding="utf-8")

        (run_directory / "data_profile.json").write_text(json.dumps({
            **profile,
            "class_labels": None,
            "train_samples": train_count,
            "validation_samples": val_count,
        }), encoding="utf-8")

        if write_run_manifest:
            (run_directory / "run_manifest.json").write_text(json.dumps({
                "run_id": "synthetic",
                "task_name": config.name,
                "config_path": str(config_path),
                "config_sha256": configuration_sha256(config_path),
            }), encoding="utf-8")

        lock = {
            "selected_experiment": "exp_001",
            "selected_model": "text_pretrained_embedding_logistic",
            "selection_metric": "accuracy",
            "validation_accuracy": float(result.validation_accuracy),
            "validation_metric_value": float(result.validation_accuracy),
            "artifact_path": str(Path(result.artifact_path).resolve()),
            "selected_automatically": True,
            "test_used_for_selection": False,
            "solution_locked": True,
            "test_evaluation_completed": False,
        }
        (run_directory / "solution_lock.json").write_text(
            json.dumps(lock), encoding="utf-8")

        return SimpleNamespace(
            run_directory=run_directory,
            config=config,
            profile=profile,
            hyperparameters=hyperparameters,
            train_rows=train_rows,
            val_rows=val_rows,
            test_rows=test_rows,
            lock=lock,
            experiment_directory=experiment_directory,
        )

    def evaluate(self, fixture):
        """Run the real final evaluator, with the fake encoder in place."""
        self.patch_encoder(self, self._encoder)
        return FinalEvaluator().evaluate(
            directory_of(fixture.run_directory), config=fixture.config)


def directory_of(path):
    return path


class FlagDefaultTest(unittest.TestCase):
    """The flag must be absent-by-default everywhere it matters."""

    def test_task_config_defaults_to_false(self):
        with tempfile.TemporaryDirectory() as workspace:
            for name in ("task1.json", "task2.json", "image_smoke.json"):
                config = load_shipped_config(name, workspace)
                self.assertFalse(
                    config.refit_on_full_data,
                    f"{name} must default refit_on_full_data to False")

    def test_missing_key_parses_as_false(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            for split in ("train", "val", "test"):
                write_pair_csv(data / f"{split}.csv",
                               make_rows(6), with_labels=split != "test")
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "task": {"name": "t", "metric": "accuracy"},
                "data": {
                    "format": "csv_split",
                    "train": "data/train.csv",
                    "validation": "data/val.csv",
                    "test": "data/test.csv",
                    "target_column": "label_pairwise",
                },
                "execution": {"initial_deterministic_experiments": 0},
            }), encoding="utf-8")
            self.assertFalse(load_task_config(config_path).refit_on_full_data)

    def test_string_false_is_not_truthy(self):
        """bool("false") is True; the parser must not fall for that."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            for split in ("train", "val", "test"):
                write_pair_csv(data / f"{split}.csv",
                               make_rows(6), with_labels=split != "test")
            for raw, expected in (("false", False), ("true", True),
                                  ("no", False), ("yes", True),
                                  (False, False), (True, True)):
                config_path = root / "config.json"
                config_path.write_text(json.dumps({
                    "task": {"name": "t", "metric": "accuracy"},
                    "data": {
                        "format": "csv_split",
                        "train": "data/train.csv",
                        "validation": "data/val.csv",
                        "test": "data/test.csv",
                        "target_column": "label_pairwise",
                    },
                    "execution": {
                        "initial_deterministic_experiments": 0,
                        "refit_on_full_data": raw,
                    },
                }), encoding="utf-8")
                self.assertEqual(
                    load_task_config(config_path).refit_on_full_data,
                    expected, f"refit_on_full_data={raw!r}")

    def test_garbage_value_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            for split in ("train", "val", "test"):
                write_pair_csv(data / f"{split}.csv",
                               make_rows(6), with_labels=split != "test")
            config_path = root / "config.json"
            config_path.write_text(json.dumps({
                "task": {"name": "t", "metric": "accuracy"},
                "data": {
                    "format": "csv_split",
                    "train": "data/train.csv",
                    "validation": "data/val.csv",
                    "test": "data/test.csv",
                    "target_column": "label_pairwise",
                },
                "execution": {
                    "initial_deterministic_experiments": 0,
                    "refit_on_full_data": "maybe",
                },
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "refit_on_full_data"):
                load_task_config(config_path)


class RefitOffTest(RefitFixture):
    """Off must be indistinguishable from the code before this change."""

    def test_no_refit_artifact_and_no_refit_record(self):
        fixture = self.build_run(refit_flag=False)
        result = self.evaluate(fixture)

        final_directory = fixture.run_directory / "final"
        self.assertFalse((final_directory / "refit_model.joblib").exists())
        self.assertFalse(
            (final_directory / "refit" / "refit_model.joblib").exists())
        self.assertTrue(Path(result.final_model_path).is_file())

        solution = json.loads(
            (final_directory / "final_solution.json").read_text("utf-8"))
        self.assertFalse(solution["refit_on_full_data"])
        self.assertIsNone(solution["refit"])

        hashes = json.loads(
            (final_directory / "artifact_hashes.json").read_text("utf-8"))
        self.assertNotIn("refit_model_sha256", hashes)
        # The exported model is still the locked artifact, byte for byte.
        self.assertEqual(hashes["source_model_sha256"],
                         hashes["final_model_sha256"])

    def test_off_is_byte_identical_when_flag_is_absent(self):
        """A config that never mentions the flag behaves the same way."""
        self.patch_encoder(self, self._encoder)
        first = self.build_run(refit_flag=None, name="absent")
        first_result = self.evaluate(first)
        first_predictions = np.load(
            first.run_directory / "final" / "test_predictions.npy")

        second = self.build_run(refit_flag=False, name="explicit")
        second_result = self.evaluate(second)
        second_predictions = np.load(
            second.run_directory / "final" / "test_predictions.npy")

        self.assertFalse(second.config.refit_on_full_data)
        np.testing.assert_array_equal(first_predictions, second_predictions)
        self.assertEqual(first_result.test_accuracy, second_result.test_accuracy)
        self.assertEqual(
            (first.run_directory / "final" / "final_model.joblib").read_bytes(),
            (second.run_directory / "final" / "final_model.joblib").read_bytes(),
        )


class RefitOnTest(RefitFixture):
    def test_refit_uses_train_plus_validation_rows(self):
        fixture = self.build_run(refit_flag=True)
        expected = len(fixture.train_rows) + len(fixture.val_rows)
        result = self.evaluate(fixture)

        solution = json.loads(
            (fixture.run_directory / "final" / "final_solution.json")
            .read_text("utf-8"))
        self.assertTrue(solution["refit_on_full_data"])
        refit = solution["refit"]
        self.assertTrue(refit["performed"])
        self.assertEqual(refit["policy"], REFIT_POLICY)
        self.assertEqual(refit["train_rows"], len(fixture.train_rows))
        self.assertEqual(refit["validation_rows"], len(fixture.val_rows))
        self.assertEqual(refit["total_rows"], expected)
        self.assertEqual(refit["expected_total_rows"], expected)
        self.assertEqual(refit["test_rows_in_training"], 0)
        self.assertFalse(refit["test_used_for_selection"])
        self.assertTrue(refit["model_selection_completed_before_refit"])
        self.assertTrue(refit["performed_before_test_prediction"])
        self.assertEqual(result.test_samples, len(fixture.test_rows))

    def test_refit_artifact_is_separate_and_recorded(self):
        fixture = self.build_run(refit_flag=True)
        self.evaluate(fixture)

        final_directory = fixture.run_directory / "final"
        refit_path = final_directory / "refit" / "refit_model.joblib"
        exported_refit = final_directory / "refit_model.joblib"
        self.assertTrue(refit_path.is_file())
        self.assertTrue(exported_refit.is_file())

        # The shipped model is still the validated, locked one.
        locked_bytes = Path(fixture.lock["artifact_path"]).read_bytes()
        self.assertEqual(
            (final_directory / "final_model.joblib").read_bytes(), locked_bytes)
        # And the refit is genuinely a different fit.
        self.assertNotEqual(refit_path.read_bytes(), locked_bytes)

        hashes = json.loads(
            (final_directory / "artifact_hashes.json").read_text("utf-8"))
        self.assertIn("refit_model_sha256", hashes)
        self.assertNotEqual(hashes["refit_model_sha256"],
                            hashes["source_model_sha256"])
        self.assertEqual(hashes["source_model_sha256"],
                         hashes["final_model_sha256"])

        # The locked artifact on disk was not touched.
        self.assertEqual(Path(fixture.lock["artifact_path"]).read_bytes(),
                         locked_bytes)

    def test_refit_artifact_carries_its_provenance(self):
        fixture = self.build_run(refit_flag=True)
        self.evaluate(fixture)
        artifact = joblib.load(
            fixture.run_directory / "final" / "refit" / "refit_model.joblib")
        self.assertEqual(artifact["refit"]["policy"], REFIT_POLICY)
        self.assertEqual(
            artifact["refit"]["total_rows"],
            len(fixture.train_rows) + len(fixture.val_rows))
        self.assertEqual(
            artifact["feature_columns"], ["headline_A", "headline_B"])

    def test_splits_are_enumerated_with_their_roles(self):
        fixture = self.build_run(refit_flag=True)
        self.evaluate(fixture)
        solution = json.loads(
            (fixture.run_directory / "final" / "final_solution.json")
            .read_text("utf-8"))
        roles = {item["split"]: item for item in solution["refit"]["splits"]}
        self.assertEqual(set(roles), {"train", "validation", "test"})
        self.assertTrue(roles["train"]["used_for_training"])
        self.assertTrue(roles["validation"]["used_for_training"])
        self.assertTrue(roles["validation"]["used_for_model_selection"])
        self.assertFalse(roles["test"]["used_for_training"])
        self.assertFalse(roles["test"]["used_for_model_selection"])
        self.assertTrue(roles["test"]["used_for_final_evaluation"])
        self.assertEqual(roles["test"]["rows"], len(fixture.test_rows))

    def test_lock_marks_which_bytes_produced_the_predictions(self):
        fixture = self.build_run(refit_flag=True)
        self.evaluate(fixture)
        lock = json.loads(
            (fixture.run_directory / "solution_lock.json").read_text("utf-8"))
        self.assertTrue(lock["test_evaluation_completed"])
        self.assertFalse(lock["test_used_for_selection"])
        self.assertEqual(
            lock["final_fit"]["predictions_produced_by"],
            "refit_on_train_plus_validation")
        self.assertIsNotNone(lock["final_fit"]["refit_artifact_path"])

    def test_refit_model_is_a_different_fit(self):
        """If the refit were a no-op, the whole flag would be pointless.

        The two artifacts cannot be compared coefficient-by-coefficient: the
        refit's vectorizer saw the validation texts too, so it has MORE
        features and the coefficient vectors are not even the same length.  That
        difference in width is itself the evidence that the refit happened.
        """
        fixture = self.build_run(refit_flag=True)
        self.evaluate(fixture)
        locked = joblib.load(fixture.lock["artifact_path"])
        refit = joblib.load(
            fixture.run_directory / "final" / "refit" / "refit_model.joblib")

        self.assertNotIn("refit", locked)
        self.assertEqual(refit["refit"]["train_rows"], len(fixture.train_rows))
        self.assertEqual(refit["refit"]["validation_rows"],
                         len(fixture.val_rows))
        # More training rows -> a richer vocabulary -> a wider feature matrix.
        self.assertGreater(
            refit["classifier"].n_features_in_,
            locked["classifier"].n_features_in_)
        self.assertNotEqual(refit["vectorizer"].vocabulary_,
                            locked["vectorizer"].vocabulary_)


class TestRowsCannotEnterTrainingTest(RefitFixture):
    def test_refit_reads_only_the_configured_train_and_validation(self):
        """The encoder must never be shown a test headline."""
        fixture = self.build_run(refit_flag=True)
        self.patch_encoder(self, self._encoder)
        self._encoder.encoded_texts.clear()
        plan = SimpleNamespace(
            adapter_name="text_pair_embedding_logistic",
            hyperparameters=fixture.hyperparameters,
        )
        refit_locked_adapter(
            adapter_name="text_pair_embedding_logistic",
            plan=plan,
            config=fixture.config,
            data_profile=fixture.profile,
            output_path=self.root / "probe" / "refit.joblib",
            random_seed=42,
        )
        seen = set(self._encoder.encoded_texts)
        test_headlines = {text for first, second, _ in fixture.test_rows
                          for text in (first, second)}
        self.assertTrue(test_headlines, "fixture produced no test rows")
        self.assertFalse(
            seen & test_headlines,
            "a test headline reached the encoder during refit")

    def test_refit_matrix_rows_equal_train_plus_validation(self):
        fixture = self.build_run(refit_flag=True)
        # The real encoder must not be loaded: it is slow and this test is
        # about row counts.  Point the adapter at the deterministic double.
        self.patch_encoder(self, self._encoder)
        plan = SimpleNamespace(
            adapter_name="text_pair_embedding_logistic",
            hyperparameters=fixture.hyperparameters,
        )
        artifact, details = refit_locked_adapter(
            adapter_name="text_pair_embedding_logistic",
            plan=plan,
            config=fixture.config,
            data_profile=fixture.profile,
            output_path=self.root / "probe2" / "refit.joblib",
            random_seed=42,
        )
        expected = len(fixture.train_rows) + len(fixture.val_rows)
        self.assertEqual(details["total_rows"], expected)
        # 2 * 8 embedding columns ([A, A-B]) + TF-IDF columns, with the 8-d
        # double as the encoder width.
        self.assertEqual(details["feature_count"],
                         16 + details["tfidf_vocabulary"])
        # The fitted classifier saw exactly that many features.
        self.assertEqual(
            int(artifact["classifier"].n_features_in_),
            details["feature_count"])

    def test_refit_carries_the_character_block_when_locked(self):
        """A lock that used the char block must refit WITH it.

        Dropping it would fit a different model than the one on record and
        report a score nobody can attribute: no error, just an unexplained
        regression in the final number.
        """
        fixture = self.build_run(
            refit_flag=True,
            hyperparameters={
                "C": 0.25, "max_iter": 2000, "concat_tfidf": True,
                "tfidf_max_features": 5000, "concat_char_tfidf": True,
                "char_tfidf_max_features": 5000,
            },
            name="run_char",
        )
        self.patch_encoder(self, self._encoder)
        plan = SimpleNamespace(
            adapter_name="text_pair_embedding_logistic",
            hyperparameters=fixture.hyperparameters,
        )
        artifact, details = refit_locked_adapter(
            adapter_name="text_pair_embedding_logistic",
            plan=plan,
            config=fixture.config,
            data_profile=fixture.profile,
            output_path=self.root / "probe_char" / "refit.joblib",
            random_seed=42,
        )
        self.assertGreater(details["tfidf_vocabulary"], 0)
        self.assertGreater(details["char_tfidf_vocabulary"], 0)
        # Both vectorizers must survive into the artifact, or prediction
        # cannot rebuild the same column layout.
        self.assertIsNotNone(artifact["vectorizer"])
        self.assertIsNotNone(artifact["char_vectorizer"])
        self.assertTrue(artifact["concat_char_tfidf"])
        # Width accounting has to add up: 16 embedding ([A, A-B] at 8-d each)
        # + word + char.
        self.assertEqual(
            details["feature_count"],
            16 + details["tfidf_vocabulary"]
            + details["char_tfidf_vocabulary"])

    def test_refit_without_the_char_block_records_zero_for_it(self):
        fixture = self.build_run(refit_flag=True)
        self.patch_encoder(self, self._encoder)
        plan = SimpleNamespace(
            adapter_name="text_pair_embedding_logistic",
            hyperparameters=fixture.hyperparameters,
        )
        artifact, details = refit_locked_adapter(
            adapter_name="text_pair_embedding_logistic",
            plan=plan,
            config=fixture.config,
            data_profile=fixture.profile,
            output_path=self.root / "probe_nochar" / "refit.joblib",
            random_seed=42,
        )
        self.assertEqual(details["char_tfidf_vocabulary"], 0)
        self.assertIsNone(artifact["char_vectorizer"])
        self.assertFalse(artifact["concat_char_tfidf"])

    def test_refit_refuses_a_non_csv_task(self):
        fixture = self.build_run(refit_flag=True)
        fake_config = SimpleNamespace(
            data={"format": "npy_split", "test": "unused.npy"})
        plan = SimpleNamespace(
            adapter_name="text_pair_embedding_logistic", hyperparameters={})
        with self.assertRaises(RefitUnavailable):
            refit_locked_adapter(
                adapter_name="text_pair_embedding_logistic",
                plan=plan,
                config=fake_config,
                data_profile=fixture.profile,
                output_path=self.root / "probe3" / "refit.joblib",
            )


class LockAssertionsStillFireTest(RefitFixture):
    """The refit path must not become a way around the lock's provenance."""

    def test_refuses_a_lock_that_used_test_for_selection(self):
        fixture = self.build_run(refit_flag=True)
        lock_path = fixture.run_directory / "solution_lock.json"
        lock = json.loads(lock_path.read_text("utf-8"))
        lock["test_used_for_selection"] = True
        lock_path.write_text(json.dumps(lock), encoding="utf-8")

        self.patch_encoder(self, self._encoder)
        with self.assertRaisesRegex(FinalEvaluationError,
                                    "excluded"):
            FinalEvaluator().evaluate(fixture.run_directory, fixture.config)
        # And nothing was fit: no refit artifact exists.
        self.assertFalse((fixture.run_directory / "final" / "refit").exists())

    def test_refuses_an_already_evaluated_lock(self):
        fixture = self.build_run(refit_flag=True)
        lock_path = fixture.run_directory / "solution_lock.json"
        lock = json.loads(lock_path.read_text("utf-8"))
        lock["test_evaluation_completed"] = True
        lock_path.write_text(json.dumps(lock), encoding="utf-8")

        self.patch_encoder(self, self._encoder)
        with self.assertRaisesRegex(FinalEvaluationError,
                                    "already been completed"):
            FinalEvaluator().evaluate(fixture.run_directory, fixture.config)

    def test_refuses_an_unsolocked_run(self):
        fixture = self.build_run(refit_flag=True)
        lock_path = fixture.run_directory / "solution_lock.json"
        lock = json.loads(lock_path.read_text("utf-8"))
        lock["solution_locked"] = False
        lock_path.write_text(json.dumps(lock), encoding="utf-8")

        self.patch_encoder(self, self._encoder)
        with self.assertRaisesRegex(FinalEvaluationError, "locked"):
            FinalEvaluator().evaluate(fixture.run_directory, fixture.config)

    def test_refit_cannot_be_asked_for_twice(self):
        """The completed state blocks a second evaluation, refit included."""
        fixture = self.build_run(refit_flag=True)
        self.evaluate(fixture)
        with self.assertRaisesRegex(FinalEvaluationError,
                                    "already been completed"):
            self.evaluate(fixture)


class FeatureJoinTest(unittest.TestCase):
    """The memory-safe join must not change the numbers.

    The original ``np.hstack([x, tfidf.toarray()])`` was killed by the OS on
    task2 because it holds ~3 GB of dense float64 twice.  The replacement fills
    one buffer from row-blocks.  If that ever changed the arithmetic, the final
    test number would silently stop being comparable with the baseline, so the
    equivalence is pinned here rather than assumed.
    """

    def test_block_fill_equals_hstack_exactly(self):
        import scipy.sparse as sp
        from superagent.refit import _join_embedding_and_tfidf

        rng = np.random.default_rng(0)
        embeddings = rng.normal(size=(77, 6))
        dense = rng.normal(size=(77, 40))
        dense[rng.random(dense.shape) < 0.7] = 0.0
        sparse = sp.csr_matrix(dense)

        expected = np.hstack([embeddings, sparse.toarray()])
        actual = _join_embedding_and_tfidf(embeddings, sparse, block_rows=10)

        self.assertEqual(actual.dtype, np.float64)
        self.assertEqual(actual.shape, expected.shape)
        # Bit-identical, not merely close.
        np.testing.assert_array_equal(actual, expected)

    def test_block_size_does_not_matter(self):
        import scipy.sparse as sp
        from superagent.refit import _join_embedding_and_tfidf

        rng = np.random.default_rng(1)
        embeddings = rng.normal(size=(53, 4))
        sparse = sp.csr_matrix(rng.normal(size=(53, 17)))
        one_shot = _join_embedding_and_tfidf(embeddings, sparse, block_rows=1000)
        many = _join_embedding_and_tfidf(embeddings, sparse, block_rows=7)
        np.testing.assert_array_equal(one_shot, many)

    def test_it_refuses_when_memory_is_clearly_insufficient(self):
        from superagent.refit import RefitUnavailable, _check_memory_headroom
        # 100 TiB cannot fit anywhere, so this must raise rather than try.
        with self.assertRaises(RefitUnavailable) as context:
            _check_memory_headroom(100 * 2**40)
        self.assertIn("GiB", str(context.exception))


class SelectionUntouchedTest(unittest.TestCase):
    """Assert on the code the modules can REACH, not on their prose."""

    def test_refit_module_cannot_reach_the_selector(self):
        """Selection code must not be reachable from the refit path.

        Checked by inspecting the module's actual imports rather than its text:
        a docstring may legitimately name the selector to explain why it is not
        used, so a substring search would test the wrong thing.
        """
        import ast

        root = Path(__file__).resolve().parents[1]
        for module in ("superagent/refit.py", "superagent/final_evaluator.py"):
            tree = ast.parse((root / module).read_text("utf-8"))
            imported = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    imported.append(node.module or "")
                    imported.extend(alias.name for alias in node.names)
            joined = " ".join(imported)
            self.assertNotIn("model_selector", joined, module)
            self.assertNotIn("select_best_model", joined, module)

    def test_refit_does_not_call_the_selector_at_runtime(self):
        """Belt and braces: the name is not even bound in the module."""
        import superagent.refit as refit_module
        self.assertFalse(hasattr(refit_module, "select_best_model"))


if __name__ == "__main__":
    unittest.main()
