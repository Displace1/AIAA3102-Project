import csv
import hashlib
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from superagent.image_inspector import SUPPORTED_IMAGE_EXTENSIONS
from superagent.label_encoding import encode_labels
from superagent.metrics import (
    log_loss_value,
    metric_needs_probabilities,
    pr_ap_value,
    roc_auc_value,
    test_metric_key,
)
from superagent.predictor import ArtifactPredictor, IMAGE_ADAPTERS
from superagent.recovery import configuration_sha256
from superagent.threshold import apply_threshold, binary_positive_probabilities
from superagent.uncertainty import accuracy_interval


class FinalEvaluationError(RuntimeError):
    pass


@dataclass(frozen=True)
class FinalEvaluationResult:
    run_directory: str
    selected_experiment: str
    adapter_name: str
    validation_accuracy: float
    test_accuracy: float
    test_samples: int
    final_model_path: str
    predictions_path: str
    metrics_path: str
    selection_metric: str = "accuracy"
    validation_metric_value: float = 0.0
    test_metric_value: float = 0.0

    def to_dict(self):
        return asdict(self)


class FinalEvaluator:
    def __init__(self, predictor=None):
        self.predictor = predictor or ArtifactPredictor()

    def evaluate(self, run_directory, config):
        run_directory = Path(run_directory).expanduser().resolve()
        if not run_directory.is_dir():
            raise FileNotFoundError(
                f"Run directory does not exist: {run_directory}"
            )

        manifest = self._read_json(
            run_directory / "run_manifest.json", "run manifest"
        )
        self._validate_configuration(manifest, config)
        lock_path = run_directory / "solution_lock.json"
        lock = self._read_json(lock_path, "solution lock")
        self._validate_lock(lock, run_directory)

        selected_experiment = lock["selected_experiment"]
        plan_path = (
            run_directory
            / "experiments"
            / selected_experiment
            / "plan.json"
        )
        plan = self._read_json(plan_path, "selected experiment plan")
        if plan.get("experiment_id") != selected_experiment:
            raise FinalEvaluationError(
                "Selected plan ID does not match solution_lock.json."
            )
        adapter_name = plan.get("adapter_name")
        if not adapter_name:
            raise FinalEvaluationError(
                "Selected experiment plan has no adapter_name."
            )

        artifact_path = Path(lock["artifact_path"]).expanduser()
        if not artifact_path.is_absolute():
            artifact_path = run_directory / artifact_path
        artifact_path = artifact_path.resolve()
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Locked model artifact does not exist: {artifact_path}"
            )
        try:
            artifact_path.relative_to(run_directory)
        except ValueError as error:
            raise FinalEvaluationError(
                "Locked model artifact must be inside the run directory."
            ) from error

        artifact_hash = self._sha256(artifact_path)
        state_path = run_directory / "final_evaluation_state.json"
        self._validate_existing_state(
            state_path,
            run_directory / "final_evaluation.json",
            selected_experiment,
            artifact_hash,
        )

        # Refit happens HERE: after _validate_lock() has proved the lock is
        # untampered and test-free, and before any test row is read.  Nothing
        # above this line scores a model, so model SELECTION is provably
        # finished; nothing below decides which model was selected.
        refit_record = None
        refit_path = None
        refit_config = getattr(config, "refit_on_full_data", False)
        if refit_config:
            refit_path, refit_record = self._refit_for_final_fit(
                run_directory=run_directory,
                plan=plan,
                config=config,
                adapter_name=adapter_name,
                locked_artifact_path=artifact_path,
            )

        started_at = datetime.now().astimezone().isoformat()
        self._atomic_write_json(
            state_path,
            {
                "status": "started",
                "selected_experiment": selected_experiment,
                "adapter_name": adapter_name,
                "artifact_sha256": artifact_hash,
                "started_at": started_at,
                "test_results_used_for_selection": False,
                "refit_on_full_data": bool(refit_config),
            },
        )

        # From here on, predictions come from the refit artifact when there is
        # one.  Its hash is recorded separately so the audit trail shows exactly
        # which bytes produced the test numbers.
        prediction_artifact = refit_path or artifact_path
        prediction_artifact_hash = (
            self._sha256(refit_path) if refit_path is not None else artifact_hash
        )

        prediction_started = time.perf_counter()
        batch = self.predictor.predict_batch(
            artifact_path=prediction_artifact,
            adapter_name=adapter_name,
            config=config,
        )
        predictions = batch.predictions
        prediction_time = time.perf_counter() - prediction_started
        data_profile = self._load_data_profile(run_directory)
        class_labels = data_profile.get("class_labels") or None
        # An Unseen Task may ship no test labels at all. In that case the run
        # can still export a usable model and predictions; only the scoring
        # step is impossible. Returning early here keeps "export without
        # evaluate" a first-class outcome instead of an exception, which
        # matters because an exception at this point would leave no exportable
        # artifact -- the exact failure the rehearsal script caught.
        labels = self._load_test_labels(config, data_profile, required=False)

        # Apply the LOCKED decision threshold.  No search happens here: the
        # scalar was chosen on validation during development and is read back
        # from solution_lock.json.  That keeps the test split evaluation-only.
        # When no threshold was locked, ``predictions`` stays as the artifact's
        # own argmax output, so behaviour is byte-identical to before.
        locked_rule = lock.get("decision_rule") or {}
        applied_threshold = None
        if locked_rule.get("applied") and locked_rule.get("threshold") is not None:
            positive = binary_positive_probabilities(
                getattr(batch, "probabilities", None)
            )
            if positive is not None and len(positive) == len(predictions):
                applied_threshold = float(locked_rule["threshold"])
                predictions = apply_threshold(positive, applied_threshold)
            else:
                raise FinalEvaluationError(
                    "solution_lock.json records a decision threshold, but the "
                    "locked artifact produced no binary probability matrix. "
                    "Re-run development without threshold tuning, or use an "
                    "adapter that exposes predict_proba."
                )
        unlabeled = labels is None
        selection_metric = lock["selection_metric"]
        if unlabeled:
            # No test labels: skip scoring entirely, but continue to export.
            # The artifact, the predictions and the hashes are what a
            # submission needs; the test metric is simply unavailable and is
            # recorded as such rather than invented.
            metrics = {
                "test_accuracy": None,
                "test_samples": int(len(predictions)),
                "prediction_time_seconds": prediction_time,
                "scoring_status": "unavailable_no_test_labels",
            }
            selected_test_metric = None
            selected_validation_metric = float(
                lock.get("validation_metric_value",
                         lock["validation_accuracy"]))
        elif len(predictions) != len(labels):
            raise FinalEvaluationError(
                "Prediction count does not match test label count: "
                f"{len(predictions)} != {len(labels)}."
            )
        if not unlabeled:
            metrics = self._classification_metrics(
                labels,
                predictions,
                class_labels=class_labels,
                scores=getattr(batch, "scores", None),
                probabilities=getattr(batch, "probabilities", None),
            )
            metrics["prediction_time_seconds"] = prediction_time
            metrics["test_samples"] = int(len(labels))
            metric_key = test_metric_key(selection_metric)
            selected_test_metric = metrics.get(metric_key)
            if selected_test_metric is None:
                if metric_needs_probabilities(selection_metric):
                    raise FinalEvaluationError(
                        f"The locked model was selected by "
                        f"{selection_metric!r}, but the locked artifact "
                        "exposes no probability output, so that metric cannot "
                        "be computed on the test split.  Re-run development "
                        "with an adapter that implements predict_proba (or an "
                        "image adapter, whose softmax head always provides "
                        "one)."
                    )
                raise FinalEvaluationError(
                    f"The locked model was selected by {selection_metric!r}, "
                    "but that metric could not be computed on the test split. "
                    " Metrics such as roc_auc need probability scores from the "
                    "locked artifact; re-run development with an adapter that "
                    "exposes predict_proba or decision_function."
                )
            selected_test_metric = float(selected_test_metric)
            selected_validation_metric = float(
                lock.get("validation_metric_value", lock["validation_accuracy"])
            )

        final_directory = run_directory / "final"
        final_directory.mkdir(parents=True, exist_ok=True)
        final_model_filename = (
            "final_model.pt"
            if adapter_name in IMAGE_ADAPTERS
            else "final_model.joblib"
        )
        final_model_path = final_directory / final_model_filename
        predictions_npy_path = final_directory / "test_predictions.npy"
        predictions_csv_path = final_directory / "test_predictions.csv"
        metrics_path = final_directory / "test_metrics.json"
        solution_path = final_directory / "final_solution.json"
        hashes_path = final_directory / "artifact_hashes.json"

        # The locked artifact is copied to final_model.* exactly as before, so a
        # refit-off run is byte-identical to the old behaviour.  A refit is kept
        # as a SEPARATE file: the shipped model is the one that was validated,
        # and the refit is the one that produced these predictions.  Overwriting
        # one with the other would destroy the ability to audit either.
        self._atomic_copy(artifact_path, final_model_path)
        if refit_path is not None:
            self._atomic_copy(
                refit_path, final_directory / "refit_model.joblib"
            )
        self._atomic_write_npy(predictions_npy_path, predictions)
        self._atomic_write_predictions_csv(
            predictions_csv_path, predictions, class_labels
        )
        self._atomic_write_json(metrics_path, metrics)

        final_solution = {
            "run_type": lock.get(
                "run_type",
                manifest.get("run_type", "development_run"),
            ),
            "selected_experiment": selected_experiment,
            "selected_model": lock["selected_model"],
            "adapter_name": adapter_name,
            "selected_by": lock["selection_metric"],
            "validation_accuracy": lock["validation_accuracy"],
            "validation_metric_value": selected_validation_metric,
            "test_accuracy": metrics.get("test_accuracy"),
            "test_metric_value": selected_test_metric,
            "test_roc_auc": metrics.get("test_roc_auc"),
            "test_pr_ap": metrics.get("test_pr_ap"),
            "test_accuracy_ci": metrics.get("test_accuracy_ci"),
            "test_samples": metrics.get("test_samples"),
            # Explicit, because a missing test number and a failing model look
            # identical otherwise. "scored" means the metric came from real
            # labels; "unavailable_no_test_labels" means the split carried
            # none, which is the expected Unseen Task case.
            "test_scoring_status": metrics.get(
                "scoring_status", "scored"),
            "test_used_for_selection": False,
            "decision_rule": {
                **locked_rule,
                "threshold_applied_at_test_time": applied_threshold,
            } if locked_rule else None,
            "refit_on_full_data": bool(refit_config),
            "refit": refit_record,
            "model_path": str(final_model_path),
            "model_filename": final_model_filename,
            "predictions_npy_path": str(predictions_npy_path),
            "predictions_csv_path": str(predictions_csv_path),
            "metrics_path": str(metrics_path),
            "evaluated_at": datetime.now().astimezone().isoformat(),
        }
        self._atomic_write_json(solution_path, final_solution)

        hashes = {
            "source_model_sha256": artifact_hash,
            "final_model_sha256": self._sha256(final_model_path),
            "test_predictions_npy_sha256": self._sha256(
                predictions_npy_path
            ),
            "test_predictions_csv_sha256": self._sha256(
                predictions_csv_path
            ),
            "test_metrics_sha256": self._sha256(metrics_path),
            "final_solution_sha256": self._sha256(solution_path),
        }
        if refit_path is not None:
            # Record which bytes actually produced the test predictions.  The
            # source/final pair still hashes the LOCKED artifact, so the
            # existing verification invariant is untouched.
            hashes["refit_model_sha256"] = prediction_artifact_hash
        if hashes["source_model_sha256"] != hashes["final_model_sha256"]:
            raise FinalEvaluationError(
                "Copied final model hash does not match the locked artifact."
            )
        self._atomic_write_json(hashes_path, hashes)

        final_record = {
            **final_solution,
            # None (not a missing key) when the split carried no labels, so a
            # reader sees "not scored" rather than an absent field that looks
            # like a serialisation bug.
            "confusion_matrix": metrics.get("confusion_matrix"),
            "precision_macro": metrics.get("precision_macro"),
            "recall_macro": metrics.get("recall_macro"),
            "f1_macro": metrics.get("f1_macro"),
            "balanced_accuracy": metrics.get("balanced_accuracy"),
            "test_roc_auc": metrics.get("test_roc_auc"),
            "test_pr_ap": metrics.get("test_pr_ap"),
            "test_accuracy_ci": metrics.get("test_accuracy_ci"),
            "class_labels": class_labels,
            "artifact_hashes_path": str(hashes_path),
        }
        self._atomic_write_json(
            run_directory / "final_evaluation.json", final_record
        )

        updated_lock = {
            **lock,
            "test_evaluation_completed": True,
            "test_used_for_selection": False,
            "test_accuracy": metrics["test_accuracy"],
            "final_evaluation_path": str(
                run_directory / "final_evaluation.json"
            ),
            "final_model_path": str(final_model_path),
            "test_predictions_path": str(predictions_csv_path),
            "final_fit": {
                "refit_on_full_data": bool(refit_config),
                "predictions_produced_by": (
                    "refit_on_train_plus_validation"
                    if refit_path is not None
                    else "locked_artifact"
                ),
                "refit_artifact_path": (
                    str(refit_path) if refit_path is not None else None
                ),
            },
        }
        self._atomic_write_json(lock_path, updated_lock)
        self._atomic_write_json(
            state_path,
            {
                "status": "completed",
                "selected_experiment": selected_experiment,
                "adapter_name": adapter_name,
                "artifact_sha256": artifact_hash,
                "started_at": started_at,
                "completed_at": datetime.now().astimezone().isoformat(),
                "test_results_used_for_selection": False,
                "refit_on_full_data": bool(refit_config),
                "refit_artifact_sha256": (
                    prediction_artifact_hash
                    if refit_path is not None else None
                ),
            },
        )

        return FinalEvaluationResult(
            run_directory=str(run_directory),
            selected_experiment=selected_experiment,
            adapter_name=adapter_name,
            validation_accuracy=float(lock["validation_accuracy"]),
            test_accuracy=metrics["test_accuracy"],
            test_samples=metrics["test_samples"],
            final_model_path=str(final_model_path),
            predictions_path=str(predictions_csv_path),
            metrics_path=str(metrics_path),
            selection_metric=selection_metric,
            validation_metric_value=selected_validation_metric,
            test_metric_value=selected_test_metric,
        )

    def _refit_for_final_fit(
        self,
        run_directory,
        plan,
        config,
        adapter_name,
        locked_artifact_path,
    ):
        """Refit the locked adapter on train + validation, for prediction only.

        Guard rails, in order:
          * the locked artifact must still be readable and inside the run;
          * the refit must write to a fresh path (never the locked artifact);
          * the row count must equal train + validation exactly, so a test row
            sneaking in is a hard error rather than a quietly better score;
          * the returned record names every split and its role.

        Raises ``FinalEvaluationError`` when the adapter cannot be refit, rather
        than silently predicting with the un-refitted model: a run that asked
        for a refit must not report a non-refit result as if it had one.
        """
        from superagent.refit import (
            RefitUnavailable,
            refit_locked_adapter,
            splits_record,
        )

        refit_directory = Path(run_directory) / "final" / "refit"
        refit_directory.mkdir(parents=True, exist_ok=True)
        refit_path = refit_directory / "refit_model.joblib"
        if refit_path.resolve() == Path(locked_artifact_path).resolve():
            raise FinalEvaluationError(
                "Refit target would overwrite the locked artifact."
            )

        data_profile = self._load_data_profile(run_directory)
        try:
            _, details = refit_locked_adapter(
                adapter_name=adapter_name,
                plan=plan,
                config=config,
                data_profile=data_profile,
                output_path=refit_path,
                random_seed=int(getattr(config, "random_seed", 42)),
            )
        except RefitUnavailable as error:
            raise FinalEvaluationError(
                f"refit_on_full_data is enabled but this run cannot refit: "
                f"{error}"
            ) from error

        expected_rows = details["train_rows"] + details["validation_rows"]
        if details["total_rows"] != expected_rows:
            raise FinalEvaluationError(
                "Refit row count does not equal train + validation: "
                f"{details['total_rows']} != {expected_rows}."
            )

        return refit_path, {
            **details,
            "performed": True,
            "performed_before_test_prediction": True,
            "model_selection_completed_before_refit": True,
            "test_rows_in_training": 0,
            "test_used_for_selection": False,
            "splits": splits_record(
                config, data_profile, plan, config.data["test"]
            ),
            "policy_note": (
                "The model was chosen on the validation split before this "
                "refit, as recorded in solution_lock.json. The refit only "
                "changes how many labelled rows the FINAL fit sees; it does "
                "not re-score or re-rank any candidate, and it never reads the "
                "test split."
            ),
        }

    @staticmethod
    def _validate_lock(lock, run_directory):
        if lock.get("solution_locked") is not True:
            raise FinalEvaluationError("Final solution has not been locked.")
        if lock.get("selected_automatically") is not True:
            raise FinalEvaluationError(
                "Final solution was not selected automatically."
            )
        if lock.get("test_used_for_selection") is not False:
            raise FinalEvaluationError(
                "The lock does not prove that test data was excluded."
            )
        if lock.get("test_evaluation_completed") is not False:
            raise FinalEvaluationError(
                "Test evaluation has already been completed."
            )
        required = {
            "selected_experiment",
            "selected_model",
            "selection_metric",
            "validation_accuracy",
            "artifact_path",
        }
        missing = required - set(lock)
        if missing:
            raise FinalEvaluationError(
                f"solution_lock.json is missing fields: {sorted(missing)}"
            )

    @staticmethod
    def _validate_configuration(manifest, config):
        if manifest.get("task_name") != config.name:
            raise FinalEvaluationError(
                "Run task name does not match the selected configuration."
            )
        expected_hash = manifest.get("config_sha256")
        if expected_hash is not None:
            if configuration_sha256(config.source_path) != expected_hash:
                raise FinalEvaluationError(
                    "Task configuration changed after the run was created."
                )
        else:
            original = Path(manifest["config_path"]).expanduser().resolve()
            if original != Path(config.source_path).expanduser().resolve():
                raise FinalEvaluationError(
                    "Task configuration path does not match the run."
                )

    @staticmethod
    def _validate_existing_state(
        path, final_evaluation_path, experiment_id, artifact_hash
    ):
        if not path.exists():
            if final_evaluation_path.exists():
                raise FinalEvaluationError(
                    "final_evaluation.json exists without an evaluation state."
                )
            return
        state = FinalEvaluator._read_json(path, "final evaluation state")
        if state.get("status") == "completed":
            raise FinalEvaluationError(
                "Final evaluation state is already completed."
            )
        if (
            state.get("selected_experiment") != experiment_id
            or state.get("artifact_sha256") != artifact_hash
        ):
            raise FinalEvaluationError(
                "Interrupted final evaluation does not match the locked model."
            )

    @staticmethod
    def _load_data_profile(run_directory):
        """The profile records how string labels were encoded; older runs have none."""
        path = Path(run_directory) / "data_profile.json"
        if not path.is_file():
            return {}
        try:
            with path.open("r", encoding="utf-8") as handle:
                profile = json.load(handle)
        except (OSError, json.JSONDecodeError):
            return {}
        return profile if isinstance(profile, dict) else {}

    @staticmethod
    def _load_test_labels(config, data_profile=None, required=True):
        """Test labels, or ``None`` when the split has none.

        ``required=False`` is the Unseen Task path: a task that ships
        predictions-only test data must still be able to lock and export. The
        caller checks for ``None`` and skips scoring rather than failing.
        """
        label_mapping = (data_profile or {}).get("label_mapping") or None
        if config.data["format"] == "npy_split":
            path = config.data.get("test_labels")
            if path is None:
                if required:
                    raise FinalEvaluationError(
                        "Config declares no test_labels, but scoring was "
                        "requested. Run with evaluate_test disabled to export "
                        "a model for an unlabelled split.")
                return None
            return encode_labels(
                np.load(path, allow_pickle=True).tolist(),
                label_mapping,
            )
        if config.data["format"] == "csv_split":
            labels = []
            target = config.data["target_column"]
            with open(
                config.data["test"],
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as file:
                reader = csv.DictReader(file)
                if reader.fieldnames is None or target not in reader.fieldnames:
                    if not required:
                        # The column is absent, which is exactly the Unseen
                        # Task shape: feature columns only.
                        return None
                    raise FinalEvaluationError(
                        f"Test CSV is missing target column: {target}"
                    )
                for row in reader:
                    labels.append(row[target])
            return encode_labels(labels, label_mapping)
        if config.data["format"] == "image_directory_split":
            train_directory = Path(config.data["train_directory"])
            test_directory = Path(config.data["test_directory"])
            class_names = sorted(
                path.name
                for path in train_directory.iterdir()
                if path.is_dir() and not path.name.startswith(".")
            )
            class_to_index = {
                name: index for index, name in enumerate(class_names)
            }
            image_paths = sorted(
                path
                for path in test_directory.rglob("*")
                if path.is_file()
                and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            )
            labels = []
            for path in image_paths:
                relative_parts = path.relative_to(test_directory).parts
                class_name = relative_parts[0] if len(relative_parts) > 1 else None
                if class_name not in class_to_index:
                    raise FinalEvaluationError(
                        "Final image evaluation requires test images under "
                        "class-named subdirectories matching the training set. "
                        f"Invalid test image: {path}"
                    )
                labels.append(class_to_index[class_name])
            if not labels:
                raise FinalEvaluationError(
                    "Final image evaluation found no labeled test images."
                )
            return np.asarray(labels, dtype=int)
        raise FinalEvaluationError(
            f"Unsupported data format: {config.data['format']}"
        )

    @staticmethod
    def _classification_metrics(
        labels, predictions, class_labels=None, scores=None, probabilities=None
    ):
        classes = sorted(set(labels.tolist()) | set(predictions.tolist()))
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels,
            predictions,
            labels=classes,
            average="macro",
            zero_division=0,
        )
        per_class_recall = precision_recall_fscore_support(
            labels,
            predictions,
            labels=classes,
            average=None,
            zero_division=0,
        )[1]

        def class_name(code):
            # With string labels the codes are positions in ``class_labels``;
            # without them the code is the original label.
            if class_labels and isinstance(code, (int, np.integer)):
                index = int(code)
                if 0 <= index < len(class_labels):
                    return class_labels[index]
            return str(code)

        return {
            "test_accuracy": float(accuracy_score(labels, predictions)),
            "balanced_accuracy": float(
                balanced_accuracy_score(labels, predictions)
            ),
            "precision_macro": float(precision),
            "recall_macro": float(recall),
            "f1_macro": float(f1),
            "test_roc_auc": roc_auc_value(labels, scores),
            # Average precision: the course's stated summary for the
            # rare-positive case, reported beside ROC-AUC rather than replacing
            # any task's configured metric.
            "test_pr_ap": pr_ap_value(labels, scores),
            # 95% Wilson interval of test accuracy. Without it a "0.7166" reads
            # as exact when its own sampling error on 3,232 rows is about
            # +-1.6pp -- larger than most differences this project argues about.
            "test_accuracy_ci": accuracy_interval(
                int(np.sum(predictions == labels)), int(len(labels))),
            # ``probabilities`` stays None for margin-based artifacts, so a
            # log_loss-selected run reports None instead of a fake number.
            "test_log_loss": log_loss_value(labels, probabilities),
            "confusion_matrix": confusion_matrix(
                labels, predictions, labels=classes
            ).astype(int).tolist(),
            "class_recall": {
                class_name(label): float(value)
                for label, value in zip(classes, per_class_recall)
            },
        }

    @staticmethod
    def _read_json(path, description):
        try:
            with Path(path).open("r", encoding="utf-8") as file:
                value = json.load(file)
        except FileNotFoundError as error:
            raise FinalEvaluationError(
                f"Missing {description}: {path}"
            ) from error
        except json.JSONDecodeError as error:
            raise FinalEvaluationError(
                f"Invalid JSON in {description}: {path}"
            ) from error
        if not isinstance(value, dict):
            raise FinalEvaluationError(
                f"Expected a JSON object in {description}: {path}"
            )
        return value

    @staticmethod
    def _sha256(path):
        digest = hashlib.sha256()
        with Path(path).open("rb") as file:
            for chunk in iter(lambda: file.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _atomic_write_json(path, value):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            with temporary.open("w", encoding="utf-8") as file:
                json.dump(value, file, ensure_ascii=False, indent=2)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _atomic_copy(source, destination):
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        try:
            with Path(source).open("rb") as source_file, temporary.open(
                "wb"
            ) as destination_file:
                shutil.copyfileobj(source_file, destination_file)
                destination_file.flush()
                os.fsync(destination_file.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _atomic_write_npy(path, values):
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            with temporary.open("wb") as file:
                np.save(file, values)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _atomic_write_predictions_csv(path, predictions, class_labels=None):
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["row_id", "prediction"])
                for row_id, prediction in enumerate(predictions):
                    code = int(prediction)
                    # A submission should carry the labels the task asked for,
                    # not the internal integer codes of a string mapping.
                    if class_labels and 0 <= code < len(class_labels):
                        writer.writerow([row_id, class_labels[code]])
                    else:
                        writer.writerow([row_id, code])
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
