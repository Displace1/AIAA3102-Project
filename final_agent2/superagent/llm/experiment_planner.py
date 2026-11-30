import json
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from superagent.experiment_plan import ExperimentPlan
from superagent.plan_validator import (
    PlanValidationError,
    PlanValidator,
)


class PlannerError(RuntimeError):
    pass


class PlannerResponseError(PlannerError):
    pass


@dataclass(frozen=True)
class PlannerDecision:
    action: str
    reason: str
    plan: Optional[ExperimentPlan]
    call_id: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    cost: Optional[Dict[str, Any]] = None

    def to_dict(self):
        data = asdict(self)
        if self.plan is not None:
            data["plan"] = self.plan.to_dict()
        return data


class LLMExperimentPlanner:
    """Uses an LLM to propose one validated experiment or stop."""

    def __init__(
        self,
        llm_client,
        temperature=0.1,
        max_tokens=2048,
        max_response_attempts=3,
        max_plan_repairs=1,
        use_lessons=False,
        lessons_path=None,
    ):
        self.llm_client = llm_client
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_response_attempts = max(1, int(max_response_attempts))
        # How many times a validator rejection is shown back to the model as a
        # conversation turn before the failure is surfaced to the controller.
        # 1 disables repair (a rejection propagates immediately).
        self.max_plan_repairs = max(1, int(max_plan_repairs))
        self.validator = PlanValidator()
        # Off by default so an existing run behaves exactly as before. Turning
        # it on injects the measured lessons for the task's modality, which is
        # the only difference between the two arms of the try_7 comparison.
        self.use_lessons = bool(use_lessons)
        self.lessons_path = lessons_path
        self._lessons_cache = None

    def plan_next(
        self,
        data_profile,
        experiment_history,
        existing_plans,
        remaining_budget_rmb,
        next_experiment_id,
    ):
        if not re.fullmatch(r"exp_\d{3,}", next_experiment_id):
            raise ValueError(
                "next_experiment_id must look like exp_003."
            )

        modality = data_profile["modality"]
        # Pass the declared metric and the smallest class's share so the schema
        # only advertises class_weight options those signals can justify.
        adapter_specs = self.validator.allowed_adapter_specs(
            modality,
            metric=data_profile.get("metric"),
            minority_rate=data_profile.get("minority_rate"),
        )
        if not adapter_specs:
            raise PlannerError(
                f"No allow-listed adapters support modality: {modality}"
            )

        messages = self._build_messages(
            data_profile=data_profile,
            experiment_history=experiment_history,
            existing_plans=existing_plans,
            remaining_budget_rmb=remaining_budget_rmb,
            next_experiment_id=next_experiment_id,
            adapter_specs=adapter_specs,
        )

        conversation = list(messages)
        plan_attempt = 0
        while True:
            plan_attempt += 1
            response, result = self._request_json(
                messages=conversation,
                token_limit=self.max_tokens,
            )
            try:
                decision = self._decision_from_response(
                    response=response,
                    data_profile=data_profile,
                    existing_plans=existing_plans,
                    next_experiment_id=next_experiment_id,
                    call_result=result,
                )
            except PlanValidationError as error:
                if plan_attempt >= self.max_plan_repairs:
                    raise
                print(
                    "      Plan rejected "
                    f"({plan_attempt}/{self.max_plan_repairs}), asking the "
                    f"planner to revise: {error}"
                )
                conversation = list(conversation) + [
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            response,
                            ensure_ascii=False,
                        ),
                    },
                    {
                        "role": "user",
                        "content": self._repair_instruction(
                            error,
                            adapter_specs,
                        ),
                    },
                ]
                continue

            if decision.action == "run_experiment":
                self._validate_gpu_oom_recovery(
                    plan=decision.plan,
                    experiment_history=experiment_history,
                    existing_plans=existing_plans,
                )
            return decision

    def _request_json(self, messages, token_limit):
        """Ask the model until it returns a parseable JSON object."""
        request_messages = list(messages)
        limit = token_limit
        response = None
        result = None
        last_error = None
        for response_attempt in range(1, self.max_response_attempts + 1):
            result = self.llm_client.chat(
                messages=request_messages,
                purpose="exploration",
                temperature=self.temperature,
                max_tokens=limit,
            )
            content = result.get("content")
            try:
                if not isinstance(content, str) or not content.strip():
                    raise PlannerResponseError(
                        "The LLM returned an empty planner response."
                    )
                response = self._parse_json_object(content)
                return response, result
            except PlannerResponseError as error:
                last_error = error
                if response_attempt >= self.max_response_attempts:
                    raise PlannerResponseError(
                        "Planner response remained unusable after "
                        f"{self.max_response_attempts} audited API calls: "
                        f"{error}"
                    ) from error
                if result.get("finish_reason") == "length" or not (
                    isinstance(content, str) and content.strip()
                ):
                    limit = min(max(limit * 2, 2048), 8192)
                request_messages = list(messages) + [
                    {
                        "role": "user",
                        "content": (
                            "The previous response was empty, truncated, or "
                            "invalid JSON. Return only one short JSON object "
                            "matching the requested schema. Do not include "
                            "analysis, Markdown, or code fences."
                        ),
                    }
                ]

        raise PlannerResponseError(
            f"Planner did not produce a response: {last_error}"
        )

    @staticmethod
    def _repair_instruction(error, adapter_specs):
        return (
            "The validator rejected your previous plan: "
            f"{error} \n"
            "Return one corrected JSON object with exactly the same schema. "
            "Pick a configuration that the stated limit allows. Do not repeat "
            "a configuration that was already executed. Allow-listed "
            "adapters: "
            + ", ".join(sorted(adapter_specs))
            + "."
        )

    def _lessons_text(self, data_profile):
        """Lesson block for this task's modality, or "" when disabled.

        Cached because the library is static for the life of a run. A load
        failure is raised rather than swallowed: continuing silently without
        the lessons would make the treatment arm indistinguishable from the
        control arm, and the experiment would report a null result for the
        wrong reason.
        """
        if not self.use_lessons:
            return ""
        from superagent.llm.planner_lessons import (
            format_lessons,
            lessons_for,
            load_lessons,
        )
        if self._lessons_cache is None:
            self._lessons_cache = load_lessons(self.lessons_path)
        modality = (data_profile or {}).get("modality")
        return format_lessons(lessons_for(self._lessons_cache, modality))

    def _build_messages(
        self,
        data_profile,
        experiment_history,
        existing_plans,
        remaining_budget_rmb,
        next_experiment_id,
        adapter_specs,
    ):
        compact_history = [
            self._compact_history_record(record)
            for record in experiment_history
        ]
        context = {
            "data_profile": data_profile,
            "completed_experiments": compact_history,
            "existing_plans": [
                plan.to_dict() for plan in existing_plans
            ],
            "remaining_budget_rmb": str(remaining_budget_rmb),
            "next_experiment_id": next_experiment_id,
            "allowed_adapters": adapter_specs,
        }

        system_message = (
            "You are the experiment planner inside a general-purpose "
            "classification SuperAgent. Decide whether to run exactly one "
            "new experiment or stop. Use only the supplied data profile, "
            "validation results, remaining budget, and allow-listed adapter "
            "schemas. Never use task names, dataset identities, test data, "
            "or test metrics. Never propose arbitrary Python code. Do not "
            "repeat a completed configuration. Return one JSON object only, "
            "without Markdown or commentary. If the latest image experiment "
            "failed with error_type gpu_out_of_memory, the next experiment "
            "must reduce batch_size, reduce image_size, or choose a smaller "
            "image model. Never repeat the resource configuration that ran "
            "out of GPU memory. A large train-validation gap does NOT by "
            "itself indicate overfitting: it is equally consistent with "
            "underfitting, where more capacity or longer training would help. "
            "Before proposing any change intended to reduce a gap, check "
            "whether validation accuracy is still improving across the "
            "completed experiments. If it is, capacity is the constraint and "
            "reducing it will lose accuracy. Only treat a gap as evidence of "
            "overfitting when validation accuracy has stopped improving while "
            "training accuracy keeps rising."
        )

        # Measured lessons for this modality, when enabled. Appended after the
        # fixed instructions so the behavioural rules above keep their position
        # at the start of the prompt.
        lessons_text = self._lessons_text(data_profile)
        if lessons_text:
            system_message = system_message + "\n\n" + lessons_text
        # How to read the data-volume probe, when the run produced one. The
        # signal is a measurement, not a rule, so it is described as evidence
        # with its own uncertainty rather than as an instruction.
        signal = data_profile.get("learning_signal") or {}
        if signal.get("available"):
            system_message += (
                "\n\nDATA-VOLUME SIGNAL (a measurement of this task, not a "
                "rule about tasks in general): validation accuracy was measured "
                f"at {signal.get('low_fraction', 0):.0%} and "
                f"{signal.get('high_fraction', 0):.0%} of the training rows. "
                f"The difference is {signal.get('delta_pp', 0):+.2f}pp, i.e. "
                f"{signal.get('pp_per_doubling', 0):+.2f}pp per doubling. "
                f"Verdict: {signal.get('signal')}. "
                f"{signal.get('guidance')}. "
                "Use it to choose the KIND of next step, not to skip a step "
                "you would otherwise take: this is two data points, and "
                "single-run noise on this project is about 1.5pp."
            )
        elif signal:
            system_message += (
                "\n\nDATA-VOLUME SIGNAL: unavailable for this task "
                f"({signal.get('reason', 'no reason recorded')}). Do not infer "
                "anything about data volume from its absence."
            )
        # Mechanism notes for adapters whose behaviour is not evident from the
        # parameter schema alone. Without this the planner sees four text
        # adapters that differ only in hyper-parameter names, and has no basis
        # to prefer a bag-of-words model over a sentence-embedding one.
        # Measured consequence of omitting it: in try_2 a newly added adapter was
        # registered, tested, and never once selected.
        #
        # These notes describe HOW each adapter builds features -- never which
        # task to use it for. Choosing by task identity is prohibited, so the
        # planner must decide from the data profile and the observed results.
        mechanism_notes = {
            "text_embedding_logistic": (
                "Features are dense vectors from a FIXED pretrained sentence "
                "encoder (no fine-tuning), optionally concatenated with word "
                "TF-IDF. Two encoders are available and they differ in "
                "capacity: the default produces 768-dimensional vectors, and a "
                "larger one produces 1024. The larger encoder is about 3.5x "
                "slower to encode and is only permitted on row counts where "
                "that cost fits the experiment timeout, so on a large table it "
                "will silently fall back to the default. Requesting it is still "
                "worth doing on mid-sized data. It represents meaning rather "
                "than exact word overlap, so paraphrases with different "
                "wording still look similar. Two consequences: (1) the first "
                "experiment pays a one-off encoding cost which later "
                "experiments inherit from a cache, and (2) it has far fewer "
                "features than TF-IDF (1-2k vs ~70k), so it is less prone to "
                "overfitting on small row counts but cannot memorise rare "
                "literal tokens."
            ),
            "text_pair_embedding_logistic": (
                "Same fixed-encoder features as text_embedding_logistic, "
                "arranged for two text columns. Two pair forms are available "
                "and they answer different questions. 'a_and_diff' produces "
                "[A, A-B]: the first text's own vector plus the difference, so "
                "the model sees what the first text is about AND how the two "
                "differ. 'diff' produces [A-B] only: just how they differ, with "
                "both texts' own content discarded. The difference alone is "
                "enough when the question is how far apart two texts are, but "
                "not when it is whether they mean the same thing, because a "
                "pair of unrelated long texts and a pair of paraphrased short "
                "ones can produce similar difference vectors. Prefer "
                "'a_and_diff' unless the experiments show the extra width "
                "hurting. The product term A*B was measured to hurt (9/9 "
                "seed-block combinations, with a width control ruling out "
                "dimensionality) and is refused by the adapter. Same one-off "
                "encoding cost, cached afterwards."
            ),
        }
        # The lexical-block note is attached to whichever embedding adapter
        # actually offers those parameters, rather than being a separate key
        # that would never match an adapter name.
        blocks_note = (
            "This adapter has TWO independent optional lexical blocks on top "
            "of the encoder features, switched by concat_tfidf (word n-grams) "
            "and concat_char_tfidf (character n-grams inside word boundaries, "
            "3-5 wide). They are not variants of one another. The word block "
            "restores exact word identity, which a pooled sentence vector "
            "loses. The character block describes surface form instead: digit "
            "width, punctuation, case patterns, suffixes and hyphenation, "
            "which survive neither pooling nor tokenisation. When two texts "
            "are near-identical in meaning but differ in that surface detail, "
            "the encoder alone cannot separate them. Both blocks widen the "
            "matrix (tens of thousands of columns for the word block, "
            "thousands for the character block) and both need STRONGER "
            "regularisation than the encoder alone: a C that fits a few "
            "thousand dense columns will overfit tens of thousands of sparse "
            "ones. Treat a lower C together with a lexical block as one "
            "coordinated change, and treat switching a block on as the same "
            "kind of step as changing representation, not as a "
            "hyper-parameter nudge."
        )
        present = {}
        for name, note in mechanism_notes.items():
            if name not in adapter_specs:
                continue
            parameters = (adapter_specs[name] or {}).get("parameters") or {}
            if "concat_char_tfidf" in parameters:
                note = note + " " + blocks_note
            present[name] = note
        if present:
            system_message += (
                "\n\nWhen several adapters are available, prefer to test a "
                "genuinely different FEATURE REPRESENTATION early rather than "
                "only tuning hyper-parameters of the same one: changes within "
                "one representation tend to move accuracy by well under one "
                "percentage point, while a different representation can move it "
                "by several."
                "\n\nMECHANISM NOTES (how each adapter builds features; use "
                "them to choose, never to identify the task):\n"
                + json.dumps(present, ensure_ascii=False, indent=2)
            )

        user_message = (
            "Choose the next action. For an experiment, return exactly: "
            '{"action":"run_experiment","adapter_name":"...",'
            '"hyperparameters":{...},"reason":"..."}. '
            "For stopping, return exactly: "
            '{"action":"stop","reason":"..."}. '
            "The program assigns the experiment ID; do not include one. "
            "All required hyperparameters must be present and no unknown "
            "hyperparameters are allowed.\n\nCONTEXT:\n"
            + json.dumps(context, ensure_ascii=False, indent=2)
        )
        return [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ]

    @staticmethod
    def _compact_history_record(record):
        if hasattr(record, "to_dict"):
            record = record.to_dict()
        if not isinstance(record, dict):
            raise TypeError(
                "Experiment history entries must be dictionaries or expose "
                "to_dict()."
            )

        allowed_keys = (
            "experiment_id",
            "model_name",
            "status",
            "validation_accuracy",
            "train_accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro",
            "balanced_accuracy",
            "roc_auc",
            "log_loss",
            "generalization_gap",
            "class_recall",
            "predicted_class_distribution",
            "majority_class_accuracy",
            "feature_count",
            "model_size_bytes",
            "prediction_time_seconds",
            "diagnosis",
            "training_time_seconds",
            "model_config",
            "error_type",
            "error_message",
            "epoch_count",
            "best_epoch",
            "peak_gpu_memory_mb",
            "early_stopped",
            "stopped_reason",
        )
        compact = {
            key: record.get(key)
            for key in allowed_keys
            if key in record
        }
        if "f1_macro" in record:
            compact["macro_f1"] = record.get("f1_macro")
        if "training_time_seconds" in record:
            compact["training_time"] = record.get("training_time_seconds")
        return compact

    @staticmethod
    def _validate_gpu_oom_recovery(
        plan,
        experiment_history,
        existing_plans,
    ):
        if plan is None or not experiment_history:
            return
        latest = experiment_history[-1]
        if hasattr(latest, "to_dict"):
            latest = latest.to_dict()
        if not isinstance(latest, dict):
            return
        if latest.get("error_type") != "gpu_out_of_memory":
            return

        failed_id = latest.get("experiment_id")
        failed_plan = next(
            (
                value
                for value in reversed(existing_plans)
                if value.experiment_id == failed_id
            ),
            None,
        )
        if failed_plan is None:
            raise PlannerResponseError(
                "Cannot validate GPU OOM recovery because the failed plan "
                "is missing from experiment history."
            )

        previous = failed_plan.hyperparameters
        proposed = plan.hyperparameters
        batch_reduced = (
            "batch_size" in previous
            and "batch_size" in proposed
            and proposed["batch_size"] < previous["batch_size"]
        )
        image_reduced = (
            "image_size" in previous
            and "image_size" in proposed
            and proposed["image_size"] < previous["image_size"]
        )
        model_scale = {
            "image_small_cnn": 1,
            "image_mobilenet_v3_small": 2,
            "image_resnet18": 3,
        }
        model_reduced = (
            plan.adapter_name in model_scale
            and failed_plan.adapter_name in model_scale
            and model_scale[plan.adapter_name]
            < model_scale[failed_plan.adapter_name]
        )
        if not (batch_reduced or image_reduced or model_reduced):
            raise PlannerResponseError(
                "After gpu_out_of_memory, the next image experiment must "
                "reduce batch_size, reduce image_size, or use a smaller model."
            )

    @staticmethod
    def _parse_json_object(content):
        stripped = content.strip()
        if stripped.startswith("```"):
            stripped = re.sub(
                r"^```(?:json)?\s*",
                "",
                stripped,
                flags=re.IGNORECASE,
            )
            stripped = re.sub(r"\s*```$", "", stripped)

        first_brace = stripped.find("{")
        last_brace = stripped.rfind("}")
        if first_brace < 0 or last_brace < first_brace:
            raise PlannerResponseError(
                "Planner response did not contain a JSON object."
            )

        json_text = stripped[first_brace : last_brace + 1]
        try:
            parsed = json.loads(json_text)
        except json.JSONDecodeError as error:
            raise PlannerResponseError(
                f"Planner returned invalid JSON: {error}"
            ) from error

        if not isinstance(parsed, dict):
            raise PlannerResponseError(
                "Planner response must be a JSON object."
            )
        return parsed

    def _decision_from_response(
        self,
        response,
        data_profile,
        existing_plans,
        next_experiment_id,
        call_result,
    ):
        action = response.get("action")
        reason = response.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise PlannerResponseError(
                "Planner response requires a non-empty reason."
            )

        metadata = {
            "call_id": call_result.get("call_id"),
            "usage": call_result.get("usage"),
            "cost": call_result.get("cost"),
        }

        if action == "stop":
            allowed_keys = {"action", "reason"}
            unknown = set(response) - allowed_keys
            if unknown:
                raise PlannerResponseError(
                    f"Stop response contains unknown keys: {sorted(unknown)}"
                )
            return PlannerDecision(
                action="stop",
                reason=reason.strip(),
                plan=None,
                **metadata,
            )

        if action != "run_experiment":
            raise PlannerResponseError(
                "action must be 'run_experiment' or 'stop'."
            )

        allowed_keys = {
            "action",
            "adapter_name",
            "hyperparameters",
            "reason",
        }
        unknown = set(response) - allowed_keys
        missing = allowed_keys - set(response)
        if unknown:
            raise PlannerResponseError(
                f"Experiment response contains unknown keys: {sorted(unknown)}"
            )
        if missing:
            raise PlannerResponseError(
                f"Experiment response is missing keys: {sorted(missing)}"
            )
        if not isinstance(response["adapter_name"], str):
            raise PlannerResponseError("adapter_name must be a string.")
        if not isinstance(response["hyperparameters"], dict):
            raise PlannerResponseError("hyperparameters must be an object.")

        plan = ExperimentPlan(
            experiment_id=next_experiment_id,
            adapter_name=response["adapter_name"],
            hyperparameters=response["hyperparameters"],
            reason=reason.strip(),
        )
        validated_plan = self.validator.validate_against_history(
            plan=plan,
            data_profile=data_profile,
            existing_plans=existing_plans,
        )
        return PlannerDecision(
            action="run_experiment",
            reason=reason.strip(),
            plan=validated_plan,
            **metadata,
        )
