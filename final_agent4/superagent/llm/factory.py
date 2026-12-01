import json
import os
from pathlib import Path

from superagent.llm.budget_manager import (
    BudgetManager,
)
from superagent.llm.budgeted_client import (
    BudgetedLLMClient,
)
from superagent.llm.client import LLMClient
from superagent.llm.experiment_planner import (
    LLMExperimentPlanner,
)


def build_experiment_planner(
    project_root,
    run_directory,
):
    # Both config paths can be redirected by environment variable. Without this
    # an operator cannot change the LLM endpoint or the budget limits for a
    # single run: the paths were hard-coded to ``project_root/configs``, which
    # meant editing a task config had no effect on either. That is a deployment
    # defect, not a convenience: on an unseen task the only way to raise or lower
    # the spend ceiling would be to edit the shipped tree, which a frozen
    # submission must not do.
    llm_config_path = Path(os.environ.get(
        "SUPERAGENT_LLM_CONFIG",
        str(project_root / "configs" / "llm.json")))
    pricing_config_path = Path(os.environ.get(
        "SUPERAGENT_PRICING_CONFIG",
        str(project_root / "configs" / "model_pricing.json")))

    with llm_config_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        llm_config = json.load(file)

    raw_client = LLMClient(
        endpoint=llm_config["endpoint"],
        model=llm_config["model"],
        log_path=(
            run_directory
            / "llm_calls.jsonl"
        ),
        api_key_environment_variable=(
            llm_config[
                "api_key_environment_variable"
            ]
        ),
        timeout_seconds=llm_config[
            "timeout_seconds"
        ],
        max_retries=llm_config[
            "max_retries"
        ],
        retry_base_seconds=llm_config.get("retry_base_seconds", 1),
        retry_max_seconds=llm_config.get("retry_max_seconds", 8),
    )

    budget_manager = BudgetManager(
        pricing_config_path=pricing_config_path,
        ledger_path=(
            run_directory
            / "budget_ledger.jsonl"
        ),
        model_name=llm_config["model"],
    )

    budgeted_client = BudgetedLLMClient(
        llm_client=raw_client,
        budget_manager=budget_manager,
    )

    planner = LLMExperimentPlanner(
        llm_client=budgeted_client,
        temperature=llm_config.get(
            "planner_temperature",
            0.1,
        ),
        max_tokens=llm_config.get(
            "planner_max_tokens",
            2048,
        ),
        max_response_attempts=llm_config.get(
            "planner_response_attempts",
            3,
        ),
        max_plan_repairs=llm_config.get(
            "planner_plan_repairs",
            2,
        ),
        # try_7 A/B switch. Three levels, cheapest to override last:
        #   1. default off, so an untouched checkout reproduces prior runs
        #   2. configs/llm.json may set planner_use_lessons
        #   3. AIGC_PLANNER_LESSONS=1 in the environment turns it on
        #
        # The environment override exists so the two arms of the comparison can
        # be run from the SAME config file. Editing a shared config between runs
        # would put a second difference between the arms and make any result
        # ambiguous.
        use_lessons=_lessons_enabled(llm_config),
        lessons_path=llm_config.get("planner_lessons_path"),
    )

    return planner, budget_manager


def _lessons_enabled(llm_config):
    override = os.environ.get("AIGC_PLANNER_LESSONS")
    if override is not None:
        return override.strip().lower() in {"1", "true", "yes", "on"}
    return bool(llm_config.get("planner_use_lessons", False))
