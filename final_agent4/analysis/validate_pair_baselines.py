"""Check the pair-form baselines will actually run, on every text-pair task.

This is the point of the change: both pair forms must be measured under equal
conditions, and that only happens if the fixed baseline list runs far enough to
include the controlled pair (exp_005 [A, A-B] and exp_006 [A-B]). A config whose
`initial_deterministic_experiments` is smaller than the pair's position would
leave the comparison to the planner, which is what happened in every earlier
run.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from analysis import freeze_all_tasks as freeze  # noqa: E402
from superagent.experiment_registry import ExperimentRegistry  # noqa: E402

PAIR_TASKS = {"task2", "qqp", "mrpc"}


def main():
    problems = []
    print(f"{'task':<16}{'baselines':>10}{'max_exp':>9}  pair forms in baselines")
    with tempfile.TemporaryDirectory() as workspace:
        for name in freeze.all_task_names():
            work = Path(workspace) / name
            work.mkdir()
            _, config = freeze.build_config(name, work)
            execution = config["execution"]
            initial = execution["initial_deterministic_experiments"]

            # What the registry would actually plan for this task's shape.
            columns = (config["data"].get("columns") or {}).get("text") or []
            modality = "text_pair" if len(columns) == 2 else "text"
            plans = ExperimentRegistry(random_seed=42).default_plans_for(
                {"modality": modality})
            forms = [p.hyperparameters.get("pair_form")
                     for p in plans[:initial]
                     if p.hyperparameters.get("pair_form")]

            print(f"{name:<16}{initial:>10}{execution['max_experiments']:>9}"
                  f"  {forms}")

            if len(plans) < initial:
                problems.append(
                    f"{name}: asks for {initial} baselines but the registry "
                    f"offers only {len(plans)}")

            if name in PAIR_TASKS:
                distinct = set(forms)
                if distinct != {"a_and_diff", "diff"}:
                    problems.append(
                        f"{name}: both pair forms should appear in the baseline "
                        f"window, found {sorted(distinct)}")
                if execution["max_experiments"] <= initial:
                    problems.append(
                        f"{name}: max_experiments {execution['max_experiments']} "
                        f"leaves no room to explore after {initial} baselines")

    print()
    if problems:
        print(f"{len(problems)} PROBLEM(S):")
        for problem in problems:
            print(f"  {problem}")
        return 1
    print("every text-pair task runs both pair forms under equal conditions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
