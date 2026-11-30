"""Dump every metric recorded for one task in the current LLM freeze.

Mirror of `dump_try4_metrics` for the agent side, so the two can be read side by
side. The earlier run recorded a narrower set (accuracy, macro_f1,
balanced_accuracy, minority_recall, class_weight); the current one records the
full evaluation block including CI, PR-AP, ROC-AUC, log-loss and the confusion
matrix. Printing the keys makes that asymmetry visible instead of implying a
metric was equal when it was simply never measured on one side.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RECORD = PROJECT / "analysis" / "freeze_record_llm.json"


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "mrpc"
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    entry = (record.get("tasks") or {}).get(task)
    if entry is None:
        raise SystemExit(f"no record for {task}")

    print(f"=== current agent freeze: {task} ===")
    print(f"  planner_mode : {record.get('planner_mode')}")
    print(f"  code_sha256  : {record.get('code_sha256')}")
    print(f"  started      : {entry.get('started_at')}")
    print(f"  finished     : {entry.get('finished_at')}")
    print(f"  agent_seconds: {entry.get('agent_seconds')}")
    print(f"  test_seconds : {entry.get('test_seconds')}")

    config = entry.get("config") or {}
    execution = config.get("execution") or {}
    print("\nexecution budget:")
    for key in ("max_experiments", "max_runtime_minutes",
                "experiment_timeout_seconds", "maximum_cpu_threads",
                "maximum_memory_mb", "initial_deterministic_experiments"):
        print(f"  {key:<32} {execution.get(key)}")
    print(f"  metric                           "
          f"{(config.get('task') or {}).get('metric')}")

    lock = entry.get("lock") or {}
    print("\nselection:")
    for key, value in lock.items():
        print(f"  {key:<32} {value}")

    stop = entry.get("stop") or {}
    print("\nstop:")
    for key, value in stop.items():
        print(f"  {key:<32} {value}")

    tokens = entry.get("tokens") or {}
    print("\ntokens and cost:")
    for key, value in tokens.items():
        print(f"  {key:<32} {value}")

    test = entry.get("test") or {}
    print("\ntest metrics (all recorded fields):")
    for key in sorted(test):
        value = test[key]
        if isinstance(value, dict):
            print(f"  {key}:")
            for inner_key, inner_value in value.items():
                print(f"      {inner_key:<26} {inner_value}")
        elif isinstance(value, float):
            print(f"  {key:<32} {value:.6f}")
        else:
            print(f"  {key:<32} {value}")

    print("\nper-experiment (validation):")
    experiments = entry.get("experiments") or []
    if experiments:
        keys = []
        for experiment in experiments:
            for key in experiment:
                if key not in keys:
                    keys.append(key)
        print("  fields:", keys)
        for experiment in experiments:
            print(f"  --- {experiment.get('experiment')} "
                  f"{experiment.get('adapter')}")
            for key in keys:
                if key == "experiment":
                    continue
                value = experiment.get(key)
                if isinstance(value, float):
                    print(f"      {key:<22} {value:.6f}")
                else:
                    print(f"      {key:<22} {value}")


if __name__ == "__main__":
    main()
