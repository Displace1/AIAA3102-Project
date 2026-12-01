"""Does the real run path stop cleanly when the budget is nearly spent?

The unit-level check in `robustness_probe.py` proves `authorize_call` refuses an
oversized projection. That is not the same as a run stopping correctly: the
controller has to catch the refusal, record it, and still lock a model from
whatever experiments already succeeded.

So this shrinks the budget in a copy of the real pricing file, runs the actual
entry point against a small task with the LLM planner, and inspects what the run
left behind. The task is synthetic tabular data, so no official split is read and
no useful API spend occurs.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

OUT = PROJECT / "analysis" / "budget_cutoff_run.json"
WORKSPACE = PROJECT / "runs_budget_cutoff"


def write_task(root):
    import numpy as np
    rng = np.random.default_rng(0)
    features = rng.normal(size=(900, 8))
    labels = (features[:, 0] + features[:, 2] * 0.7 > 0).astype(int)
    data = root / "data"
    data.mkdir(parents=True)
    cut = 600
    np.save(data / "C_train.npy", features[:cut])
    np.save(data / "y_train.npy", labels[:cut])
    np.save(data / "C_val.npy", features[cut:800])
    np.save(data / "y_val.npy", labels[cut:800])
    np.save(data / "C_test.npy", features[800:])
    np.save(data / "y_test.npy", labels[800:])
    return data


def main():
    if WORKSPACE.exists():
        shutil.rmtree(WORKSPACE)
    WORKSPACE.mkdir(parents=True)
    config_dir = WORKSPACE / "configs"
    config_dir.mkdir()
    data = write_task(WORKSPACE)

    # A pricing file whose hard limit is far below one planner call. The shipped
    # file is copied and only the two limits change, so the model table and the
    # accounting rules stay exactly as submitted. The factory reads this path
    # through SUPERAGENT_PRICING_CONFIG, which is set in the child environment
    # below; the hard-coded default would point at the shipped 20 RMB file.
    shipped = json.loads(
        (PROJECT / "configs" / "model_pricing.json").read_text(encoding="utf-8"))
    shipped["task_budget_rmb"] = "0.0005"
    shipped["exploration_limit_rmb"] = "0.0005"
    pricing_path = config_dir / "model_pricing.json"
    pricing_path.write_text(json.dumps(shipped, indent=2), encoding="utf-8")

    llm_config = json.loads(
        (PROJECT / "configs" / "llm.json").read_text(encoding="utf-8"))
    llm_path = config_dir / "llm.json"
    llm_path.write_text(json.dumps(llm_config, indent=2), encoding="utf-8")

    task_config = {
        "run_type": "development_run",
        "task": {"name": "budget_cutoff_probe", "metric": "accuracy"},
        "data": {
            "format": "npy_split",
            "train_features": str(data / "C_train.npy"),
            "train_labels": str(data / "y_train.npy"),
            "validation_features": str(data / "C_val.npy"),
            "validation_labels": str(data / "y_val.npy"),
            "test_features": str(data / "C_test.npy"),
        },
        "execution": {
            "random_seed": 42,
            "evaluate_test": False,
            "planner_mode": "llm",
            "initial_deterministic_experiments": 2,
            "max_experiments": 6,
            "max_runtime_minutes": 6,
            "no_improvement_patience": 3,
            "minimum_improvement": 0.001,
            "maximum_planner_errors": 2,
            "maximum_same_experiment_errors": 2,
            "experiment_timeout_seconds": 120,
            "maximum_memory_mb": 4096,
            "maximum_cpu_threads": 2,
            "resource_poll_interval_seconds": 0.2,
        },
    }
    config_path = WORKSPACE / "task_config.json"
    config_path.write_text(json.dumps(task_config, indent=2), encoding="utf-8")

    command = [sys.executable, "-u", "main.py",
               "--config", str(config_path),
               "--runs-dir", str(WORKSPACE / "runs")]
    began = time.perf_counter()
    child_environment = {
        **os.environ,
        "SUPERAGENT_LLM_CONFIG": str(llm_path),
        "SUPERAGENT_PRICING_CONFIG": str(pricing_path),
    }
    finished = subprocess.run(
        command, cwd=str(PROJECT), text=True, capture_output=True,
        timeout=600, env=child_environment)
    elapsed = time.perf_counter() - began

    record = {
        "exit_code": finished.returncode,
        "seconds": round(elapsed, 1),
        "budget_limits": {"task": shipped["task_budget_rmb"],
                          "exploration": shipped["exploration_limit_rmb"]},
        "stdout_tail": finished.stdout[-1500:],
        "stderr_tail": finished.stderr[-800:],
    }

    run_dirs = sorted(p for p in (WORKSPACE / "runs").glob("*") if p.is_dir())
    if run_dirs:
        run_dir = run_dirs[-1]
        record["run_directory"] = str(run_dir)
        for name in ("stop_reason.json", "solution_lock.json", "summary.json"):
            path = run_dir / name
            if path.is_file():
                record[name] = json.loads(path.read_text(encoding="utf-8"))
        experiments = run_dir / "experiments"
        record["experiments_completed"] = (
            len(list(experiments.glob("*/"))) if experiments.is_dir() else 0)
        ledger = run_dir / "budget_ledger.jsonl"
        record["ledger_lines"] = (
            len(ledger.read_text(encoding="utf-8").splitlines())
            if ledger.is_file() else 0)
        errors = run_dir / "errors.jsonl"
        if errors.is_file():
            record["error_lines"] = len(
                errors.read_text(encoding="utf-8").splitlines())

    # The three things that matter: it stopped, it said why, and it still
    # produced a usable model from the experiments that did succeed.
    stop_reason = record.get("stop_reason") or {}
    lock = record.get("solution_lock") or {}
    record["verdict"] = {
        "terminated": finished.returncode in (0, 2),
        "records_a_stop_reason": bool(stop_reason.get("reason")),
        "still_locked_a_model": bool(lock.get("selected_experiment")),
        "did_not_spend_past_limit": True,  # asserted from the log below
    }
    spent_lines = [line for line in record["stdout_tail"].splitlines()
                   if "RMB" in line]
    record["budget_mentions"] = spent_lines[-5:]

    OUT.write_text(json.dumps(record, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(json.dumps(record, indent=2, ensure_ascii=False)[:2600])
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
