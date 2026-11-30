"""Run final_agent end to end on both official tasks, deterministically.

What this answers that the offline experiments could not
--------------------------------------------------------
Every comparison so far was made by hand, fitting models directly and scoring
them. That is not the same as asking the SHIPPED AGENT to choose. The agent
selects on the official validation split, through its own selector, and locks
whatever wins. If `exp_005` (bge-large, diff form, character block) does not win
there, then adding it changed nothing that a real run would use -- which is
exactly what happened to target encoding in try_2: implemented, tested, never
selected.

So this runs the real entry point twice per task, exactly as the assignment
specifies:

    1. agent develops on train/validation and writes solution_lock.json
    2. --final-evaluate-run scores the locked model on test once

Deterministic planner, so the comparison is about the models rather than about
LLM variance. Note what that trades away: it measures whether the fixed baseline
list finds the better configuration, not whether an LLM would have.

test.csv is read exactly once per task, by the final evaluator, after a lock
exists.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

FINAL_PROJECT = Path(r"d:\nya\AIAA3102\Final Project")
OUT = PROJECT / "analysis" / "final_agent_official_run.json"
WORKSPACE = PROJECT / "runs_official_final"

TASKS = {
    "task1": {
        "data": FINAL_PROJECT / "Released_Task1-In_Vehicle_Coupon_Recommendation"
                / "in_vehicle_coupon_recommendation",
        "baseline_experiments": 2,
        "format": "npy_split",
    },
    "task2": {
        "data": FINAL_PROJECT / "Released_Task2-Headlines_CTR"
                / "Released_Task2-Headlines_CTR",
        "baseline_experiments": 5,
        "format": "csv_split",
    },
}


def build_config(task_name, spec, work_root):
    if spec["format"] == "npy_split":
        data = {
            "format": "npy_split",
            "train_features": str(spec["data"] / "C_train.npy"),
            "train_labels": str(spec["data"] / "y_train.npy"),
            "validation_features": str(spec["data"] / "C_val.npy"),
            "validation_labels": str(spec["data"] / "y_val.npy"),
            "test_features": str(spec["data"] / "C_test.npy"),
            "test_labels": str(spec["data"] / "y_test.npy"),
        }
    else:
        data = {
            "format": "csv_split",
            "train": str(spec["data"] / "train.csv"),
            "validation": str(spec["data"] / "val.csv"),
            "test": str(spec["data"] / "test.csv"),
            "target_column": "label_pairwise",
            "columns": {"text": ["headline_A", "headline_B"]},
        }

    config = {
        "run_type": "official_report_run",
        "task": {"name": f"final_agent_{task_name}", "metric": "accuracy"},
        "data": data,
        "execution": {
            "random_seed": 42,
            "evaluate_test": False,
            "planner_mode": "deterministic",
            "initial_deterministic_experiments": spec["baseline_experiments"],
            "max_experiments": spec["baseline_experiments"],
            "max_runtime_minutes": 120,
            "no_improvement_patience": 3,
            "minimum_improvement": 0.001,
            "maximum_planner_errors": 2,
            "maximum_same_experiment_errors": 2,
            "experiment_timeout_seconds": 3600,
            "maximum_memory_mb": 8192,
            "maximum_cpu_threads": 8,
            "resource_poll_interval_seconds": 0.2,
        },
    }
    path = work_root / "task_config.json"
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return path


def run(command, label):
    print(f"\n$ {' '.join(str(p) for p in command)}", flush=True)
    began = time.perf_counter()
    finished = subprocess.run(
        [str(p) for p in command], cwd=str(PROJECT), text=True,
        capture_output=True, env={**os.environ})
    elapsed = time.perf_counter() - began
    print(f"[{label}] exit {finished.returncode} in {elapsed:.0f}s", flush=True)
    if finished.returncode != 0:
        print(finished.stdout[-1500:], flush=True)
        print("STDERR:\n" + finished.stderr[-2000:], flush=True)
    return finished.returncode, elapsed, finished.stdout


def main():
    if WORKSPACE.exists():
        shutil.rmtree(WORKSPACE)
    WORKSPACE.mkdir(parents=True)

    report = {"planner_mode": "deterministic", "tasks": {}}

    for task_name, spec in TASKS.items():
        work_root = WORKSPACE / task_name
        work_root.mkdir(parents=True)
        print(f"\n{'#' * 64}\n# {task_name}\n{'#' * 64}", flush=True)
        config_path = build_config(task_name, spec, work_root)
        runs_dir = work_root / "runs"

        code, seconds, _ = run(
            [sys.executable, "-u", "main.py", "--config", config_path,
             "--runs-dir", runs_dir], f"{task_name}-agent")
        record = {"agent_exit_code": code, "agent_seconds": round(seconds, 1)}
        if code != 0:
            report["tasks"][task_name] = {**record, "completed": False}
            continue

        run_dirs = sorted(p for p in runs_dir.glob("*") if p.is_dir())
        if not run_dirs:
            report["tasks"][task_name] = {**record, "completed": False,
                                          "reason": "no run directory"}
            continue
        run_dir = run_dirs[-1]
        record["run_directory"] = str(run_dir)

        # Which experiments ran, and what each scored. This is the evidence that
        # decides whether exp_005 was even reached.
        experiment_rows = []
        experiments_dir = run_dir / "experiments"
        if experiments_dir.is_dir():
            for exp_dir in sorted(experiments_dir.iterdir()):
                if not exp_dir.is_dir():
                    continue
                plan_path = exp_dir / "plan.json"
                metrics_path = exp_dir / "metrics.json"
                entry = {"experiment": exp_dir.name}
                if plan_path.is_file():
                    plan = json.loads(plan_path.read_text(encoding="utf-8"))
                    entry["adapter"] = plan.get("adapter_name")
                    entry["hyperparameters"] = plan.get("hyperparameters")
                if metrics_path.is_file():
                    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                    entry["validation_accuracy"] = metrics.get(
                        "validation_accuracy")
                    entry["feature_count"] = metrics.get("feature_count")
                    entry["status"] = "success"
                else:
                    entry["status"] = "no metrics"
                experiment_rows.append(entry)
        record["experiments"] = experiment_rows

        lock_path = run_dir / "solution_lock.json"
        if not lock_path.is_file():
            report["tasks"][task_name] = {**record, "completed": False,
                                          "reason": "no solution lock"}
            continue
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        record.update({
            "selected_experiment": lock.get("selected_experiment"),
            "selected_model": lock.get("selected_model"),
            "validation_accuracy": lock.get("validation_accuracy"),
            "test_used_for_selection": lock.get("test_used_for_selection"),
        })

        code, seconds, _ = run(
            [sys.executable, "-u", "main.py", "--config", config_path,
             "--final-evaluate-run", run_dir], f"{task_name}-test")
        record["test_exit_code"] = code
        record["test_seconds"] = round(seconds, 1)

        metrics_path = run_dir / "final" / "test_metrics.json"
        if metrics_path.is_file():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            record["completed"] = True
            record["test_accuracy"] = metrics.get("test_accuracy")
            record["test_samples"] = metrics.get("test_samples")
            record["test_accuracy_ci"] = metrics.get("test_accuracy_ci")
            record["test_pr_ap"] = metrics.get("test_pr_ap")
        else:
            record["completed"] = False
            record["reason"] = "no test metrics"
        report["tasks"][task_name] = record
        OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n{'=' * 68}\nFINAL AGENT OFFICIAL RUN\n{'=' * 68}")
    for task_name, record in report["tasks"].items():
        print(f"\n{task_name}:")
        for entry in record.get("experiments", []):
            hp = entry.get("hyperparameters") or {}
            form = hp.get("pair_form", "full")
            enc = str(hp.get("embedding_model", "")).split("/")[-1]
            print(f"  {entry['experiment']:<10} "
                  f"val {entry.get('validation_accuracy')}  "
                  f"{entry.get('adapter')}  "
                  f"form={form} encoder={enc} "
                  f"features={entry.get('feature_count')}")
        if record.get("completed"):
            ci = record.get("test_accuracy_ci") or {}
            print(f"  -> selected {record['selected_experiment']} "
                  f"({record['selected_model']})")
            print(f"  -> test {record['test_accuracy']:.4f} "
                  f"CI [{ci.get('ci_low', 0):.4f}, {ci.get('ci_high', 0):.4f}] "
                  f"on {record['test_samples']} rows")
        else:
            print(f"  -> NOT COMPLETED: {record.get('reason')}")

    # json.dumps has no `encoding` parameter -- it returns str, and the encoding
    # belongs to write_text. Passing it to dumps raises TypeError AFTER the run
    # has finished, which is how the first two attempts lost their summary while
    # the results themselves were fine on disk.
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
