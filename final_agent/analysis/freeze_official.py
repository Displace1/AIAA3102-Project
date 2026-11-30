"""Freeze final_agent and record its official-task results with provenance.

What "frozen" has to mean to be worth anything
----------------------------------------------
The submission rule is that every reported number comes from the same final
version of the agent. So a freeze is only meaningful if it pins WHAT ran, not
just what it scored. This script therefore records, before running anything:

    * a SHA-256 over every source file that can affect a result (superagent/,
      adapters/, configs/, main.py)
    * the environment versions that change floating-point behaviour or estimator
      defaults
    * the exact config each task used

and then runs the assignment's two-step protocol unchanged:

    1. agent develops on train/validation, writes solution_lock.json
    2. --final-evaluate-run scores the locked model on test, once

Deterministic planner. That is a deliberate limit, stated rather than hidden: it
measures what the shipped baseline list achieves, not what an LLM planner would
explore. Both are legitimate, but the numbers are not interchangeable.

The code hash is the part that makes the result auditable later. If the tree
changes after this run, the hash will not match, and the report can say so
instead of silently mixing numbers from different versions -- which is the
error this project recorded as mistake #14 ("quoting numbers across versions").
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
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
OUT = PROJECT / "analysis" / "freeze_record.json"
WORKSPACE = PROJECT / "runs_frozen"

# Every directory whose contents can change a score. Excluded on purpose: tests,
# analysis scripts and run outputs, none of which the agent reads at runtime.
HASHED_PATHS = ["main.py", "superagent", "adapters", "configs"]

TASKS = {
    "task1": {
        "data": FINAL_PROJECT / "Released_Task1-In_Vehicle_Coupon_Recommendation"
                / "in_vehicle_coupon_recommendation",
        "format": "npy_split",
        "baseline_experiments": 2,
    },
    "task2": {
        "data": FINAL_PROJECT / "Released_Task2-Headlines_CTR"
                / "Released_Task2-Headlines_CTR",
        "format": "csv_split",
        "baseline_experiments": 5,
    },
}


def code_fingerprint():
    """SHA-256 over the agent's source, plus a per-file breakdown for diffs."""
    digest = hashlib.sha256()
    per_file = {}
    for relative in HASHED_PATHS:
        target = PROJECT / relative
        files = ([target] if target.is_file()
                 else sorted(p for p in target.rglob("*.py")))
        for path in files:
            if "__pycache__" in path.parts:
                continue
            blob = path.read_bytes()
            per_file[str(path.relative_to(PROJECT))] = hashlib.sha256(
                blob).hexdigest()
    for name in sorted(per_file):
        digest.update(name.encode("utf-8"))
        digest.update(per_file[name].encode("ascii"))
    return digest.hexdigest(), per_file


def environment_record():
    import numpy
    import sklearn
    record = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "sklearn": sklearn.__version__,
    }
    try:
        import scipy
        record["scipy"] = scipy.__version__
    except ImportError:
        pass
    try:
        import torch
        record["torch"] = torch.__version__
    except ImportError:
        pass
    try:
        import sentence_transformers
        record["sentence_transformers"] = sentence_transformers.__version__
    except ImportError:
        pass
    return record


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
        "task": {"name": f"frozen_{task_name}", "metric": "accuracy"},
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
    return path, config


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
    return finished.returncode, elapsed


def collect(run_dir):
    """Every experiment's score, and the final test record."""
    record = {}
    experiments = []
    directory = run_dir / "experiments"
    if directory.is_dir():
        for exp_dir in sorted(directory.iterdir()):
            if not exp_dir.is_dir():
                continue
            entry = {"experiment": exp_dir.name}
            plan_path = exp_dir / "plan.json"
            if plan_path.is_file():
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                entry["adapter"] = plan.get("adapter_name")
                entry["hyperparameters"] = plan.get("hyperparameters")
            metrics_path = exp_dir / "metrics.json"
            if metrics_path.is_file():
                metrics = json.loads(
                    metrics_path.read_text(encoding="utf-8"))
                entry["validation_accuracy"] = metrics.get(
                    "validation_accuracy")
                entry["feature_count"] = metrics.get("feature_count")
            experiments.append(entry)
    record["experiments"] = experiments

    lock_path = run_dir / "solution_lock.json"
    if lock_path.is_file():
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        record["lock"] = {
            "selected_experiment": lock.get("selected_experiment"),
            "selected_model": lock.get("selected_model"),
            "validation_accuracy": lock.get("validation_accuracy"),
            "selection_metric": lock.get("selection_metric"),
            "test_used_for_selection": lock.get("test_used_for_selection"),
            "decision_threshold": (lock.get("decision_rule") or {}).get(
                "threshold"),
            "majority_baseline": lock.get("majority_baseline"),
            "warnings": lock.get("warnings"),
        }

    stop_path = run_dir / "stop_reason.json"
    if stop_path.is_file():
        stop = json.loads(stop_path.read_text(encoding="utf-8"))
        record["stop"] = {
            "reason": stop.get("reason"),
            "completed_experiments": stop.get("completed_experiments"),
            "llm_cost_rmb": stop.get("llm_cost_rmb"),
        }

    final_path = run_dir / "final" / "test_metrics.json"
    if final_path.is_file():
        metrics = json.loads(final_path.read_text(encoding="utf-8"))
        record["test"] = {
            "accuracy": metrics.get("test_accuracy"),
            "samples": metrics.get("test_samples"),
            "ci": metrics.get("test_accuracy_ci"),
            "pr_ap": metrics.get("test_pr_ap"),
            "roc_auc": metrics.get("test_roc_auc"),
            "f1_macro": metrics.get("f1_macro"),
        }
    return record


def main():
    if WORKSPACE.exists():
        shutil.rmtree(WORKSPACE)
    WORKSPACE.mkdir(parents=True)

    # No cache seeding. The embedding cache lives under each run directory and
    # its name is generated by the agent, so there is no path to pre-populate.
    # Re-encoding bge-large costs about seven minutes for this task; paying that
    # once for a clean, self-contained freeze is the right trade against the risk
    # of a stale array silently entering a reported result.
    print("\n=== freezing ===", flush=True)
    code_hash, per_file = code_fingerprint()
    environment = environment_record()
    print(f"  code sha256 {code_hash[:16]}...  ({len(per_file)} files)",
          flush=True)
    print(f"  python {environment['python']}, "
          f"sklearn {environment['sklearn']}, "
          f"numpy {environment['numpy']}", flush=True)

    record = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "code_sha256": code_hash,
        "file_count": len(per_file),
        "per_file_sha256": per_file,
        "environment": environment,
        "planner_mode": "deterministic",
        "planner_mode_note": (
            "Deterministic: measures what the fixed baseline list achieves. "
            "An LLM planner may explore differently; these numbers do not "
            "describe that."),
        "tasks": {},
    }

    for task_name, spec in TASKS.items():
        work_root = WORKSPACE / task_name
        work_root.mkdir(parents=True)
        print(f"\n{'#' * 64}\n# {task_name}\n{'#' * 64}", flush=True)
        config_path, config = build_config(task_name, spec, work_root)
        runs_dir = work_root / "runs"

        entry = {"config": config}
        code, seconds = run(
            [sys.executable, "-u", "main.py", "--config", config_path,
             "--runs-dir", runs_dir], f"{task_name}-agent")
        entry["agent_exit_code"] = code
        entry["agent_seconds"] = round(seconds, 1)
        if code != 0:
            entry["completed"] = False
            record["tasks"][task_name] = entry
            OUT.write_text(json.dumps(record, indent=2), encoding="utf-8")
            continue

        run_dirs = sorted(p for p in runs_dir.glob("*") if p.is_dir())
        if not run_dirs:
            entry["completed"] = False
            entry["reason"] = "no run directory"
            record["tasks"][task_name] = entry
            OUT.write_text(json.dumps(record, indent=2), encoding="utf-8")
            continue
        run_dir = run_dirs[-1]
        entry["run_directory"] = str(run_dir)

        code, seconds = run(
            [sys.executable, "-u", "main.py", "--config", config_path,
             "--final-evaluate-run", run_dir], f"{task_name}-test")
        entry["test_exit_code"] = code
        entry["test_seconds"] = round(seconds, 1)

        entry.update(collect(run_dir))
        entry["completed"] = bool("test" in entry and entry["test"].get("accuracy"))
        record["tasks"][task_name] = entry
        OUT.write_text(json.dumps(record, indent=2), encoding="utf-8")

    print(f"\n{'=' * 70}\nFROZEN RESULTS\n{'=' * 70}")
    print(f"  code sha256 {code_hash}")
    for task_name, entry in record["tasks"].items():
        print(f"\n{task_name}:")
        for experiment in entry.get("experiments", []):
            hp = experiment.get("hyperparameters") or {}
            print(f"  {experiment['experiment']:<8} "
                  f"val {experiment.get('validation_accuracy')}  "
                  f"{experiment.get('adapter')}  "
                  f"form={hp.get('pair_form', 'full')} "
                  f"enc={str(hp.get('embedding_model', '-')).split('/')[-1]} "
                  f"features={experiment.get('feature_count')}")
        lock = entry.get("lock") or {}
        test = entry.get("test") or {}
        if test.get("accuracy") is not None:
            ci = test.get("ci") or {}
            print(f"  -> selected {lock.get('selected_experiment')} "
                  f"val {lock.get('validation_accuracy')}")
            print(f"  -> TEST {test['accuracy']:.6f} "
                  f"CI [{ci.get('ci_low', 0):.4f}, {ci.get('ci_high', 0):.4f}] "
                  f"on {test.get('samples')} rows  "
                  f"pr_ap {test.get('pr_ap')}")
        else:
            print(f"  -> NOT COMPLETED")

    OUT.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
