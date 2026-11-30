"""Freeze the agent across all ten tasks with the LLM planner, recording tokens.

Why this differs from `freeze_official_cluster.py`
-------------------------------------------------
That script answers "what does the fixed baseline list achieve?" and uses the
deterministic planner, so it spends no tokens and no money. The assignment also
asks what the LLM planner actually does -- and what it costs -- which requires
running the real planner.

The two questions are kept in separate records rather than merged: a
deterministic number and an LLM number are not comparable, and averaging or
interleaving them would hide that.

Two things make this affordable and bounded
-------------------------------------------
* **Per-task budget.** `configs/model_pricing.json` sets `task_budget_rmb=20`
  and `exploration_limit_rmb=18.50`. A fresh ledger is created per task, so a
  runaway task cannot spend another task's money. Measured cost for one 8-
  experiment task was 0.116 RMB, so 20 RMB is far above what is needed; the
  limit is a guard, not a target.
* **Per-task isolation.** Each task gets its own workspace and run directory,
  so one failure cannot corrupt the others and any single task can be re-run.

What is recorded per task
-------------------------
    test accuracy with a Wilson interval
    which experiment was selected and why
    input tokens, output tokens, cost, and call count   <- the new requirement
    wall-clock seconds and the stop reason (including "budget exhausted")

Token totals are summed from `budget_ledger.jsonl`, which the budget manager
writes on every call. It is the same file the agent uses to enforce the limit,
so the reported numbers cannot drift from the enforced ones.

Run on the cluster, one task per invocation (the driver parallelises):
    python -m analysis.freeze_all_tasks --task task1
    python -m analysis.freeze_all_tasks --list
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

HPC = Path("/hpc2hdd/home/dsaa2012_065")
# Two roots: the released tasks and the development benchmarks were staged
# separately, and they are not interchangeable.
TASK_ROOT = Path(os.environ.get(
    "FINAL_AGENT_TASK_ROOT", str(HPC / "unc_full" / "try_1")))
BENCH_ROOT = Path(os.environ.get(
    "FINAL_AGENT_BENCH_ROOT", str(HPC / "unc_full" / "try_4" / "benchmarks")))

WORKSPACE = PROJECT / "runs_llm_freeze"
OUT = PROJECT / "analysis" / "freeze_record_llm.json"

HASHED_PATHS = ["main.py", "superagent", "adapters", "configs"]

# 7200s covers bge-large encoding of 9,241 rows (~2080s) plus the fitted
# classifier. A shorter limit is how the earlier run lost its encoder
# experiment and misread the failure as "this direction is not viable".
EXPERIMENT_TIMEOUT_SECONDS = 7200

# Wall clock and experiment caps for the CSV benchmark tasks.
#
# Both were raised after measuring what the old caps actually bought. At
# max_runtime_minutes=40 the three largest text tasks stopped at
# `maximum_runtime_reached` having finished only 3 (ag_news, yelp_full) or
# 7 (qqp) experiments -- the run ended mid-search, so its score described an
# unfinished trajectory rather than what the agent can do. Raising the cap is
# what makes those scores comparable with tasks that reached the experiment
# limit.
#
# The limit that binds is training time, not money: the whole ten-task sweep
# cost 0.73 RMB against a 200 RMB budget, so a longer run is essentially free
# in LLM terms and only costs cluster hours.
LARGE_TEXT_WALL_MINUTES = 150
LARGE_TEXT_EXPERIMENTS = 12

# How many of the fixed baseline list run before the planner is asked anything.
#
# Two is enough to establish a reference for most modalities. Two-text tasks are
# the exception: their baseline list holds six entries and the last two are a
# controlled pair -- same encoder, C and lexical block, differing only in
# pair_form. Running only two entries means the two pair forms are never
# compared under equal conditions, which is exactly the comparison that turned
# out to matter most (+12pp and +25pp of macro-F1 on the pairs measured so far).
PAIR_BASELINES = 6
DEFAULT_BASELINES = 2

# The eight development benchmarks, with their metric and data shape.
#
# The shape is not cosmetic. These splits were prepared from different source
# datasets, so they do not share a schema: MRPC and QQP are sentence PAIRS with
# column names that differ from each other, while the rest are single-text.
# Treating every CSV as single-text is what made mrpc and qqp fail at inspection
# with "Declared CSV columns do not exist: ['text']".
#
# Pair columns are listed explicitly per task rather than pattern-matched,
# because guessing would silently apply the wrong representation if a dataset
# ever gained a column called `text`.
BENCH_TASKS = {
    "sms_spam":       ("macro_f1", "text", ["text"]),
    "ag_news":        ("macro_f1", "text", ["text"]),
    "yelp_full":      ("macro_f1", "text", ["text"]),
    "20news_4class":  ("macro_f1", "text", ["text"]),
    "mrpc":           ("macro_f1", "text_pair", ["sentence1", "sentence2"]),
    "qqp":            ("macro_f1", "text_pair", ["question1", "question2"]),
    "credit_card":    ("macro_f1", "tabular_csv", None),
    "cifar10":        ("accuracy", "image_directory", None),
}

RELEASED_TASKS = ["task1", "task2"]


def all_task_names():
    return RELEASED_TASKS + sorted(BENCH_TASKS)


def code_fingerprint():
    digest = hashlib.sha256()
    per_file = {}
    for relative in HASHED_PATHS:
        target = PROJECT / relative
        files = ([target] if target.is_file()
                 else sorted(p for p in target.rglob("*.py")))
        for path in files:
            if "__pycache__" in path.parts:
                continue
            name = str(path.relative_to(PROJECT)).replace("\\", "/")
            per_file[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for name in sorted(per_file):
        digest.update(name.encode("utf-8"))
        digest.update(per_file[name].encode("ascii"))
    return digest.hexdigest(), per_file


def environment_record():
    record = {"python": platform.python_version(),
              "platform": platform.platform(),
              "cpu_count": os.cpu_count(),
              "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}
    for module, key in (("numpy", "numpy"), ("sklearn", "sklearn"),
                        ("scipy", "scipy"), ("torch", "torch"),
                        ("sentence_transformers", "sentence_transformers")):
        try:
            record[key] = __import__(module).__version__
        except ImportError:
            pass
    return record


def released_spec(task_name):
    if task_name == "task1":
        data = TASK_ROOT / ("Released_Task1-In_Vehicle_Coupon_Recommendation"
                            "/in_vehicle_coupon_recommendation")
        return {"format": "npy", "data": data, "metric": "accuracy"}
    data = TASK_ROOT / ("Released_Task2-Headlines_CTR"
                        "/Released_Task2-Headlines_CTR")
    return {"format": "text_pair", "data": data, "metric": "accuracy"}


def build_config(task_name, work_root):
    """A config whose data paths point at this host, not at the dev machine.

    The shipped benchmark configs hard-code `D:\\nya\\...` paths, so they cannot
    be used on the cluster as-is. Rebuilding them from the task name keeps one
    source of truth (this function) and makes the path problem impossible to
    reintroduce by copying a stale file.
    """
    if task_name in RELEASED_TASKS:
        spec = released_spec(task_name)
        if spec["format"] == "npy":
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
        metric = spec["metric"]
        max_minutes = 300
        # Two more than the baseline list, so the planner still gets to explore
        # after both pair forms have been measured.
        max_experiments = 10
        # task2 is a text pair, so both pair forms must be measured.
        initial_baselines = (PAIR_BASELINES if spec["format"] == "text_pair"
                             else DEFAULT_BASELINES)
    else:
        metric, shape, pair_columns = BENCH_TASKS[task_name]
        base = BENCH_ROOT / task_name / "data"
        if shape == "image_directory":
            data = {
                "format": "image_directory_split",
                "train_directory": str(base / "train"),
                "validation_directory": str(base / "validation"),
                "test_directory": str(base / "test"),
            }
            max_minutes = 90
            max_experiments = 8
            initial_baselines = DEFAULT_BASELINES
        else:
            data = {
                "format": "csv_split",
                "train": str(base / "train.csv"),
                "validation": str(base / "val.csv"),
                "test": str(base / "test.csv"),
                "target_column": "label",
            }
            max_minutes = LARGE_TEXT_WALL_MINUTES
            max_experiments = LARGE_TEXT_EXPERIMENTS
            # Pair benchmarks need both pair forms measured; single-text ones do
            # not have a pair form to compare. The test is the COLUMN COUNT, not
            # whether columns are declared: a single-text task declares one
            # column, and treating any declaration as a pair asked for six
            # baselines from a registry that offers two, which the controller
            # rejects outright.
            initial_baselines = (PAIR_BASELINES if len(pair_columns or []) == 2
                                 else DEFAULT_BASELINES)
            # Pair tasks declare both columns and go through the subtractive
            # pair representation; single-text tasks declare one. The tabular
            # benchmark (29 numeric columns) declares none, so the inspector
            # routes on the data itself -- which is also how an unfamiliar task
            # will arrive.
            if pair_columns:
                data["columns"] = {"text": pair_columns}

    config = {
        "run_type": "development_run",
        "task": {"name": f"llm_{task_name}", "metric": metric},
        "data": data,
        "execution": {
            "random_seed": 42,
            # Evaluation on test happens only in the explicit final step, so a
            # development run never sees test labels.
            "evaluate_test": False,
            "planner_mode": "llm",
            # Enough deterministic baselines to include BOTH pair forms. With 2
            # only the two lexical baselines run, so the [A, A-B] versus [A-B]
            # comparison never happens unless the planner happens to propose it
            # -- and across every recorded run it never did. On the two text
            # pairs measured so far, that comparison is worth +12pp and +25pp of
            # macro-F1, so leaving it to chance was costly.
            "initial_deterministic_experiments": initial_baselines,
            "max_experiments": max_experiments,
            "max_runtime_minutes": max_minutes,
            "no_improvement_patience": 3,
            "minimum_improvement": 0.001,
            "maximum_planner_errors": 2,
            "maximum_same_experiment_errors": 2,
            "experiment_timeout_seconds": EXPERIMENT_TIMEOUT_SECONDS,
            "maximum_memory_mb": 16384,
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


def token_totals(run_dir):
    """Sum tokens and cost from the ledger the agent itself enforces against.

    Reading the enforcing ledger rather than a parallel counter means the
    reported cost is the cost that was actually charged against the 20 RMB
    limit. Two independent counters would eventually disagree.
    """
    ledger = run_dir / "budget_ledger.jsonl"
    totals = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0,
              "cost_rmb": 0.0}
    if not ledger.is_file():
        return totals
    for line in ledger.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        totals["llm_calls"] += 1
        totals["input_tokens"] += int(entry.get("input_tokens") or 0)
        totals["output_tokens"] += int(entry.get("output_tokens") or 0)
        totals["cost_rmb"] += float(entry.get("total_cost_rmb") or 0)
    totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
    totals["cost_rmb"] = round(totals["cost_rmb"], 6)
    return totals


def collect(run_dir):
    """Everything a reader needs, without re-deriving it from logs later."""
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
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                entry["validation_accuracy"] = metrics.get(
                    "validation_accuracy")
                entry["validation_macro_f1"] = metrics.get("f1_macro")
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
        }

    stop_path = run_dir / "stop_reason.json"
    if stop_path.is_file():
        stop = json.loads(stop_path.read_text(encoding="utf-8"))
        record["stop"] = {
            "reason": stop.get("reason"),
            "completed_experiments": stop.get("completed_experiments"),
            "elapsed_seconds": stop.get("elapsed_seconds"),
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


def merge_into_record(task_name, entry):
    """Write one task's result without clobbering other tasks.

    Ten tasks run as separate jobs, so this file is written concurrently. Read,
    update, write, and retry once: a lost update here would silently drop a
    reported result, which is worse than an occasional retry.
    """
    for attempt in range(5):
        record = {}
        if OUT.is_file():
            try:
                record = json.loads(OUT.read_text(encoding="utf-8"))
            except ValueError:
                record = {}
        record.setdefault("tasks", {})[task_name] = entry
        record["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        temp = OUT.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(record, indent=2), encoding="utf-8")
        try:
            os.replace(temp, OUT)
            return
        except OSError:
            time.sleep(0.5 + attempt)
    raise RuntimeError(f"could not merge result for {task_name}")


def run_task(task_name):
    code_hash, per_file = code_fingerprint()
    work_root = WORKSPACE / task_name
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True)

    print(f"\n{'#' * 66}\n# {task_name}\n{'#' * 66}", flush=True)
    config_path, config = build_config(task_name, work_root)
    runs_dir = work_root / "runs"

    entry = {
        "task": task_name,
        "config": config,
        "code_sha256": code_hash,
        "planner_mode": "llm",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }

    code, seconds = run(
        [sys.executable, "-u", "main.py", "--config", config_path,
         "--runs-dir", runs_dir], f"{task_name}-agent")
    entry["agent_exit_code"] = code
    entry["agent_seconds"] = round(seconds, 1)

    run_dirs = sorted(p for p in runs_dir.glob("*") if p.is_dir())
    if code != 0 or not run_dirs:
        entry["completed"] = False
        entry["reason"] = ("agent failed" if code != 0 else "no run directory")
        merge_into_record(task_name, entry)
        return entry

    run_dir = run_dirs[-1]
    entry["run_directory"] = str(run_dir)
    entry["tokens"] = token_totals(run_dir)

    # Export is separate by design: the development run never evaluates test,
    # so the one explicit step does. Without it there is no test number.
    code, seconds = run(
        [sys.executable, "-u", "main.py", "--config", config_path,
         "--final-evaluate-run", run_dir], f"{task_name}-test")
    entry["test_exit_code"] = code
    entry["test_seconds"] = round(seconds, 1)

    entry.update(collect(run_dir))
    # Re-read the ledger: the export step can make its own calls.
    entry["tokens"] = token_totals(run_dir)
    entry["completed"] = bool(
        "test" in entry and entry["test"].get("accuracy") is not None)
    entry["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    merge_into_record(task_name, entry)

    tokens = entry["tokens"]
    print(f"\n  RESULT {task_name}: "
          f"test {entry.get('test', {}).get('accuracy')}  "
          f"tokens {tokens.get('total_tokens')} "
          f"(in {tokens.get('input_tokens')} / out {tokens.get('output_tokens')})"
          f"  cost {tokens.get('cost_rmb')} RMB", flush=True)
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", help="which task to run")
    parser.add_argument("--list", action="store_true",
                        help="print the task names and exit")
    arguments = parser.parse_args()

    if arguments.list:
        for name in all_task_names():
            print(name)
        return 0
    if not arguments.task:
        parser.error("give --task NAME or --list")
    if arguments.task not in all_task_names():
        parser.error(f"unknown task {arguments.task!r}; "
                     f"choose from {all_task_names()}")

    WORKSPACE.mkdir(parents=True, exist_ok=True)
    if not OUT.is_file():
        code_hash, per_file = code_fingerprint()
        OUT.write_text(json.dumps({
            "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "host": platform.node(),
            "code_sha256": code_hash,
            "file_count": len(per_file),
            "per_file_sha256": per_file,
            "environment": environment_record(),
            "planner_mode": "llm",
            "models": ["DeepSeek-V4.1-Flash"],
            "budget_per_task_rmb": 20.0,
            "note": ("LLM planner, so token counts are real. These numbers are "
                     "NOT comparable with freeze_record_cluster.json, which "
                     "used the deterministic planner and spent no tokens."),
            "tasks": {},
        }, indent=2), encoding="utf-8")

    entry = run_task(arguments.task)
    return 0 if entry.get("completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
