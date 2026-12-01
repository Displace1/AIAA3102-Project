"""Can this project actually deliver a submission for an unseen task?

The scenario this rehearses
---------------------------
The assignment releases one unreleased task at the end of the course and gives
24 hours to run the frozen agent and submit predictions and logs. Three things
have to work in sequence, with no human editing code in between:

    1. run the agent on a task whose TEST set has NO LABELS
    2. lock a model and export it
    3. produce a predictions file for that unlabeled input

Steps 1 and 3 are the fragile ones, and they fail in different ways:

    * the agent might refuse to start because a config requires test labels
    * the lock might exist but the exported artifact might not be loadable
    * `--predict-run` might work for tabular input and break for text, because
      the text path has to rebuild the encoder and the char-TF-IDF block

A rehearsal that only checks "does the command exist" would miss all three. So
this builds a genuine unlabeled task from an existing dataset: it copies train
and validation untouched, then strips the label column from the test split, and
runs the whole chain against that.

What it does NOT prove
----------------------
* It cannot prove the agent will find a good model on unfamiliar data; that is
  what the Unseen Task itself measures.
* The planner is deterministic here, to keep the rehearsal cheap and repeatable.
  The real run uses the LLM. This script is about PLUMBING, not about scores.

It is safe to run repeatedly: everything happens in a temporary directory that
sits beside the project (so relative config paths still resolve), and nothing in
`runs/` or the released datasets is touched.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

FINAL_PROJECT = PROJECT.parents[1]

# The rehearsal only needs two real datasets to strip labels from, and it must
# run wherever the agent is deployed -- the cluster keeps the data somewhere
# else entirely. Override with FINAL_AGENT_TASK_ROOT (the directory that holds
# the released task folders) so the same script rehearses on both machines.
TASK_ROOT = Path(os.environ.get("FINAL_AGENT_TASK_ROOT", str(FINAL_PROJECT)))
TASK2 = TASK_ROOT / "Released_Task2-Headlines_CTR" / "Released_Task2-Headlines_CTR"
TASK1 = (TASK_ROOT / "Released_Task1-In_Vehicle_Coupon_Recommendation"
         / "in_vehicle_coupon_recommendation")


def strip_labels(source_csv, destination_csv, label_column):
    """Copy a CSV without its label column, preserving row order and quoting."""
    with source_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = [name for name in reader.fieldnames if name != label_column]
        rows = list(reader)
    with destination_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames,
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return fieldnames, len(rows)


def build_text_pair_task(work_root):
    """Text-pair task whose test split is unlabeled: the likely Unseen shape."""
    data_dir = work_root / "data"
    data_dir.mkdir(parents=True)
    shutil.copy(TASK2 / "train.csv", data_dir / "train.csv")
    shutil.copy(TASK2 / "val.csv", data_dir / "val.csv")
    fieldnames, rows = strip_labels(
        TASK2 / "test.csv", data_dir / "test.csv", "label_pairwise")
    unlabeled_rows = 0
    with (data_dir / "test.csv").open("r", encoding="utf-8-sig",
                                      newline="") as handle:
        unlabeled_rows = sum(1 for _ in csv.DictReader(handle))

    config = {
        "run_type": "development_run",
        "task": {"name": "rehearsal_text_pair_unlabeled_test",
                 "metric": "accuracy"},
        "data": {
            "format": "csv_split",
            "train": str(data_dir / "train.csv"),
            "validation": str(data_dir / "val.csv"),
            "test": str(data_dir / "test.csv"),
            "target_column": "label_pairwise",
            "columns": {"text": ["headline_A", "headline_B"]},
        },
        "execution": {
            "random_seed": 42,
            # The point of the rehearsal: the agent must never need test labels.
            "evaluate_test": False,
            "planner_mode": "deterministic",
            "initial_deterministic_experiments": 2,
            "max_experiments": 2,
            "max_runtime_minutes": 30,
            "experiment_timeout_seconds": 1200,
            "maximum_memory_mb": 4096,
            "maximum_cpu_threads": 2,
        },
    }
    config_path = work_root / "task_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config_path, {"test_rows": unlabeled_rows,
                         "test_columns": fieldnames}


def build_tabular_task(work_root):
    """Tabular task whose test split is unlabeled: the other possible shape."""
    data_dir = work_root / "data"
    data_dir.mkdir(parents=True)
    import numpy as np

    shutil.copy(TASK1 / "C_train.npy", data_dir / "C_train.npy")
    shutil.copy(TASK1 / "y_train.npy", data_dir / "y_train.npy")
    shutil.copy(TASK1 / "C_val.npy", data_dir / "C_val.npy")
    shutil.copy(TASK1 / "y_val.npy", data_dir / "y_val.npy")
    shutil.copy(TASK1 / "C_test.npy", data_dir / "C_test.npy")
    # Deliberately NO y_test.npy: an unseen task will not hand one over.

    config = {
        "run_type": "development_run",
        "task": {"name": "rehearsal_tabular_unlabeled_test",
                 "metric": "accuracy"},
        "data": {
            "format": "npy_split",
            "train_features": str(data_dir / "C_train.npy"),
            "train_labels": str(data_dir / "y_train.npy"),
            "validation_features": str(data_dir / "C_val.npy"),
            "validation_labels": str(data_dir / "y_val.npy"),
            "test_features": str(data_dir / "C_test.npy"),
            # Intentionally absent. A config that requires test labels could
            # not describe the Unseen Task at all.
        },
        "execution": {
            "random_seed": 42,
            "evaluate_test": False,
            "planner_mode": "deterministic",
            "initial_deterministic_experiments": 2,
            "max_experiments": 2,
            "max_runtime_minutes": 30,
            "experiment_timeout_seconds": 1200,
            "maximum_memory_mb": 4096,
            "maximum_cpu_threads": 2,
        },
    }
    config_path = work_root / "task_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    features = np.load(TASK1 / "C_test.npy", allow_pickle=True)
    return config_path, {"test_rows": int(len(features)),
                         "test_columns": "npy features"}


def run(command, label):
    print(f"\n$ {' '.join(str(part) for part in command)}", flush=True)
    finished = subprocess.run(
        [str(part) for part in command], cwd=str(PROJECT), text=True,
        capture_output=True, env={**os.environ})
    print(f"[{label}] exit {finished.returncode}", flush=True)
    if finished.returncode != 0:
        print(finished.stdout[-2000:], flush=True)
        print("STDERR:\n" + finished.stderr[-2500:], flush=True)
    return finished.returncode


def rehearse(name, builder, work_root):
    print(f"\n{'=' * 66}\nrehearsal: {name}\n{'=' * 66}", flush=True)
    try:
        config_path, details = builder(work_root)
    except (OSError, KeyError) as error:
        return {"name": name, "ok": False, "stage": "build",
                "error": f"{type(error).__name__}: {error}"}
    print(f"  unlabeled test: {details}", flush=True)

    runs_dir = work_root / "runs"
    code = run([sys.executable, "-u", "main.py", "--config", config_path,
                "--runs-dir", runs_dir], f"{name}-agent")
    if code != 0:
        return {"name": name, "ok": False, "stage": "agent", "exit": code}

    run_dirs = sorted(p for p in runs_dir.glob("*") if p.is_dir())
    if not run_dirs:
        return {"name": name, "ok": False, "stage": "agent",
                "error": "no run directory produced"}
    run_dir = run_dirs[-1]

    lock_path = run_dir / "solution_lock.json"
    if not lock_path.is_file():
        return {"name": name, "ok": False, "stage": "lock",
                "error": "no solution_lock.json", "run_dir": str(run_dir)}
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    print(f"  locked {lock.get('selected_experiment')} "
          f"({lock.get('selected_model')}) "
          f"val {lock.get('validation_accuracy')}", flush=True)

    # Exporting is a separate step by design: the agent never evaluates test
    # during development, so a second command does the one-time evaluation (or,
    # with no labels, the export). Running it here is what makes this a
    # rehearsal of the real submission procedure rather than of half of it.
    code = run([sys.executable, "-u", "main.py", "--config", config_path,
                "--final-evaluate-run", run_dir], f"{name}-export")
    if code != 0:
        return {"name": name, "ok": False, "stage": "export", "exit": code,
                "run_dir": str(run_dir)}

    final_dir = run_dir / "final"
    for required in ("final_solution.json", "artifact_hashes.json"):
        if not (final_dir / required).is_file():
            return {"name": name, "ok": False, "stage": "export",
                    "error": f"missing {required}", "run_dir": str(run_dir)}

    prediction_dir = work_root / "predictions"
    code = run([sys.executable, "-u", "main.py", "--predict-run", run_dir,
                "--input-data", config_path.parent / "data" / (
                    "test.csv" if name.startswith("text") else "C_test.npy"),
                "--prediction-output-dir", prediction_dir],
               f"{name}-predict")
    if code != 0:
        return {"name": name, "ok": False, "stage": "predict", "exit": code,
                "run_dir": str(run_dir)}

    produced = sorted(prediction_dir.glob("*.csv")) if prediction_dir.is_dir() else []
    if not produced:
        return {"name": name, "ok": False, "stage": "predict",
                "error": "no predictions csv written",
                "run_dir": str(run_dir)}
    with produced[0].open("r", encoding="utf-8-sig", newline="") as handle:
        prediction_rows = sum(1 for _ in csv.DictReader(handle))

    expected = details["test_rows"]
    row_match = prediction_rows == expected
    print(f"  predictions: {prediction_rows} rows "
          f"(expected {expected}) -> {'match' if row_match else 'MISMATCH'}",
          flush=True)
    return {
        "name": name,
        "ok": bool(row_match),
        "stage": "complete" if row_match else "row_count",
        "run_dir": str(run_dir),
        "locked_experiment": lock.get("selected_experiment"),
        "locked_model": lock.get("selected_model"),
        "validation_accuracy": lock.get("validation_accuracy"),
        "prediction_rows": prediction_rows,
        "expected_rows": expected,
        "predictions_file": str(produced[0]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true",
                        help="leave the temporary workspace in place")
    arguments = parser.parse_args()

    # The configs written below use absolute paths, so the workspace can live in
    # the system temp directory. It is created beside the project only when that
    # is writable, since on the cluster the checkout may be read-only.
    for candidate in (FINAL_PROJECT, None):
        try:
            root = Path(tempfile.mkdtemp(prefix="unseen_rehearsal_",
                                         dir=str(candidate) if candidate else None))
            break
        except OSError:
            continue
    print(f"workspace: {root}", flush=True)
    results = []
    try:
        results.append(rehearse(
            "text_pair_unlabeled_test", build_text_pair_task, root / "text"))
        results.append(rehearse(
            "tabular_unlabeled_test", build_tabular_task, root / "tabular"))
    finally:
        if not arguments.keep:
            shutil.rmtree(root, ignore_errors=True)
        else:
            print(f"kept workspace: {root}", flush=True)

    print(f"\n{'=' * 66}\nREHEARSAL RESULT\n{'=' * 66}")
    all_ok = True
    for record in results:
        status = "PASS" if record["ok"] else "FAIL"
        all_ok = all_ok and record["ok"]
        print(f"  {record['name']:<28} {status}  "
              f"stage={record.get('stage')}")
        if not record["ok"]:
            print(f"      {record.get('error') or record.get('exit')}")
    print(f"\n{'all shapes deliverable' if all_ok else 'AT LEAST ONE SHAPE FAILS'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
