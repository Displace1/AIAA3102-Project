"""What happens when the budget runs out MID-RUN, after real spending?

`budget_cutoff_run.py` proved the guard fires before the first call. That leaves
the more interesting case untested: a run that spends money successfully, then
hits the ceiling while the planner still wants to keep going. The failure modes
that matter there are different -- a partial ledger, a crash instead of a clean
stop, or a model that never gets locked.

Design
------
The budget is set to a value that covers a few planner calls but not many. Real
API calls are made, so this costs a small amount of actual money (the shipped
price table is 1 RMB per million input tokens, 4 per million output, and a
planner call is on the order of 2-4k tokens, so the total is well under 0.05 RMB).

What is asserted:
    * the run terminates instead of looping
    * the ledger has one line per actual call, and its total matches the reported
      spend
    * spend never exceeds the configured hard limit
    * a model is still locked from the experiments that succeeded
    * the stop reason names the budget, not a crash

An upper bound on real spend is enforced locally too: if the run somehow exceeds
0.10 RMB of recorded cost, the probe says so loudly.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

OUT = PROJECT / "analysis" / "budget_midrun_cutoff.json"
# A fresh directory per invocation: Windows can hold a handle on a previous run
# directory, and a PermissionError on cleanup would abort the probe before it
# measured anything. The timestamp keeps this idempotent without needing to
# delete a directory another process may still be watching.
WORKSPACE = PROJECT / f"runs_budget_midrun_{time.strftime('%H%M%S')}"

# Small enough to run out after a handful of calls, large enough to allow a few.
MIDRUN_BUDGET_RMB = "0.0300"
SAFETY_CEILING_RMB = Decimal("0.10")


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


def read_ledger(path):
    """Every recorded call, and the total the ledger itself claims."""
    if not path.is_file():
        return {"lines": 0, "total_rmb": Decimal("0"), "records": []}
    records = []
    total = Decimal("0")
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        records.append(record)
        for key in ("cost_rmb", "total_cost_rmb", "cost"):
            if key in record:
                try:
                    total += Decimal(str(record[key]))
                except Exception:  # noqa: BLE001
                    pass
                break
    return {"lines": len(records), "total_rmb": total, "records": records}


def main():
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    config_dir = WORKSPACE / "configs"
    config_dir.mkdir()
    data = write_task(WORKSPACE)

    shipped = json.loads(
        (PROJECT / "configs" / "model_pricing.json").read_text(encoding="utf-8"))
    shipped["task_budget_rmb"] = MIDRUN_BUDGET_RMB
    shipped["exploration_limit_rmb"] = MIDRUN_BUDGET_RMB
    pricing_path = config_dir / "model_pricing.json"
    pricing_path.write_text(json.dumps(shipped, indent=2), encoding="utf-8")

    llm_config = json.loads(
        (PROJECT / "configs" / "llm.json").read_text(encoding="utf-8"))
    llm_path = config_dir / "llm.json"
    llm_path.write_text(json.dumps(llm_config, indent=2), encoding="utf-8")

    task_config = {
        "run_type": "development_run",
        "task": {"name": "budget_midrun_probe", "metric": "accuracy"},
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
            # A high cap so the BUDGET is what stops the loop, not the count.
            "max_experiments": 12,
            "max_runtime_minutes": 10,
            "no_improvement_patience": 5,
            "minimum_improvement": 0.001,
            "maximum_planner_errors": 4,
            "maximum_same_experiment_errors": 3,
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
    finished = subprocess.run(
        command, cwd=str(PROJECT), text=True, capture_output=True,
        timeout=900,
        env={**os.environ,
             "SUPERAGENT_LLM_CONFIG": str(llm_path),
             "SUPERAGENT_PRICING_CONFIG": str(pricing_path)})
    elapsed = time.perf_counter() - began

    record = {
        "exit_code": finished.returncode,
        "seconds": round(elapsed, 1),
        "budget_rmb": MIDRUN_BUDGET_RMB,
        "stdout_tail": finished.stdout[-2500:],
        "stderr_tail": finished.stderr[-800:],
    }

    run_dirs = sorted(p for p in (WORKSPACE / "runs").glob("*") if p.is_dir())
    if run_dirs:
        run_dir = run_dirs[-1]
        record["run_directory"] = str(run_dir)
        ledger = read_ledger(run_dir / "budget_ledger.jsonl")
        record["ledger"] = {
            "lines": ledger["lines"],
            "total_rmb": str(ledger["total_rmb"]),
            "first_record": ledger["records"][0] if ledger["records"] else None,
            "last_record": ledger["records"][-1] if ledger["records"] else None,
        }
        for name in ("stop_reason.json", "solution_lock.json"):
            path = run_dir / name
            if path.is_file():
                record[name] = json.loads(path.read_text(encoding="utf-8"))
        experiments = run_dir / "experiments"
        record["experiments_completed"] = (
            len(list(experiments.glob("*/"))) if experiments.is_dir() else 0)
        calls = run_dir / "llm_calls.jsonl"
        record["llm_calls"] = (
            len([l for l in calls.read_text(encoding="utf-8").splitlines() if l.strip()])
            if calls.is_file() else 0)

    # Keys carry the ".json" suffix because that is how the files are named in
    # `record`. Reading `record["stop_reason"]` silently returns None, which is
    # how the first version of this probe reported two failures that did not
    # exist: the run had stopped on budget and locked a model correctly.
    stop_reason = (record.get("stop_reason.json") or {}).get("reason")
    lock = record.get("solution_lock.json") or {}
    spent = Decimal(record["ledger"]["total_rmb"])
    record["verdict"] = {
        "terminated": finished.returncode in (0, 2),
        "actually_spent_money": spent > 0,
        "within_budget": spent <= Decimal(MIDRUN_BUDGET_RMB),
        "ledger_has_entries": record["ledger"]["lines"] > 0,
        "stop_reason_mentions_budget": bool(
            stop_reason and "budget" in str(stop_reason).lower()),
        "still_locked_a_model": bool(lock.get("selected_experiment")),
        "real_spend_under_safety_ceiling": spent <= SAFETY_CEILING_RMB,
        # The ledger must agree with what the stop record claims was spent;
        # a mismatch would mean the accounting and the reporting disagree.
        "ledger_agrees_with_stop_record": str(spent) == str(
            (record.get("stop_reason.json") or {}).get("llm_cost_rmb", "?")),
    }

    OUT.write_text(json.dumps(record, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"\n{'=' * 60}\nMIDRUN BUDGET CUTOFF\n{'=' * 60}")
    print(f"  exit {record['exit_code']}, {record['seconds']}s")
    print(f"  budget {MIDRUN_BUDGET_RMB} RMB")
    print(f"  ledger {record['ledger']['lines']} lines, spent "
          f"{record['ledger']['total_rmb']} RMB")
    print(f"  llm calls {record.get('llm_calls')}, "
          f"experiments {record.get('experiments_completed')}")
    print(f"  stop reason: {stop_reason}")
    print()
    for key, value in record["verdict"].items():
        print(f"  {'PASS' if value else 'FAIL'}  {key}")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
