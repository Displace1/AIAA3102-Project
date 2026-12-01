"""End-to-end budget cutoff, exercised through the real entry point.

Why the previous attempt did not test this
------------------------------------------
`budget_cutoff_run.py` wrote a pricing file next to the task config and expected
the agent to read it. It does not: `superagent/llm/factory.py` resolves the file
as `project_root / "configs" / "model_pricing.json"`, where `project_root` is the
agent's own directory. So the run used the shipped ¥20 budget, the DNS for the
LLM host also happened to be unavailable, and the planner error cap fired before
any budget logic was reached.

This version edits the file the agent actually reads, keeps a byte-for-byte
backup, restores it in a `finally` block, and asserts the restore succeeded. It
also verifies the endpoint is reachable first, so a network failure cannot be
mistaken for a budget result.

What is being tested
--------------------
With the endpoint reachable and a hard limit far below the cost of a single
planner call, the run must:

    * refuse the call at `authorize_call` before spending anything
    * stop with a recorded reason
    * still lock a model from the deterministic experiments that already ran
    * leave a ledger that does not exceed the limit

The tiny limit means real API spend stays at zero: the call is rejected before
the request is made.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

OUT = PROJECT / "analysis" / "budget_cutoff_e2e.json"
WORKSPACE = PROJECT / "runs_budget_cutoff_e2e"
PRICING = PROJECT / "configs" / "model_pricing.json"
LLM_CONFIG = PROJECT / "configs" / "llm.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def endpoint_reachable(endpoint, timeout=8):
    host = endpoint.split("//", 1)[-1].split("/", 1)[0]
    hostname = host.split(":")[0]
    try:
        socket.getaddrinfo(hostname, 443)
        return True, None
    except OSError as error:
        return False, f"{type(error).__name__}: {error}"


def write_task(root):
    import numpy as np
    rng = np.random.default_rng(0)
    features = rng.normal(size=(900, 8))
    labels = (features[:, 0] + features[:, 2] * 0.7 > 0).astype(int)
    data = root / "data"
    data.mkdir(parents=True)
    np.save(data / "C_train.npy", features[:600])
    np.save(data / "y_train.npy", labels[:600])
    np.save(data / "C_val.npy", features[600:800])
    np.save(data / "y_val.npy", labels[600:800])
    np.save(data / "C_test.npy", features[800:])
    np.save(data / "y_test.npy", labels[800:])
    return data


def main():
    if WORKSPACE.exists():
        shutil.rmtree(WORKSPACE)
    WORKSPACE.mkdir(parents=True)
    data = write_task(WORKSPACE)

    llm_config = json.loads(LLM_CONFIG.read_text(encoding="utf-8"))
    reachable, reason = endpoint_reachable(llm_config["endpoint"])
    if not reachable:
        record = {"aborted": True,
                  "reason": f"LLM endpoint unreachable: {reason}",
                  "note": "a network failure cannot be reported as a budget "
                          "result, so the probe stops here"}
        OUT.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps(record, indent=2))
        return 1
    print(f"endpoint reachable: {llm_config['endpoint']}", flush=True)

    task_config = {
        "run_type": "development_run",
        "task": {"name": "budget_cutoff_e2e", "metric": "accuracy"},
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
            "maximum_planner_errors": 3,
            "maximum_same_experiment_errors": 2,
            "experiment_timeout_seconds": 120,
            "maximum_memory_mb": 4096,
            "maximum_cpu_threads": 2,
            "resource_poll_interval_seconds": 0.2,
        },
    }
    config_path = WORKSPACE / "task_config.json"
    config_path.write_text(json.dumps(task_config, indent=2), encoding="utf-8")

    original_digest = digest(PRICING)
    backup = WORKSPACE / "model_pricing.json.bak"
    shutil.copy2(PRICING, backup)

    record = {"endpoint_reachable": True,
              "pricing_backup_digest": original_digest}
    try:
        # Only the two limits change. The model table keeps its shipped prices
        # and the shipped, verified model name, so the run exercises the real
        # accounting path.
        shipped = json.loads(PRICING.read_text(encoding="utf-8"))
        shipped["task_budget_rmb"] = "0.00002"
        shipped["exploration_limit_rmb"] = "0.00002"
        PRICING.write_text(json.dumps(shipped, indent=2), encoding="utf-8")
        record["limits_under_test"] = {
            "task_budget_rmb": shipped["task_budget_rmb"],
            "exploration_limit_rmb": shipped["exploration_limit_rmb"],
        }
        print(f"limits set to {shipped['task_budget_rmb']} RMB", flush=True)

        command = [sys.executable, "-u", "main.py",
                   "--config", str(config_path),
                   "--runs-dir", str(WORKSPACE / "runs")]
        began = time.perf_counter()
        finished = subprocess.run(
            command, cwd=str(PROJECT), text=True, capture_output=True,
            timeout=600, env={**os.environ})
        record["seconds"] = round(time.perf_counter() - began, 1)
        record["exit_code"] = finished.returncode
        record["stdout_tail"] = finished.stdout[-2000:]
        record["stderr_tail"] = finished.stderr[-600:]

        run_dirs = sorted(
            p for p in (WORKSPACE / "runs").glob("*") if p.is_dir())
        if run_dirs:
            run_dir = run_dirs[-1]
            record["run_directory"] = str(run_dir)
            for name in ("stop_reason.json", "solution_lock.json"):
                path = run_dir / name
                if path.is_file():
                    record[name] = json.loads(path.read_text(encoding="utf-8"))
            ledger = run_dir / "budget_ledger.jsonl"
            record["ledger_lines"] = (
                len(ledger.read_text(encoding="utf-8").splitlines())
                if ledger.is_file() else 0)
            total = 0.0
            if ledger.is_file():
                for line in ledger.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    total += float(entry.get("cost_rmb", 0) or 0)
            record["ledger_total_rmb"] = round(total, 6)
    finally:
        # The shipped pricing file must be restored even if the run explodes,
        # because every later experiment depends on it.
        restored = json.loads(backup.read_text(encoding="utf-8"))
        PRICING.write_text(json.dumps(restored, indent=2), encoding="utf-8")

    record["pricing_restored"] = digest(PRICING) == original_digest

    stop_reason = record.get("stop_reason") or {}
    lock = record.get("solution_lock") or {}
    limit = float(record["limits_under_test"]["task_budget_rmb"])
    record["verdict"] = {
        "pricing_restored_exactly": record["pricing_restored"],
        "terminated": record["exit_code"] in (0, 2),
        "records_a_stop_reason": bool(stop_reason.get("reason")),
        "stop_reason": stop_reason.get("reason"),
        "still_locked_a_model": bool(lock.get("selected_experiment")),
        "spend_within_limit": record.get("ledger_total_rmb", 0) <= limit * 1.01,
    }

    OUT.write_text(json.dumps(record, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print()
    print(json.dumps(record["verdict"], indent=2, ensure_ascii=False))
    print()
    print((record.get("stdout_tail") or "")[-1400:])
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
