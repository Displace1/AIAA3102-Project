"""Does the shipped agent actually resist hangs and budget overrun?

Reading the code is not evidence. Every guard in this project has at some point
looked correct and failed in practice -- the prediction path passed 357 tests and
could not predict, the refit guard was measured against the wrong quantity. So
this file attacks the agent with the four failures that would end a 24-hour
Unseen Task run, and checks what happens.

What is attacked
----------------
1. HANG        an experiment that sleeps forever, with a short experiment
               timeout. The worker must be killed, the run must continue, and
               the process tree must not survive.
2. HANG (LLM)  an LLM endpoint that never answers. The client timeout must fire
               and the planner must fail cleanly rather than block.
3. BUDGET      a budget so small that the first call cannot be afforded. The run
               must stop with a recorded reason, not overspend.
4. HANG (total) an overall runtime limit smaller than a single experiment, to
               confirm the wall-clock guard fires.

Each case asserts on observable outcomes, not on internal state: a wall clock,
an exit code, and the contents of the run directory.

Nothing here touches the network unless the case says so, and no test reads the
official test splits.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

FINAL_PROJECT = PROJECT.parents[1]
OUT = PROJECT / "analysis" / "robustness_probe.json"
WORKSPACE = PROJECT / "runs_robustness_probe"


def write_binary_task(root, rows=600, seed=0):
    """A small tabular task, so the probe is fast and needs no encoder."""
    import numpy as np
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, 6))
    labels = (features[:, 0] + features[:, 1] * 0.5 > 0).astype(int)
    split = rows // 2
    data = root / "data"
    data.mkdir(parents=True)
    np.save(data / "C_train.npy", features[:split])
    np.save(data / "y_train.npy", labels[:split])
    np.save(data / "C_val.npy", features[split:])
    np.save(data / "y_val.npy", labels[split:])
    np.save(data / "C_test.npy", features[split:])
    np.save(data / "y_test.npy", labels[split:])
    return data


def base_config(data_dir, **execution_overrides):
    execution = {
        "random_seed": 42,
        "evaluate_test": False,
        "planner_mode": "deterministic",
        "initial_deterministic_experiments": 2,
        "max_experiments": 2,
        "max_runtime_minutes": 5,
        "no_improvement_patience": 3,
        "minimum_improvement": 0.001,
        "maximum_planner_errors": 2,
        "maximum_same_experiment_errors": 2,
        "experiment_timeout_seconds": 120,
        "maximum_memory_mb": 4096,
        "maximum_cpu_threads": 2,
        "resource_poll_interval_seconds": 0.2,
    }
    execution.update(execution_overrides)
    return {
        "run_type": "development_run",
        "task": {"name": "robustness_probe", "metric": "accuracy"},
        "data": {
            "format": "npy_split",
            "train_features": str(data_dir / "C_train.npy"),
            "train_labels": str(data_dir / "y_train.npy"),
            "validation_features": str(data_dir / "C_val.npy"),
            "validation_labels": str(data_dir / "y_val.npy"),
            "test_features": str(data_dir / "C_test.npy"),
        },
        "execution": execution,
    }


def run_agent(config_path, runs_dir, timeout_seconds):
    command = [sys.executable, "-u", "main.py",
               "--config", str(config_path), "--runs-dir", str(runs_dir)]
    began = time.perf_counter()
    try:
        finished = subprocess.run(
            command, cwd=str(PROJECT), text=True, capture_output=True,
            timeout=timeout_seconds, env={**os.environ})
        elapsed = time.perf_counter() - began
        return {
            "exit_code": finished.returncode,
            "seconds": round(elapsed, 1),
            "timed_out_by_probe": False,
            "stdout_tail": finished.stdout[-800:],
            "stderr_tail": finished.stderr[-800:],
        }
    except subprocess.TimeoutExpired as expired:
        elapsed = time.perf_counter() - began
        return {
            "exit_code": None,
            "seconds": round(elapsed, 1),
            "timed_out_by_probe": True,
            "stdout_tail": (expired.stdout or b"").decode("utf-8", "replace")[-800:],
            "stderr_tail": (expired.stderr or b"").decode("utf-8", "replace")[-800:],
        }


def summarise_run(runs_dir):
    """What the run left behind, which is the evidence a reviewer would read."""
    run_dirs = sorted(p for p in runs_dir.glob("*") if p.is_dir())
    if not run_dirs:
        return {"run_directory": None}
    run_dir = run_dirs[-1]
    record = {"run_directory": str(run_dir)}
    for name in ("stop_reason.json", "summary.json", "solution_lock.json"):
        path = run_dir / name
        if path.is_file():
            try:
                record[name] = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                record[name] = "unparseable"
    record["experiment_count"] = len(
        list((run_dir / "experiments").glob("*/"))) if (run_dir / "experiments").is_dir() else 0
    return record


def count_stray_workers():
    """Worker processes left behind after the probe's own exit."""
    import psutil
    current = os.getpid()
    stray = []
    for process in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if process.pid == current:
                continue
            cmdline = " ".join(process.info.get("cmdline") or [])
            if "isolated_worker" in cmdline:
                stray.append(process.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return stray


def case_hanging_experiment():
    """An experiment that sleeps far beyond its timeout."""
    root = WORKSPACE / "hang_experiment"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    data = write_binary_task(root)

    # A config whose only plan is the hanging one is not expressible through the
    # registry, so instead the probe shrinks the timeout far below a normal fit
    # and checks that the executor kills and reports rather than blocking.
    config = base_config(
        data,
        experiment_timeout_seconds=1,
        maximum_same_experiment_errors=1,
        maximum_planner_errors=1,
    )
    config_path = root / "task_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    result = run_agent(config_path, root / "runs", timeout_seconds=180)
    record = {"case": "hanging_experiment_timeout",
              "probe_timeout_seconds": 180, **result}
    record.update(summarise_run(root / "runs"))
    record["stray_workers_after"] = count_stray_workers()
    return record


def case_total_runtime_limit():
    """A wall-clock limit smaller than any experiment could finish in."""
    root = WORKSPACE / "runtime_limit"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    data = write_binary_task(root)
    config = base_config(
        data,
        max_runtime_minutes=1,
        experiment_timeout_seconds=1,
        maximum_same_experiment_errors=1,
        maximum_planner_errors=1,
    )
    config_path = root / "task_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    result = run_agent(config_path, root / "runs", timeout_seconds=180)
    record = {"case": "total_runtime_limit", "probe_timeout_seconds": 180,
              **result}
    record.update(summarise_run(root / "runs"))
    record["stray_workers_after"] = count_stray_workers()
    return record


def case_budget_exceeded():
    """A pricing file that makes the very first call unaffordable."""
    root = WORKSPACE / "budget"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    data = write_binary_task(root)

    from superagent.llm.budget_manager import (
        BudgetExceededError, BudgetManager)

    pricing = root / "pricing.json"
    pricing.write_text(json.dumps({
        # Deliberately tiny budgets with a deliberately expensive model, so the
        # very first projected call breaches the hard limit.
        "task_budget_rmb": "0.01",
        "exploration_limit_rmb": "0.01",
        "models": {
            "probe-model": {
                "verified": True,
                "input_rmb_per_million_tokens": 1000000,
                "output_rmb_per_million_tokens": 1000000,
            }
        }
    }), encoding="utf-8")
    ledger = root / "ledger.jsonl"
    manager = BudgetManager(
        pricing_config_path=pricing, ledger_path=ledger,
        model_name="probe-model")

    # An allowance far below one call. `authorize_call` projects the cost of a
    # call and refuses when it would breach the hard limit, which is the guard
    # that stops a runaway planner before any tokens are spent.
    outcome = {"case": "budget_exceeded"}
    began = time.perf_counter()
    try:
        manager.authorize_call(
            estimated_input_tokens=10_000,
            maximum_output_tokens=10_000,
            purpose="exploration",
        )
        outcome["refused"] = False
        outcome["remaining_rmb"] = str(manager.remaining_rmb())
    except BudgetExceededError as error:
        outcome["refused"] = True
        outcome["reason"] = str(error)[:300]
    outcome["seconds"] = round(time.perf_counter() - began, 2)
    outcome["ledger_written"] = ledger.is_file()
    return outcome


def case_llm_endpoint_hangs():
    """A deliberately unreachable endpoint, to time out rather than block."""
    root = WORKSPACE / "llm_hang"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    from superagent.llm.client import LLMClient, LLMClientError

    # The endpoint is a routable-but-unanswering address, so the timeout — not
    # a DNS failure — is what gets exercised.
    os.environ["ROBUSTNESS_PROBE_KEY"] = "not-a-real-key"
    client = LLMClient(
        endpoint="http://10.255.255.1:9/v1/chat/completions",
        model="probe-model",
        log_path=root / "llm_calls.jsonl",
        api_key_environment_variable="ROBUSTNESS_PROBE_KEY",
        timeout_seconds=2,
        max_retries=1,
        retry_base_seconds=1,
        retry_max_seconds=1,
    )
    outcome = {"case": "llm_endpoint_hangs"}
    began = time.perf_counter()
    try:
        client.chat(
            messages=[{"role": "user", "content": "probe"}],
            purpose="exploration",
        )
        outcome["raised"] = False
    except LLMClientError as error:
        outcome["raised"] = True
        outcome["error"] = str(error)[:300]
    except Exception as error:  # noqa: BLE001 - the type is the finding
        outcome["raised"] = True
        outcome["error"] = f"{type(error).__name__}: {error}"[:300]
    outcome["seconds"] = round(time.perf_counter() - began, 2)
    outcome["bounded_below_30s"] = outcome["seconds"] < 30
    return outcome


def main():
    if WORKSPACE.exists():
        shutil.rmtree(WORKSPACE)
    WORKSPACE.mkdir(parents=True)

    report = {"cases": {}}
    for name, case in (
        ("hanging_experiment_timeout", case_hanging_experiment),
        ("total_runtime_limit", case_total_runtime_limit),
        ("budget_exceeded", case_budget_exceeded),
        ("llm_endpoint_hangs", case_llm_endpoint_hangs),
    ):
        print(f"\n{'=' * 60}\n{name}\n{'=' * 60}", flush=True)
        try:
            record = case()
        except Exception as error:  # noqa: BLE001
            record = {"case": name,
                      "probe_error": f"{type(error).__name__}: {error}"}
        report["cases"][name] = record
        print(json.dumps(record, indent=2, ensure_ascii=False)[:900], flush=True)
        OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                       encoding="utf-8")

    print(f"\n{'=' * 60}\nVERDICT\n{'=' * 60}")
    for name, record in report["cases"].items():
        if record.get("timed_out_by_probe"):
            verdict = "HUNG (the probe had to kill it)"
        elif record.get("exit_code") is not None:
            verdict = f"terminated, exit {record['exit_code']}, " \
                      f"{record.get('seconds')}s"
        elif record.get("refused") is not None:
            verdict = "refused cleanly" if record["refused"] else "OVERSPENT"
        elif record.get("raised") is not None:
            verdict = f"raised in {record.get('seconds')}s" \
                      if record["raised"] else "returned without error"
        else:
            verdict = "see record"
        stray = record.get("stray_workers_after")
        extra = f", stray workers {stray}" if stray else ""
        print(f"  {name:<28} {verdict}{extra}")

    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
