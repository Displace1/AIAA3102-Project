"""End-to-end executability probes for the frozen agent.

Each case drives main.py. A local stand-in answers the planner, or the
endpoint is a black hole. No official split is read and no real model call
is made. Adapter sleep and forced failures come from analysis/probe_hooks,
which is on PYTHONPATH only for the child process.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

HOOKS = Path(__file__).resolve().parent / "probe_hooks"
OUT = PROJECT / "analysis" / "executability_probe.json"
WORKSPACE = PROJECT / "runs_executability_probe"
SHIPPED_LLM = PROJECT / "configs" / "llm.json"
SHIPPED_PRICING = PROJECT / "configs" / "model_pricing.json"

FOREST_PLAN = {
    "action": "run_experiment",
    "adapter_name": "tabular_random_forest",
    "hyperparameters": {
        "n_estimators": 50,
        "max_depth": 4,
        "max_features": "sqrt",
        "min_samples_leaf": 1,
        "class_weight": None,
        "numeric_preprocessing": "none",
        "categorical_preprocessing": "onehot",
        "ordinal_preprocessing": "ordinal",
    },
    "reason": "Probe a second model family after the linear baseline.",
}


def write_task(root, rows=400, seed=0):
    import numpy as np

    rng = np.random.default_rng(seed)
    features = rng.normal(size=(rows, 6))
    labels = (features[:, 0] + features[:, 1] * 0.4 > 0).astype(int)
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    cut = int(rows * 0.6)
    val = int(rows * 0.8)
    np.save(data / "C_train.npy", features[:cut])
    np.save(data / "y_train.npy", labels[:cut])
    np.save(data / "C_val.npy", features[cut:val])
    np.save(data / "y_val.npy", labels[cut:val])
    np.save(data / "C_test.npy", features[val:])
    np.save(data / "y_test.npy", labels[val:])
    return data


def task_config(data, **execution):
    base = {
        "random_seed": 42,
        "evaluate_test": False,
        "planner_mode": "deterministic",
        "initial_deterministic_experiments": 2,
        "max_experiments": 4,
        "max_runtime_minutes": 30,
        "no_improvement_patience": 3,
        "minimum_improvement": 0.001,
        "maximum_planner_errors": 2,
        "maximum_same_experiment_errors": 2,
        "experiment_timeout_seconds": 60,
        "maximum_memory_mb": 4096,
        "maximum_cpu_threads": 2,
        "resource_poll_interval_seconds": 0.2,
    }
    base.update(execution)
    return {
        "run_type": "development_run",
        "task": {"name": "executability_probe", "metric": "accuracy"},
        "data": {
            "format": "npy_split",
            "train_features": str(data / "C_train.npy"),
            "train_labels": str(data / "y_train.npy"),
            "validation_features": str(data / "C_val.npy"),
            "validation_labels": str(data / "y_val.npy"),
            "test_features": str(data / "C_test.npy"),
        },
        "execution": base,
    }


def write_llm(path, **overrides):
    config = json.loads(SHIPPED_LLM.read_text(encoding="utf-8"))
    config.update(overrides)
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


def write_pricing(path, task, exploration, input_price="0.000001", output_price="1.00"):
    pricing = json.loads(SHIPPED_PRICING.read_text(encoding="utf-8"))
    pricing["task_budget_rmb"] = str(task)
    pricing["exploration_limit_rmb"] = str(exploration)
    for model in pricing["models"].values():
        model["input_rmb_per_million_tokens"] = str(input_price)
        model["output_rmb_per_million_tokens"] = str(output_price)
    path.write_text(json.dumps(pricing, indent=2), encoding="utf-8")


def openai_body(content, prompt_tokens=10, completion_tokens=10):
    return {
        "id": "probe",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class ScriptedLLM:
    """OpenAI-shaped endpoint on 127.0.0.1. `responses` is a list of bodies."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length else b""
                index = len(server.calls)
                server.calls.append({"path": self.path, "bytes": len(raw)})
                body = server.responses[min(index, len(server.responses) - 1)]
                payload = json.dumps(body).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                return

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def endpoint(self):
        return f"http://127.0.0.1:{self.port}/v1/chat/completions"

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def prepare(name):
    root = WORKSPACE / name
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    data = write_task(root)
    return root, data


def child_env(root, behavior="", llm_path=None, pricing_path=None):
    env = os.environ.copy()
    env["AIGC_API_KEY"] = env.get("AIGC_API_KEY") or "probe-key"
    env["PYTHONPATH"] = str(HOOKS) + os.pathsep + env.get("PYTHONPATH", "")
    env["PROBE_ADAPTER_BEHAVIOR"] = behavior
    if llm_path is not None:
        env["SUPERAGENT_LLM_CONFIG"] = str(llm_path)
    if pricing_path is not None:
        env["SUPERAGENT_PRICING_CONFIG"] = str(pricing_path)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def command(config_path, runs_dir, resume=None):
    cmd = [sys.executable, "-u", "main.py", "--config", str(config_path),
           "--runs-dir", str(runs_dir)]
    if resume is not None:
        cmd.extend(["--resume-run", str(resume)])
    return cmd


def launch(config_path, runs_dir, env, log_path, resume=None):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        command(config_path, runs_dir, resume),
        cwd=str(PROJECT),
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    process._probe_log = log
    return process


def finish(process, timeout):
    log = process._probe_log
    try:
        code = process.wait(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        kill_tree(process.pid)
        code = process.wait(timeout=15)
        timed_out = True
    log.close()
    return code, timed_out


def kill_tree(pid):
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    processes = parent.children(recursive=True) + [parent]
    for process in processes:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    gone, alive = psutil.wait_procs(processes, timeout=5)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=3)


def stray_workers():
    current = os.getpid()
    found = []
    for process in psutil.process_iter(["pid", "cmdline"]):
        try:
            if process.pid == current:
                continue
            cmdline = " ".join(process.info.get("cmdline") or [])
            if "isolated_worker" in cmdline or "executability_probe" in cmdline:
                continue
            if "experiment-" in (process.name() or ""):
                found.append(process.pid)
            cmdline_lower = cmdline.lower()
            if "multiprocessing" in cmdline_lower and "spawn" in cmdline_lower and str(PROJECT).lower() in cmdline_lower:
                found.append(process.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def latest_run(runs_dir):
    runs = sorted(path for path in runs_dir.glob("*") if path.is_dir())
    return runs[-1] if runs else None


def read_json(path):
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "unparseable"


def read_text(path):
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8", errors="replace")


def ledger_records(run_dir):
    path = run_dir / "budget_ledger.jsonl" if run_dir else None
    if path is None or not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def wait_for(predicate, timeout):
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        value = predicate()
        if value:
            return value
        time.sleep(0.25)
    return None


def summarise(run_dir, log_path, code, timed_out, seconds):
    record = {
        "exit_code": code,
        "timed_out_by_probe": timed_out,
        "seconds": round(seconds, 1),
        "run_directory": str(run_dir) if run_dir else None,
        "stdout_tail": read_text(log_path)[-900:],
    }
    if run_dir is not None:
        record["stop_reason.json"] = read_json(run_dir / "stop_reason.json")
        record["summary.json"] = read_json(run_dir / "summary.json")
        record["solution_lock.json"] = read_json(run_dir / "solution_lock.json")
        record["run_state.json"] = read_json(run_dir / "run_state.json")
        record["errors"] = read_text(run_dir / "errors.jsonl")[-1200:]
        record["ledger"] = ledger_records(run_dir)
    return record


def judge(checks):
    failed = [name for name, ok, _detail in checks if not ok]
    return {
        "passed": not failed,
        "failed_checks": failed,
        "checks": {
            name: {"ok": bool(ok), "detail": detail}
            for name, ok, detail in checks
        },
    }


def locked_model(record):
    lock = record.get("solution_lock.json") or {}
    return bool(lock.get("solution_locked")) and bool(lock.get("selected_experiment"))


def stop_reason(record):
    reason = record.get("stop_reason.json") or {}
    return reason.get("reason")


def run_to_completion(root, config, env, timeout):
    config_path = root / "task_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    log_path = root / "probe.log"
    started = time.perf_counter()
    process = launch(config_path, root / "runs", env, log_path)
    code, timed_out = finish(process, timeout)
    seconds = time.perf_counter() - started
    time.sleep(0.4)
    run_dir = latest_run(root / "runs")
    record = summarise(run_dir, log_path, code, timed_out, seconds)
    record["stray_workers_after"] = stray_workers()
    return record


def forest_plan(n_estimators):
    plan = json.loads(json.dumps(FOREST_PLAN))
    plan["hyperparameters"]["n_estimators"] = n_estimators
    return json.dumps(plan)


def case_partial_success_then_timeout():
    """exp_001 finishes. exp_002 sleeps and is killed. The first model stays locked."""
    root, data = prepare("partial_success")
    config = task_config(
        data,
        experiment_timeout_seconds=45,
        initial_deterministic_experiments=2,
        planner_mode="deterministic",
    )
    env = child_env(root, behavior="hang:tabular_extra_trees")
    record = run_to_completion(root, config, env, timeout=120)
    failures = (record.get("summary.json") or {}).get("failures") or []
    timeout_failures = [
        item for item in failures
        if item.get("error_type") == "experiment_timeout"
    ]
    # A successful run has no failures list on the summary; read experiments.
    exp2 = None
    run_dir = Path(record["run_directory"]) if record.get("run_directory") else None
    if run_dir:
        exp2 = read_json(run_dir / "experiments" / "exp_002" / "experiment.json")
    exp2_type = (exp2 or {}).get("error_type")
    selected = (record.get("solution_lock.json") or {}).get("selected_experiment")
    record["verdict"] = judge([
        ("process_exited", not record["timed_out_by_probe"], record["seconds"]),
        ("exit_ok", record["exit_code"] == 0, record["exit_code"]),
        ("exp001_locked", selected == "exp_001", selected),
        ("exp002_timed_out", exp2_type == "experiment_timeout", exp2_type),
        ("not_all_failed", stop_reason(record) != "all_experiments_failed", stop_reason(record)),
        ("no_stray_workers", record["stray_workers_after"] == [], record["stray_workers_after"]),
    ])
    record["timeout_failures_on_summary"] = timeout_failures
    return record


def case_true_worker_hang():
    """The first worker sleeps. The parent kills it and still runs the next experiment."""
    root, data = prepare("worker_hang")
    config = task_config(
        data,
        experiment_timeout_seconds=45,
        planner_mode="deterministic",
    )
    env = child_env(root, behavior="hang:tabular_one_hot_logistic")
    record = run_to_completion(root, config, env, timeout=150)
    run_dir = Path(record["run_directory"]) if record.get("run_directory") else None
    exp1 = read_json(run_dir / "experiments" / "exp_001" / "experiment.json") if run_dir else None
    exp2 = read_json(run_dir / "experiments" / "exp_002" / "experiment.json") if run_dir else None
    record["verdict"] = judge([
        ("process_exited", not record["timed_out_by_probe"], record["seconds"]),
        ("exp001_killed", (exp1 or {}).get("error_type") == "experiment_timeout",
         (exp1 or {}).get("error_type")),
        ("exp002_ran", (exp2 or {}).get("status") == "success", (exp2 or {}).get("status")),
        ("finished_under_120s", record["seconds"] < 120, record["seconds"]),
        ("no_stray_workers", record["stray_workers_after"] == [], record["stray_workers_after"]),
    ])
    return record


def case_memory_limit():
    """A worker over the memory cap is killed and the parent continues to the next one."""
    root, data = prepare("memory_limit")
    config = task_config(
        data,
        maximum_memory_mb=64,
        experiment_timeout_seconds=30,
        planner_mode="deterministic",
    )
    env = child_env(root)
    record = run_to_completion(root, config, env, timeout=60)
    run_dir = Path(record["run_directory"]) if record.get("run_directory") else None
    types = []
    if run_dir:
        for name in ("exp_001", "exp_002"):
            experiment = read_json(run_dir / "experiments" / name / "experiment.json")
            types.append((experiment or {}).get("error_type"))
    record["verdict"] = judge([
        ("process_exited", not record["timed_out_by_probe"], record["seconds"]),
        ("both_experiments_recorded", types == ["memory_limit_exceeded", "memory_limit_exceeded"], types),
        ("no_stray_workers", record["stray_workers_after"] == [], record["stray_workers_after"]),
    ])
    return record


def case_maximum_runtime():
    """One experiment is allowed to finish. The loop then stops on the wall clock."""
    root, data = prepare("runtime_limit")
    server = ScriptedLLM([openai_body("should-not-be-called")])
    try:
        write_llm(
            root / "llm.json",
            endpoint=server.endpoint,
            timeout_seconds=5,
            max_retries=1,
            planner_max_tokens=200,
            planner_response_attempts=1,
            planner_plan_repairs=1,
        )
        write_pricing(root / "pricing.json", task="20.00", exploration="18.50")
        config = task_config(
            data,
            planner_mode="llm",
            initial_deterministic_experiments=1,
            max_experiments=4,
            max_runtime_minutes=1,
            experiment_timeout_seconds=120,
        )
        env = child_env(
            root,
            behavior="slow:tabular_one_hot_logistic:70",
            llm_path=root / "llm.json",
            pricing_path=root / "pricing.json",
        )
        record = run_to_completion(root, config, env, timeout=150)
        record["mock_calls"] = len(server.calls)
        record["verdict"] = judge([
            ("process_exited", not record["timed_out_by_probe"], record["seconds"]),
            ("stop_is_runtime", stop_reason(record) == "maximum_runtime_reached", stop_reason(record)),
            ("model_locked", locked_model(record), (record.get("solution_lock.json") or {}).get("selected_experiment")),
            ("planner_not_called", len(server.calls) == 0, len(server.calls)),
        ])
        return record
    finally:
        server.close()


def case_planner_errors():
    """Invalid planner JSON, through main.py, stops at the planner-error cap."""
    root, data = prepare("planner_errors")
    server = ScriptedLLM([openai_body("this is not json")])
    try:
        write_llm(
            root / "llm.json",
            endpoint=server.endpoint,
            timeout_seconds=5,
            max_retries=1,
            planner_max_tokens=200,
            planner_response_attempts=1,
            planner_plan_repairs=1,
        )
        write_pricing(root / "pricing.json", task="20.00", exploration="18.50")
        config = task_config(
            data,
            planner_mode="llm",
            initial_deterministic_experiments=1,
            maximum_planner_errors=2,
            max_experiments=6,
        )
        env = child_env(root, llm_path=root / "llm.json", pricing_path=root / "pricing.json")
        record = run_to_completion(root, config, env, timeout=90)
        record["mock_calls"] = len(server.calls)
        record["verdict"] = judge([
            ("process_exited", not record["timed_out_by_probe"], record["seconds"]),
            ("exit_ok", record["exit_code"] == 0, record["exit_code"]),
            ("stop_is_planner_errors", stop_reason(record) == "maximum_planner_errors_reached", stop_reason(record)),
            ("model_locked", locked_model(record), (record.get("solution_lock.json") or {}).get("selected_experiment")),
            ("two_failed_calls", len(server.calls) == 2, len(server.calls)),
            ("errors_logged", "planner" in (record.get("errors") or ""), record.get("errors", "")[:200]),
        ])
        return record
    finally:
        server.close()


def case_same_experiment_errors():
    """The planner repeats one failing adapter until the repeat-error cap."""
    root, data = prepare("same_experiment_errors")
    server = ScriptedLLM([
        openai_body(forest_plan(50)),
        openai_body(forest_plan(80)),
        openai_body(forest_plan(100)),
    ])
    try:
        write_llm(
            root / "llm.json",
            endpoint=server.endpoint,
            timeout_seconds=5,
            max_retries=1,
            planner_max_tokens=400,
            planner_response_attempts=1,
            planner_plan_repairs=1,
        )
        write_pricing(root / "pricing.json", task="20.00", exploration="18.50")
        config = task_config(
            data,
            planner_mode="llm",
            initial_deterministic_experiments=1,
            maximum_same_experiment_errors=2,
            maximum_planner_errors=4,
            max_experiments=6,
        )
        env = child_env(
            root,
            behavior="fail:tabular_random_forest",
            llm_path=root / "llm.json",
            pricing_path=root / "pricing.json",
        )
        record = run_to_completion(root, config, env, timeout=90)
        record["mock_calls"] = len(server.calls)
        record["verdict"] = judge([
            ("process_exited", not record["timed_out_by_probe"], record["seconds"]),
            ("stop_is_repeated_error",
             stop_reason(record) == "maximum_same_experiment_errors_reached",
             stop_reason(record)),
            ("model_locked", locked_model(record), (record.get("solution_lock.json") or {}).get("selected_experiment")),
            ("two_failing_runs", len(server.calls) == 2, len(server.calls)),
        ])
        return record
    finally:
        server.close()


def case_shipped_llm_hang():
    """One planner failure using the shipped timeout and retry settings."""
    root, data = prepare("shipped_llm_hang")
    write_llm(
        root / "llm.json",
        endpoint="http://10.255.255.1:9/v1/chat/completions",
    )
    config = task_config(
        data,
        planner_mode="llm",
        initial_deterministic_experiments=1,
        maximum_planner_errors=1,
        max_experiments=4,
    )
    env = child_env(root, llm_path=root / "llm.json", pricing_path=SHIPPED_PRICING)
    record = run_to_completion(root, config, env, timeout=180)
    record["verdict"] = judge([
        ("process_exited_itself", not record["timed_out_by_probe"], record["seconds"]),
        ("stop_is_planner_errors", stop_reason(record) == "maximum_planner_errors_reached", stop_reason(record)),
        ("model_locked", locked_model(record), (record.get("solution_lock.json") or {}).get("selected_experiment")),
        ("bounded_under_180s", record["seconds"] < 180, record["seconds"]),
    ])
    return record


def case_exploration_limit():
    """Exploration cap rejects the call while the task cap still has room."""
    root, data = prepare("exploration_limit")
    server = ScriptedLLM([openai_body(forest_plan(50))])
    try:
        write_llm(
            root / "llm.json",
            endpoint=server.endpoint,
            timeout_seconds=5,
            max_retries=1,
            planner_max_tokens=1000,
            planner_response_attempts=1,
            planner_plan_repairs=1,
        )
        # Output price makes a 1000-token projection cost 0.001 RMB.
        # Exploration limit is below that. Task limit is not.
        write_pricing(
            root / "pricing.json",
            task="20.00",
            exploration="0.0001",
            input_price="0.000001",
            output_price="1.00",
        )
        config = task_config(
            data,
            planner_mode="llm",
            initial_deterministic_experiments=1,
            max_experiments=4,
        )
        env = child_env(root, llm_path=root / "llm.json", pricing_path=root / "pricing.json")
        record = run_to_completion(root, config, env, timeout=60)
        errors = record.get("errors") or ""
        record["mock_calls"] = len(server.calls)
        record["verdict"] = judge([
            ("process_exited", not record["timed_out_by_probe"], record["seconds"]),
            ("stop_is_budget", stop_reason(record) == "llm_budget_exhausted", stop_reason(record)),
            ("exploration_message", "Exploration call rejected" in errors, errors[-300:]),
            ("no_call_made", len(server.calls) == 0, len(server.calls)),
            ("ledger_empty", record.get("ledger") == [], len(record.get("ledger") or [])),
            ("model_locked", locked_model(record), (record.get("solution_lock.json") or {}).get("selected_experiment")),
        ])
        return record
    finally:
        server.close()


def case_actual_over_budget():
    """The projection fits. The recorded token count does not. The ledger is written first."""
    root, data = prepare("actual_over_budget")
    # 1000 max output tokens project to 0.001. Reporting 5000 completion
    # tokens costs 0.005, over the 0.0015 hard limit.
    server = ScriptedLLM([
        openai_body(forest_plan(50), prompt_tokens=10, completion_tokens=5000),
    ])
    try:
        write_llm(
            root / "llm.json",
            endpoint=server.endpoint,
            timeout_seconds=5,
            max_retries=1,
            planner_max_tokens=1000,
            planner_response_attempts=1,
            planner_plan_repairs=1,
        )
        write_pricing(
            root / "pricing.json",
            task="0.0015",
            exploration="0.0015",
            input_price="0.000001",
            output_price="1.00",
        )
        config = task_config(
            data,
            planner_mode="llm",
            initial_deterministic_experiments=1,
            max_experiments=4,
        )
        env = child_env(root, llm_path=root / "llm.json", pricing_path=root / "pricing.json")
        record = run_to_completion(root, config, env, timeout=60)
        ledger = record.get("ledger") or []
        over = [line for line in ledger if line.get("over_budget") is True]
        record["mock_calls"] = len(server.calls)
        record["verdict"] = judge([
            ("process_exited", not record["timed_out_by_probe"], record["seconds"]),
            ("stop_is_budget", stop_reason(record) == "llm_budget_exhausted", stop_reason(record)),
            ("ledger_flags_over_budget", len(over) == 1, over),
            ("only_one_call", len(server.calls) == 1 and len(ledger) == 1, len(server.calls)),
            ("model_locked", locked_model(record), (record.get("solution_lock.json") or {}).get("selected_experiment")),
            ("error_names_actual_usage", "Actual usage exceeded" in (record.get("errors") or ""),
             (record.get("errors") or "")[-300:]),
        ])
        return record
    finally:
        server.close()


def case_budget_after_planned_experiment():
    """One planned experiment finishes. The next planner call is refused."""
    root, data = prepare("budget_after_experiment")
    # Projection of 1000 output tokens is 0.001. Actual 1200 tokens cost
    # 0.0012, so the next projection (0.0012 + 0.001) misses a 0.0015 cap.
    server = ScriptedLLM([
        openai_body(forest_plan(50), prompt_tokens=10, completion_tokens=1200),
        openai_body(forest_plan(80), prompt_tokens=10, completion_tokens=10),
    ])
    try:
        write_llm(
            root / "llm.json",
            endpoint=server.endpoint,
            timeout_seconds=5,
            max_retries=1,
            planner_max_tokens=1000,
            planner_response_attempts=1,
            planner_plan_repairs=1,
        )
        write_pricing(
            root / "pricing.json",
            task="0.0015",
            exploration="0.0015",
            input_price="0.000001",
            output_price="1.00",
        )
        config = task_config(
            data,
            planner_mode="llm",
            initial_deterministic_experiments=1,
            max_experiments=6,
            maximum_planner_errors=3,
        )
        env = child_env(root, llm_path=root / "llm.json", pricing_path=root / "pricing.json")
        record = run_to_completion(root, config, env, timeout=90)
        run_dir = Path(record["run_directory"]) if record.get("run_directory") else None
        exp2 = read_json(run_dir / "experiments" / "exp_002" / "experiment.json") if run_dir else None
        record["mock_calls"] = len(server.calls)
        record["verdict"] = judge([
            ("process_exited", not record["timed_out_by_probe"], record["seconds"]),
            ("planned_experiment_succeeded", (exp2 or {}).get("status") == "success",
             (exp2 or {}).get("status")),
            ("stop_is_budget", stop_reason(record) == "llm_budget_exhausted", stop_reason(record)),
            ("second_call_not_sent", len(server.calls) == 1, len(server.calls)),
            ("within_cap", all(line.get("over_budget") is False for line in record.get("ledger") or []),
             record.get("ledger")),
            ("model_locked", locked_model(record), (record.get("solution_lock.json") or {}).get("selected_experiment")),
        ])
        return record
    finally:
        server.close()


def _poll_run(runs_dir):
    run_dir = latest_run(runs_dir)
    if run_dir is None:
        return None
    state = read_json(run_dir / "run_state.json")
    if not isinstance(state, dict):
        return None
    return run_dir, state


def case_resume_after_kill():
    """Kill after the first experiment is checkpointed. Resume does not redo it."""
    root, data = prepare("resume_after_kill")
    config = task_config(
        data,
        planner_mode="deterministic",
        experiment_timeout_seconds=120,
    )
    config_path = root / "task_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    env = child_env(root, behavior="hang:tabular_extra_trees")
    log_path = root / "first.log"
    started = time.perf_counter()
    process = launch(config_path, root / "runs", env, log_path)

    def ready():
        found = _poll_run(root / "runs")
        if not found:
            return None
        run_dir, state = found
        if (
            "exp_001" in (state.get("completed_experiment_ids") or [])
            and state.get("in_progress_experiment_id") == "exp_002"
        ):
            return run_dir
        return None

    run_dir = wait_for(ready, timeout=40)
    if run_dir is None:
        code, timed_out = finish(process, timeout=1)
        record = summarise(latest_run(root / "runs"), log_path, code, True, time.perf_counter() - started)
        record["verdict"] = judge([
            ("checkpoint_reached", False, record.get("run_state.json")),
        ])
        return record

    exp1_marker = run_dir / "experiments" / "exp_001" / "experiment.json"
    marker_mtime = exp1_marker.stat().st_mtime if exp1_marker.is_file() else None
    kill_tree(process.pid)
    process._probe_log.close()
    time.sleep(0.5)
    strays_after_kill = stray_workers()

    resume_env = child_env(root, behavior="")
    resume_log = root / "resume.log"
    resume_started = time.perf_counter()
    resumed = launch(config_path, root / "runs", resume_env, resume_log, resume=run_dir)
    code, timed_out = finish(resumed, timeout=90)
    resume_text = read_text(resume_log)
    record = summarise(run_dir, resume_log, code, timed_out, time.perf_counter() - resume_started)
    record["first_phase_seconds"] = round(time.perf_counter() - started, 1)
    record["stray_workers_after_kill"] = strays_after_kill
    record["stray_workers_after"] = stray_workers()
    new_mtime = exp1_marker.stat().st_mtime if exp1_marker.is_file() else None
    state = record.get("run_state.json") or {}
    record["verdict"] = judge([
        ("killed_clean", strays_after_kill == [], strays_after_kill),
        ("resume_exited", not timed_out and code == 0, code),
        ("skipped_exp001", "exp_001: already completed; skipping" in resume_text, resume_text[-400:]),
        ("exp001_not_rewritten", marker_mtime == new_mtime, (marker_mtime, new_mtime)),
        ("resume_count", (state.get("resume_count") or 0) >= 1, state.get("resume_count")),
        ("model_locked", locked_model(record), (record.get("solution_lock.json") or {}).get("selected_experiment")),
    ])
    return record


def case_resume_no_double_charge():
    """Kill after the ledger line exists. Resume must not record that call again."""
    root, data = prepare("resume_ledger")
    server = ScriptedLLM([
        openai_body(forest_plan(50), prompt_tokens=10, completion_tokens=20),
        openai_body(forest_plan(80), prompt_tokens=10, completion_tokens=20),
    ])
    try:
        write_llm(
            root / "llm.json",
            endpoint=server.endpoint,
            timeout_seconds=5,
            max_retries=1,
            planner_max_tokens=400,
            planner_response_attempts=1,
            planner_plan_repairs=1,
        )
        write_pricing(root / "pricing.json", task="20.00", exploration="18.50")
        config = task_config(
            data,
            planner_mode="llm",
            initial_deterministic_experiments=1,
            max_experiments=2,
            experiment_timeout_seconds=120,
        )
        config_path = root / "task_config.json"
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        env = child_env(
            root,
            behavior="hang:tabular_random_forest",
            llm_path=root / "llm.json",
            pricing_path=root / "pricing.json",
        )
        log_path = root / "first.log"
        process = launch(config_path, root / "runs", env, log_path)

        def ready():
            found = _poll_run(root / "runs")
            if not found:
                return None
            run_dir, state = found
            ledger = ledger_records(run_dir)
            if ledger and state.get("in_progress_experiment_id"):
                return run_dir
            return None

        run_dir = wait_for(ready, timeout=50)
        if run_dir is None:
            code, timed_out = finish(process, timeout=1)
            record = summarise(latest_run(root / "runs"), log_path, code, True, 0)
            record["mock_calls"] = len(server.calls)
            record["verdict"] = judge([
                ("ledger_and_checkpoint", False, record.get("run_state.json")),
            ])
            return record

        lines_before = len(ledger_records(run_dir))
        calls_before = len(server.calls)
        cost_before = ledger_records(run_dir)[-1]["cumulative_cost_rmb"]
        kill_tree(process.pid)
        process._probe_log.close()
        time.sleep(0.5)

        resume_env = child_env(
            root,
            behavior="",
            llm_path=root / "llm.json",
            pricing_path=root / "pricing.json",
        )
        resume_log = root / "resume.log"
        started = time.perf_counter()
        resumed = launch(config_path, root / "runs", resume_env, resume_log, resume=run_dir)
        code, timed_out = finish(resumed, timeout=90)
        record = summarise(run_dir, resume_log, code, timed_out, time.perf_counter() - started)
        ledger = record.get("ledger") or []
        reported = (record.get("stop_reason.json") or {}).get("llm_cost_rmb")
        cumulative = ledger[-1]["cumulative_cost_rmb"] if ledger else None
        record["lines_before"] = lines_before
        record["calls_before"] = calls_before
        record["mock_calls_after"] = len(server.calls)
        try:
            costs_match = (
                reported is not None
                and cumulative is not None
                and Decimal(str(reported)) == Decimal(str(cumulative))
            )
        except Exception:
            costs_match = False
        record["verdict"] = judge([
            ("resume_exited", not timed_out, code),
            ("ledger_not_duplicated", len(ledger) == lines_before, (lines_before, len(ledger))),
            ("no_second_api_call", len(server.calls) == calls_before, (calls_before, len(server.calls))),
            ("cost_unchanged", cumulative == cost_before, (cost_before, cumulative)),
            ("stop_reason_matches_ledger", costs_match, (reported, cumulative)),
            ("model_locked", locked_model(record), (record.get("solution_lock.json") or {}).get("selected_experiment")),
        ])
        return record
    finally:
        server.close()


CASES = (
    ("partial_success_then_timeout", case_partial_success_then_timeout),
    ("true_worker_hang", case_true_worker_hang),
    ("memory_limit", case_memory_limit),
    ("planner_errors", case_planner_errors),
    ("same_experiment_errors", case_same_experiment_errors),
    ("exploration_limit", case_exploration_limit),
    ("actual_over_budget", case_actual_over_budget),
    ("budget_after_planned_experiment", case_budget_after_planned_experiment),
    ("resume_after_kill", case_resume_after_kill),
    ("resume_no_double_charge", case_resume_no_double_charge),
    ("maximum_runtime", case_maximum_runtime),
    ("shipped_llm_hang", case_shipped_llm_hang),
)


def main():
    selected = set(sys.argv[1:])
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    report = {"cases": {}}
    if OUT.is_file() and selected:
        try:
            report = json.loads(OUT.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            report = {"cases": {}}
    report.setdefault("cases", {})

    for name, function in CASES:
        if selected and name not in selected:
            continue
        print(f"\n{'=' * 60}\n{name}\n{'=' * 60}", flush=True)
        try:
            record = function()
        except Exception as error:
            record = {"verdict": {"passed": False, "failed_checks": ["probe_exception"],
                                  "checks": {}},
                      "probe_error": f"{type(error).__name__}: {error}"}
        report["cases"][name] = record
        verdict = record.get("verdict") or {}
        print(
            f"  {'PASS' if verdict.get('passed') else 'FAIL'}  "
            f"{verdict.get('failed_checks')}",
            flush=True,
        )
        OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    print(f"\n{'=' * 60}\nVERDICT\n{'=' * 60}")
    failed = 0
    for name, _function in CASES:
        if name not in report["cases"]:
            continue
        verdict = report["cases"][name].get("verdict") or {}
        mark = "PASS" if verdict.get("passed") else "FAIL"
        if not verdict.get("passed"):
            failed += 1
        print(f"  {mark}  {name}")
    print(f"\nwrote {OUT}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
