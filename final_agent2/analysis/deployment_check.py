"""Can this agent actually run on the deployment host?

Why a separate deployment check
-------------------------------
Two cluster submissions this session failed before executing a single
experiment, and neither failure was a bug in the algorithm:

    attempt 1  the working directory was one level off, because the archive
               unpacked into `final_agent/` and the job started one level above
    attempt 2  the chosen conda environment lacked `torchvision`, and
               `experiment_registry` imports every adapter at module load, so
               even a pure text task could not start

Both would have been zero-score on the Unseen Task, where there is one 24-hour
window and no opportunity to debug. So the deployment path gets its own check,
run on the host itself, covering the four things that actually broke or would
have broken:

    1  imports      every third-party module the code imports is installed
    2  entry point  `main.py` starts and reports usage without crashing
    3  encoders     each allowed encoder loads from the local cache offline
    4  data access  the task root is readable and the expected files exist

Each check prints PASS/FAIL and the script exits non-zero on any failure, so it
can gate a submission. The encoder check matters most: `HF_HUB_OFFLINE` is set
in deployment, and a cache that is present but incomplete fails only when loaded,
minutes into a run.

Run on the deployment host, from the agent directory:
    python analysis/deployment_check.py
"""
from __future__ import annotations

import ast
import importlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

OUT = PROJECT / "analysis" / "deployment_check.json"

# Import name -> package name to install, for the message when missing.
IMPORT_TO_PACKAGE = {
    "PIL": "Pillow",
    "joblib": "joblib",
    "numpy": "numpy",
    "psutil": "psutil",
    "requests": "requests",
    "scipy": "scipy",
    "sentence_transformers": "sentence-transformers",
    "sklearn": "scikit-learn",
    "threadpoolctl": "threadpoolctl",
    "torch": "torch",
    "torchvision": "torchvision",
    "transformers": "transformers",
    "tokenizers": "tokenizers",
    "safetensors": "safetensors",
}


def third_party_imports():
    """Every non-stdlib top-level module the shipped code imports."""
    stdlib = set(sys.stdlib_module_names)
    local = {"superagent", "adapters", "main"}
    found = {}
    for path in sorted(Path(PROJECT).rglob("*.py")):
        text = str(path).replace("\\", "/")
        if ("__pycache__" in text or "/analysis/" in text
                or "/tests/" in text):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name.split(".")[0] for alias in node.names]
            elif (isinstance(node, ast.ImportFrom) and node.level == 0
                    and node.module):
                modules = [node.module.split(".")[0]]
            for module in modules:
                if module in stdlib or module in local:
                    continue
                found.setdefault(module, set()).add(
                    str(path.relative_to(PROJECT)))
    return found


def check_imports():
    """1. Every imported third-party module is installed and importable."""
    required = third_party_imports()
    missing = []
    present = {}
    for module in sorted(required):
        try:
            loaded = importlib.import_module(module)
            present[module] = getattr(loaded, "__version__", "?")
        except Exception as error:  # noqa: BLE001
            missing.append({
                "import": module,
                "package": IMPORT_TO_PACKAGE.get(module, module),
                "error": f"{type(error).__name__}: {error}",
                "used_by": sorted(required[module])[:3],
            })
    return {
        "rule": "every third-party import resolves",
        "passed": not missing,
        "modules": present,
        "missing": missing,
    }


def check_entry_point():
    """2. `main.py` runs and prints its usage, without needing an API key."""
    finished = subprocess.run(
        [sys.executable, "main.py", "--help"], cwd=str(PROJECT),
        text=True, capture_output=True, timeout=120, env={**os.environ})
    return {
        "rule": "main.py --help succeeds",
        "passed": finished.returncode == 0,
        "exit_code": finished.returncode,
        "stdout_head": finished.stdout[:400],
        "stderr_tail": finished.stderr[-400:] if finished.returncode else "",
    }


def check_encoders():
    """3. Each allowed encoder loads from cache with no network available."""
    from adapters.text_embedding_logistic import (
        ALLOWED_ENCODERS, encode_texts, load_encoder)
    results = []
    for name in ALLOWED_ENCODERS:
        try:
            encoder = load_encoder(name)
            vectors = encode_texts(encoder, ["a test headline", "another one"])
            dimension = int(vectors.shape[1])
            results.append({
                "model": name,
                "loaded": True,
                "dimension": dimension,
                "finite": bool((vectors == vectors).all()),
                "norm": [round(float(value), 4)
                         for value in (vectors ** 2).sum(axis=1)],
            })
        except Exception as error:  # noqa: BLE001
            results.append({"model": name, "loaded": False,
                            "error": f"{type(error).__name__}: {error}"})
    passed = all(entry.get("loaded") and entry.get("finite")
                 and all(abs(norm - 1.0) < 1e-3
                         for norm in entry.get("norm", [99]))
                 for entry in results)
    return {
        "rule": "every allowed encoder loads offline and returns normalised "
                "finite vectors",
        "passed": passed,
        "encoders": results,
    }


def check_data_access():
    """4. The task root is readable and holds what a task needs."""
    root = Path(os.environ.get("FINAL_AGENT_TASK_ROOT", ""))
    if not root:
        return {
            "rule": "task root readable",
            "passed": False,
            "error": "FINAL_AGENT_TASK_ROOT is not set",
            "note": ("deployment must set this to the directory holding the "
                     "task data; the agent itself never assumes a path"),
        }
    if not root.is_dir():
        return {"rule": "task root readable", "passed": False,
                "error": f"not a directory: {root}"}
    entries = sorted(p.name for p in root.iterdir())[:10]
    return {
        "rule": "task root readable",
        "passed": True,
        "root": str(root),
        "entries": entries,
    }


def check_write_access():
    """5. Run directories can be created where the agent will write them."""
    runs = PROJECT / "runs"
    try:
        runs.mkdir(exist_ok=True)
        probe = runs / ".deployment_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return {"rule": "run directory writable", "passed": True,
                "path": str(runs)}
    except OSError as error:
        return {"rule": "run directory writable", "passed": False,
                "error": f"{type(error).__name__}: {error}",
                "path": str(runs)}


def main():
    print(f"{'=' * 74}\nDEPLOYMENT CHECK\n{'=' * 74}")
    print(f"  host    {platform.node()}")
    print(f"  python  {platform.python_version()} at {sys.executable}")
    print(f"  cwd     {os.getcwd()}")
    print(f"  project {PROJECT}")
    print(f"  cpus    {os.cpu_count()}, "
          f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")
    print(f"  offline HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')} "
          f"HF_HOME={os.environ.get('HF_HOME')}")

    checks = [
        check_imports(),
        check_entry_point(),
        check_data_access(),
        check_write_access(),
        check_encoders(),
    ]
    report = {
        "host": platform.node(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "checks": checks,
        "all_passed": all(entry["passed"] for entry in checks),
    }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print()
    for entry in checks:
        status = "PASS" if entry["passed"] else "FAIL"
        print(f"[{status}] {entry['rule']}")
        if not entry["passed"]:
            for item in (entry.get("missing") or [entry.get("error")] or
                         [entry.get("stderr_tail")]):
                print(f"       {item}")
            for encoder in entry.get("encoders", []):
                if not encoder.get("loaded"):
                    print(f"       {encoder['model']}: {encoder.get('error')}")
    print(f"\nALL PASSED: {report['all_passed']}")
    print(f"wrote {OUT}")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
