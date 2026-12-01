"""Print the experiment budget each task will run under.

A task's effective ceiling is now just `max_experiments`; the marginal-gain
extension was tried and dropped, so this confirms no extension keys remain in any
generated config and that the image task matches the text tasks.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from analysis import freeze_all_tasks as freeze  # noqa: E402


def main():
    leftover = []
    print(f"{'task':<16}{'max_exp':>8}{'cap_min':>9}  extension keys")
    for name in freeze.all_task_names():
        with tempfile.TemporaryDirectory() as workspace:
            work = Path(workspace) / name
            work.mkdir()
            _, config = freeze.build_config(name, work)
        execution = config["execution"]
        keys = sorted(k for k in execution if "extension" in k)
        if keys:
            leftover.append((name, keys))
        print(f"{name:<16}{execution['max_experiments']:>8}"
              f"{execution['max_runtime_minutes']:>9}  {keys or '-'}")

    print()
    if leftover:
        print("PROBLEM: extension keys still present")
        for name, keys in leftover:
            print(f"  {name}: {keys}")
        return 1
    print("no extension keys in any config")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
