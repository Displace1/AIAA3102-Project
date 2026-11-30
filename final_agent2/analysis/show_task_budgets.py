"""Print the execution budget each task will run under.

Run before submitting a re-run: the three tasks being redone failed on an
under-sized budget, so the point of the re-run is specifically that the caps
changed. Printing them makes that checkable rather than assumed.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from analysis import freeze_all_tasks as freeze  # noqa: E402


def main():
    print(f"{'task':<16}{'max_experiments':>16}{'max_runtime_min':>17}"
          f"{'exp_timeout_s':>15}")
    with tempfile.TemporaryDirectory() as workspace:
        for name in freeze.all_task_names():
            work = Path(workspace) / name
            work.mkdir()
            _, config = freeze.build_config(name, work)
            execution = config["execution"]
            print(f"{name:<16}{execution['max_experiments']:>16}"
                  f"{execution['max_runtime_minutes']:>17}"
                  f"{execution['experiment_timeout_seconds']:>15}")


if __name__ == "__main__":
    main()
