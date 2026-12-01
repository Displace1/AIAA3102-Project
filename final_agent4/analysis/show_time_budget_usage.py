"""Which tasks were actually constrained by time, and which stopped on their own?

This decides whether more wall clock would buy anything. A task that stopped
because `no_validation_improvement` has converged: extra time changes nothing.
A task that stopped at `maximum_runtime_reached` was cut off mid-search, and its
score is a lower bound.

The comparison is only meaningful per task, because the caps already differ by
task kind: text tasks including the released pair get 150 minutes, images 90.
"""
from __future__ import annotations

import json
from pathlib import Path

RECORD = Path(__file__).resolve().parents[1] / "analysis" / "freeze_record_llm.json"


def main():
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    tasks = record.get("tasks") or {}

    print(f"{'task':<16}{'exp':>4}{'elapsed_min':>12}{'cap_min':>8}"
          f"{'headroom':>10}  stop")
    cut_off = []
    converged = []
    for name in sorted(tasks):
        entry = tasks[name]
        stop = entry.get("stop") or {}
        execution = (entry.get("config") or {}).get("execution") or {}
        reason = stop.get("reason")
        elapsed = (stop.get("elapsed_seconds") or 0) / 60
        cap = execution.get("max_runtime_minutes")
        headroom = (cap - elapsed) if cap else None
        experiments = stop.get("completed_experiments") or 0
        print(f"{name:<16}{experiments:>4}{elapsed:>12.1f}"
              f"{(cap or 0):>8}{headroom:>10.1f}  {reason}")
        if reason == "maximum_runtime_reached":
            cut_off.append(name)
        elif reason:
            converged.append(name)

    print()
    print(f"cut off by the clock ({len(cut_off)}): {', '.join(cut_off) or 'none'}")
    print(f"stopped on their own ({len(converged)}): ",
          f"{', '.join(converged) or 'none'}")
    print()
    if cut_off:
        print("Those tasks would gain from a longer cap; the others would not.")
    else:
        print("No task was clock-limited, so a longer cap buys nothing here.")


if __name__ == "__main__":
    main()
