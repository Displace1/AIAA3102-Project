"""Show which model each run selected, side by side.

A large delta between two runs is only meaningful once you know whether the same
model was chosen. cifar10 moved +14.7pp: if both runs selected resnet18, the
improvement cannot be the model choice and must come from something else
(training duration, input resolution, augmentation). If different models were
chosen, the delta is about selection instead.

This prints the pairing so the delta can be attributed rather than admired.
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
ROWS = PROJECT / "analysis" / "llm_vs_try4_benchmarks.json"


def main():
    rows = json.loads(ROWS.read_text(encoding="utf-8"))
    print(f"{'task':<16}{'delta':>8}  {'try_4 selection':<34}{'this freeze':<34}")
    for row in rows:
        delta = (f"{row['delta_pp']:+.2f}"
                 if row["delta_pp"] is not None else "—")
        old = f"{row['try4_selected']} {row['try4_model']}"
        new = f"{row['freeze_selected']} {row['freeze_model']}"
        print(f"{row['task']:<16}{delta:>8}  {old:<34}{new:<34}")


if __name__ == "__main__":
    main()
