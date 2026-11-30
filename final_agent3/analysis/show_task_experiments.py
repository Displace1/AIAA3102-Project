"""Per-experiment validation for one task in the LLM freeze.

Answers a specific question: for a task whose final score looks bad, was every
candidate bad, or did selection pick the wrong one? The distinction decides
whether this is a limitation of the agent or a bug in selection.

mrpc is the motivating case: test accuracy 0.669 but balanced accuracy 0.512 and
ROC-AUC 0.473, which is at or below chance. If every experiment looked like that
on validation too, the representation is simply wrong for this dataset. If some
candidate clearly beat chance, selection or the decision rule is at fault.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

run_directory = Path(sys.argv[1])
experiments = sorted((run_directory / "experiments").glob("exp_*"))

print(f"{'exp':<8}{'val_acc':>9}{'bal_acc':>9}{'f1_macro':>10}"
      f"{'roc_auc':>9}  model")
for directory in experiments:
    metrics_path = directory / "metrics.json"
    if not metrics_path.is_file():
        print(f"{directory.name:<8}{'—':>9}  (no metrics)")
        continue
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    plan_path = directory / "plan.json"
    model = ""
    if plan_path.is_file():
        model = json.loads(plan_path.read_text(encoding="utf-8")).get(
            "adapter_name") or ""

    def show(key, width=9):
        value = metrics.get(key)
        return f"{value:>{width}.4f}" if isinstance(value, (int, float)) else f"{'—':>{width}}"

    print(f"{directory.name:<8}{show('validation_accuracy')}"
          f"{show('balanced_accuracy')}{show('f1_macro', 10)}"
          f"{show('roc_auc')}  {model}")

lock_path = run_directory / "solution_lock.json"
if lock_path.is_file():
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    print(f"\nselected: {lock.get('selected_experiment')} "
          f"({lock.get('selected_model')}) "
          f"on metric {lock.get('selection_metric')}")
