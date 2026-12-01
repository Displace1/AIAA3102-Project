#!/bin/bash
# Progress view for the two tasks currently running.
#
# Prints each finished experiment's validation score so the trajectory is
# visible while the job runs. That matters here because the last attempt on
# these two stopped at the wall-clock cap; if the scores have already passed
# the previous best there is no need to wait for the cap, and if they have
# plateaued early there is something to investigate before the job finishes.
A=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent
HPC=/hpc2hdd/home/dsaa2012_065
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

squeue -u "$USER" 2>/dev/null | head -4

for task in qqp yelp_full; do
  echo
  echo "########## $task"
  base="$A/runs_llm_freeze/$task/runs"
  [ -d "$base" ] || { echo "  no runs dir"; continue; }
  latest=$(ls -dt "$base"/*/ 2>/dev/null | head -1)
  [ -n "$latest" ] || { echo "  no run yet"; continue; }

  "$PY" - "$latest" <<'EOF'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
rows = []
for directory in sorted((run / "experiments").glob("exp_*")):
    metrics_path = directory / "metrics.json"
    plan_path = directory / "plan.json"
    if not metrics_path.is_file():
        rows.append((directory.name, None, None, None, "running"))
        continue
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    adapter = ""
    if plan_path.is_file():
        adapter = json.loads(plan_path.read_text(encoding="utf-8")).get(
            "adapter_name") or ""
    rows.append((directory.name,
                 metrics.get("validation_accuracy"),
                 metrics.get("f1_macro"),
                 metrics.get("balanced_accuracy"),
                 adapter))

print(f"  {'exp':<8}{'val_acc':>9}{'f1':>9}{'bal':>9}  adapter")
best = None
for name, accuracy, f1, balanced, adapter in rows:
    if accuracy is None:
        print(f"  {name:<8}{'—':>9}{'—':>9}{'—':>9}  {adapter}")
        continue
    f1_text = f"{f1:.4f}" if isinstance(f1, float) else "—"
    balanced_text = f"{balanced:.4f}" if isinstance(balanced, float) else "—"
    mark = ""
    if f1 is not None and (best is None or f1 > best):
        best = f1
        mark = "  <- best f1"
    print(f"  {name:<8}{accuracy:>9.4f}{f1_text:>9}{balanced_text:>9}  "
          f"{adapter}{mark}")
if best is not None:
    print(f"  best macro_f1 so far: {best:.4f}")
EOF
done
