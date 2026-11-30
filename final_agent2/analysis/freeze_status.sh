#!/bin/bash
# Show where the ten-task LLM freeze stands right now.
#
# Deliberately one screen: which jobs are still queued/running, and for the ones
# finished, the score and the token spend. The point of this view is to answer
# "is it still working, and is anything stuck" at a glance, not to replace the
# full table in analysis/llm_token_summary.md.
AGENT=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

echo "=== running / queued ==="
/opt/slurm/bin/squeue -u "$USER" -o "%.10i %.20j %.9T %.10M %.6D %R" 2>&1 | head -15
n=$(/opt/slurm/bin/squeue -u "$USER" -h 2>/dev/null | wc -l)
echo "  ($n job(s) outstanding)"
echo

echo "=== finished so far ==="
"$PY" - "$AGENT/analysis/freeze_record_llm.json" <<'EOF'
import json
import sys

try:
    record = json.load(open(sys.argv[1], encoding="utf-8"))
except (OSError, ValueError):
    print("  no record yet")
    raise SystemExit(0)

tasks = record.get("tasks") or {}
if not tasks:
    print("  no tasks recorded yet")
    raise SystemExit(0)

done = 0
total_tokens = 0
total_cost = 0.0
print(f"  {'task':<16}{'test':>9}{'tokens':>10}{'cost':>9}  {'done':<6} stop")
for name in sorted(tasks):
    entry = tasks[name]
    tokens = entry.get("tokens") or {}
    test = entry.get("test") or {}
    stop = (entry.get("stop") or {}).get("reason") or "-"
    accuracy = test.get("accuracy")
    n_tokens = tokens.get("total_tokens", 0)
    cost = tokens.get("cost_rmb", 0.0)
    completed = bool(entry.get("completed"))
    done += completed
    total_tokens += n_tokens
    total_cost += cost
    shown = f"{accuracy:.4f}" if accuracy is not None else "-"
    print(f"  {name:<16}{shown:>9}{n_tokens:>10,}{cost:>9.4f}  "
          f"{'yes' if completed else 'no':<6} {stop}")
print(f"\n  {done}/{len(tasks)} completed, "
      f"{total_tokens:,} tokens, {total_cost:.4f} RMB")
EOF
