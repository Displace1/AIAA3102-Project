#!/bin/bash
# Detail view for the TREC-6 run: every experiment, then the final test block.
#
# Written as a script because nested quoting through PowerShell mangled the
# inline version twice. The class recall table matters here: ABBR holds 1.6% of
# rows, so macro-F1 is only credible if that class was actually learned rather
# than abandoned in favour of the majority.
A=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

D=$(ls -dt "$A"/runs_trec6/runs/*/ 2>/dev/null | head -1)
echo "run: $(basename "$D")"
echo

"$PY" "$A/analysis/show_task_experiments.py" "$D"

echo
echo "=== final test metrics ==="
"$PY" - "$D" <<'EOF'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
path = run / "final" / "test_metrics.json"
if not path.is_file():
    print("  no test metrics")
    raise SystemExit(1)
m = json.loads(path.read_text(encoding="utf-8"))
ci = m.get("test_accuracy_ci") or {}
print(f"  test_accuracy  {m.get('test_accuracy'):.6f}")
print(f"  95% CI         [{ci.get('ci_low', 0):.4f}, {ci.get('ci_high', 0):.4f}]")
print(f"  f1_macro       {m.get('f1_macro'):.6f}")
print(f"  balanced_acc   {m.get('balanced_accuracy'):.6f}")
print(f"  roc_auc        {m.get('test_roc_auc'):.6f}")
print(f"  pr_ap          {m.get('test_pr_ap'):.6f}")
print(f"  log_loss       {m.get('test_log_loss')}")
print(f"  samples        {m.get('test_samples')}")

recall = m.get("class_recall") or {}
if recall:
    names = {"0": "ABBR", "1": "ENTY", "2": "DESC",
             "3": "HUM", "4": "LOC", "5": "NUM"}
    print("\n  per-class recall:")
    for key in sorted(recall):
        print(f"    {names.get(key, key):<6} {recall[key]:.4f}")
EOF

echo
echo "=== stop reason ==="
"$PY" - "$D" <<'EOF'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1]) / "stop_reason.json"
if not path.is_file():
    print("  none")
    raise SystemExit(0)
s = json.loads(path.read_text(encoding="utf-8"))
for key in ("reason", "completed_experiments", "successful_experiments",
            "failed_experiments", "elapsed_seconds", "llm_cost_rmb"):
    if key in s:
        print(f"  {key:<24} {s[key]}")
EOF
