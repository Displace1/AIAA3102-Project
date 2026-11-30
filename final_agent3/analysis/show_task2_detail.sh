#!/bin/bash
# Task2 experiment detail, including the feature width of each embedding run.
#
# The width is the direct evidence for which pair form ran: [A-B] contributes
# one encoder-width per pair, [A, A-B] contributes two, [A, A-B, A*B] three.
# Reading the score alone cannot tell a representation change from a
# hyper-parameter one, so both are printed together.
A=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

D=$(ls -dt "$A"/runs_llm_freeze/task2/runs/*/ 2>/dev/null | head -1)
echo "run: $(basename "$D")"
echo

"$PY" - "$D" <<'EOF'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
print(f"{'exp':<8}{'val_acc':>9}{'f1':>9}{'bal':>9}{'total':>8}{'emb':>7} "
      f"{'x_dim':>6}  adapter / form")
for directory in sorted((run / "experiments").glob("exp_*")):
    metrics_path = directory / "metrics.json"
    plan_path = directory / "plan.json"
    if not metrics_path.is_file():
        print(f"{directory.name:<8}{'—':>9}  (no metrics)")
        continue
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    adapter = ""
    form = ""
    if plan_path.is_file():
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        adapter = plan.get("adapter_name") or ""
        form = (plan.get("hyperparameters") or {}).get("pair_form") or ""

    total = metrics.get("feature_count")
    dimension = metrics.get("embedding_dim")
    lexical = metrics.get("lexical_blocks") or {}
    lexical_width = (lexical.get("word") or 0) + (lexical.get("char") or 0)
    embedding_width = (total - lexical_width) if total else None
    multiple = (f"{embedding_width / dimension:.0f}" if embedding_width and dimension
                else "—")

    accuracy = metrics.get("validation_accuracy")
    f1 = metrics.get("f1_macro")
    balanced = metrics.get("balanced_accuracy")
    print(f"{directory.name:<8}{accuracy:>9.4f}"
          f"{(f'{f1:.4f}' if isinstance(f1, float) else '—'):>9}"
          f"{(f'{balanced:.4f}' if isinstance(balanced, float) else '—'):>9}"
          f"{str(total or '—'):>8}{str(embedding_width or '—'):>7}"
          f"{multiple:>6}  {adapter} {form}")
EOF

echo
echo "--- selected and final test ---"
cat "$D/solution_lock.json" 2>/dev/null | "$PY" -c "
import json, sys
lock = json.load(sys.stdin)
print(f\"  selected {lock.get('selected_experiment')} ({lock.get('selected_model')})\")
print(f\"  validation {lock.get('validation_accuracy')}\")
"
"$PY" - "$D/final/test_metrics.json" <<'EOF'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
if not path.is_file():
    print("  no final test metrics")
    raise SystemExit(0)
m = json.loads(path.read_text(encoding="utf-8"))
ci = m.get("test_accuracy_ci") or {}
print(f"  TEST accuracy {m.get('test_accuracy')} "
      f"CI [{ci.get('ci_low', 0):.4f}, {ci.get('ci_high', 0):.4f}]")
print(f"  macro_f1 {m.get('f1_macro')}  pr_ap {m.get('test_pr_ap')}  "
      f"roc_auc {m.get('test_roc_auc')}")
EOF
