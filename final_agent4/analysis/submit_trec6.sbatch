#!/bin/bash
#SBATCH --job-name=fa-trec6
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=/hpc2hdd/home/dsaa2012_065/fa-trec6-%j.out
#SBATCH --error=/hpc2hdd/home/dsaa2012_065/fa-trec6-%j.err

# Run the agent on TREC-6, a task it has never seen.
#
# This is the generalisation check: nothing in superagent/ or adapters/ mentions
# TREC, so a working run shows the agent routes and selects on data properties
# (six classes, 1.6% minority, short questions) rather than on recognising a
# known dataset. The config is generated from the task's own manifest, which is
# the same information an unseen task would supply.
set -u

AGENT=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent
DATA=/hpc2hdd/home/dsaa2012_065/unc_full/trec6
WORK=$AGENT/runs_trec6

cd "$AGENT" || exit 1

export HF_HOME=/hpc2hdd/home/dsaa2012_065/try_4_cluster/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8
export AIGC_API_KEY="$(cat /hpc2hdd/home/dsaa2012_065/final_agent_cluster/.aigc_api_key)"

PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

echo "=== host $(hostname), $(nproc) cpus ==="
echo "=== code fingerprint ==="
"$PY" analysis/code_fingerprint.py .

echo
echo "=== data checksums ==="
"$PY" analysis/verify_dataset_checksums.py "$DATA"

echo
echo "=== building config from the task manifest ==="
mkdir -p "$WORK"
"$PY" analysis/make_trec6_config.py --data-root "$DATA" \
    --out "$WORK/task_config.json"

echo
echo "=== agent ==="
"$PY" -u main.py --config "$WORK/task_config.json" --runs-dir "$WORK/runs"
agent_status=$?
echo "AGENT EXIT $agent_status"

if [ "$agent_status" -ne 0 ]; then
  exit "$agent_status"
fi

RUN=$(ls -dt "$WORK"/runs/*/ 2>/dev/null | head -1)
echo
echo "=== final evaluation on $RUN ==="
"$PY" -u main.py --config "$WORK/task_config.json" --final-evaluate-run "$RUN"

echo
echo "=== result ==="
"$PY" - "$RUN" <<'EOF'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
metrics_path = run / "final" / "test_metrics.json"
if not metrics_path.is_file():
    print("no test metrics")
    raise SystemExit(1)
m = json.loads(metrics_path.read_text(encoding="utf-8"))
ci = m.get("test_accuracy_ci") or {}
print(f"  test_accuracy   {m.get('test_accuracy'):.6f} "
      f"CI [{ci.get('ci_low', 0):.4f}, {ci.get('ci_high', 0):.4f}]")
print(f"  f1_macro        {m.get('f1_macro'):.6f}")
print(f"  balanced_acc    {m.get('balanced_accuracy'):.6f}")
print(f"  roc_auc         {m.get('test_roc_auc'):.6f}")

ledger = run / "budget_ledger.jsonl"
if ledger.is_file():
    rows = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    tin = sum(int(r.get("input_tokens") or 0) for r in rows)
    tout = sum(int(r.get("output_tokens") or 0) for r in rows)
    cost = sum(float(r.get("total_cost_rmb") or 0) for r in rows)
    print(f"  llm_calls       {len(rows)}")
    print(f"  tokens          {tin + tout:,} (in {tin:,} / out {tout:,})")
    print(f"  cost_rmb        {cost:.6f}")
EOF
