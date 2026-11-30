#!/bin/bash
#SBATCH --job-name=fa-llm-smoke
#SBATCH --partition=emergency_cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:30:00
#SBATCH --output=/hpc2hdd/home/dsaa2012_065/fa-llm-smoke-%j.out
#SBATCH --error=/hpc2hdd/home/dsaa2012_065/fa-llm-smoke-%j.err

# One task, end to end, before committing ten.
#
# sms_spam is the smallest benchmark: if the LLM path, the token ledger or the
# final-evaluation step is broken, this finds it in ~10 minutes instead of
# paying for it ten times in parallel.
AGENT=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent
cd "$AGENT" || exit 1

export HF_HOME=/hpc2hdd/home/dsaa2012_065/try_4_cluster/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8
export FINAL_AGENT_TASK_ROOT=/hpc2hdd/home/dsaa2012_065/unc_full/try_1
export FINAL_AGENT_BENCH_ROOT=/hpc2hdd/home/dsaa2012_065/unc_full/try_4/benchmarks
export AIGC_API_KEY="$(cat /hpc2hdd/home/dsaa2012_065/final_agent_cluster/.aigc_api_key)"

PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

echo "=== host $(hostname), $(nproc) cpus ==="
echo "=== planner will use the real API; per-task budget is 20 RMB ==="

"$PY" -u -m analysis.freeze_all_tasks --task sms_spam
status=$?
echo "SMOKE EXIT $status"

echo
echo "=== what the record now holds ==="
"$PY" - <<'EOF'
import json, pathlib
p = pathlib.Path("analysis/freeze_record_llm.json")
if not p.is_file():
    print("no record written")
    raise SystemExit(0)
d = json.loads(p.read_text(encoding="utf-8"))
for name, entry in d.get("tasks", {}).items():
    t = entry.get("tokens") or {}
    test = (entry.get("test") or {}).get("accuracy")
    print(f"  {name}: test={test} "
          f"tokens={t.get('total_tokens')} "
          f"(in={t.get('input_tokens')} out={t.get('output_tokens')}) "
          f"calls={t.get('llm_calls')} cost={t.get('cost_rmb')} RMB "
          f"stop={(entry.get('stop') or {}).get('reason')}")
EOF
exit $status
