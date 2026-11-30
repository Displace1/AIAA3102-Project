#!/bin/bash
# Submit all ten LLM-planner freezes, one Slurm job per task.
#
# Why one job per task rather than one job looping over ten
# --------------------------------------------------------
# 1. Wall clock. A single LLM task took ~59 minutes on task2. Ten in series is
#    most of a day; ten in parallel is the slowest one plus queueing.
# 2. Blast radius. A task that exhausts its budget, crashes, or hits a bad plan
#    leaves the other nine intact. One job looping would carry partial state
#    forward and make a per-task record ambiguous.
# 3. Re-runs. Re-running one task is `sbatch --task X`; re-running a loop means
#    either starting over or hand-editing a resume flag.
#
# The per-task budget (20 RMB in configs/model_pricing.json) is enforced inside
# each process against its own ledger, so the jobs cannot pool or overspend.
set -u

AGENT=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent
HPC=/hpc2hdd/home/dsaa2012_065
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

# Clear the previous record only when starting a full set, so a single-task
# re-run does not wipe the other nine results.
if [ "${1:-}" = "--fresh" ]; then
  rm -f "$AGENT/analysis/freeze_record_llm.json"
  echo "cleared freeze_record_llm.json"
fi

TASKS=$("$PY" - <<EOF
import sys
sys.path.insert(0, "$AGENT")
from analysis.freeze_all_tasks import all_task_names
print(" ".join(all_task_names()))
EOF
)

echo "tasks: $TASKS"
echo

for task in $TASKS; do
  job=$(/opt/slurm/bin/sbatch --parsable \
    --job-name="fa-llm-$task" \
    --partition=emergency_cpu \
    --nodes=1 \
    --cpus-per-task=8 \
    --time=03:00:00 \
    --output="$HPC/fa-llm-$task-%j.out" \
    --error="$HPC/fa-llm-$task-%j.err" \
    --wrap="cd $AGENT && \
      export HF_HOME=$HPC/try_4_cluster/hf HF_HUB_OFFLINE=1 \
        TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 \
        FINAL_AGENT_TASK_ROOT=$HPC/unc_full/try_1 \
        FINAL_AGENT_BENCH_ROOT=$HPC/unc_full/try_4/benchmarks && \
      export AIGC_API_KEY=\"\$(cat $HPC/final_agent_cluster/.aigc_api_key)\" && \
      $PY -u -m analysis.freeze_all_tasks --task $task")
  echo "  $task -> job $job"
done

echo
echo "watch with: /opt/slurm/bin/squeue -u \$USER"
echo "results accumulate in analysis/freeze_record_llm.json"
