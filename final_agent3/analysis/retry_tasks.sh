#!/bin/bash
# Re-run individual tasks of the LLM freeze.
#
# Used when a task failed for a reason that is now fixed. Re-running one task
# must not disturb the other nine: `freeze_all_tasks` merges its result into the
# existing record under its own key, and the workspace is recreated only for the
# task named here.
#
# The config is built fresh inside the job from `BENCH_TASKS`, so a corrected
# data shape takes effect without editing any file on the host.
set -u

AGENT=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent
HPC=/hpc2hdd/home/dsaa2012_065
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

if [ $# -eq 0 ]; then
  echo "usage: $0 TASK [TASK...]" >&2
  exit 2
fi

for task in "$@"; do
  job=$(/opt/slurm/bin/sbatch --parsable \
    --job-name="fa-llm-$task" \
    --partition=emergency_cpu \
    --nodes=1 \
    --cpus-per-task=8 \
    --time=04:00:00 \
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
