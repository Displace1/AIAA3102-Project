#!/bin/bash
# Submit freeze jobs for the tasks named on the command line.
#
# Writes nothing outside its own checkout. Two agent versions are frozen side by
# side, so everything that could collide is derived from where this script lives
# rather than hard-coded:
#
#   AGENT       the parent of this script's directory
#   job name    prefixed with that directory's name
#   log files   likewise
#
# That way fa3's jobs and fa4's jobs cannot overwrite each other's logs, records
# or run directories, and either version can be submitted without editing a path.
set -u

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
AGENT=$(dirname "$SCRIPT_DIR")
VERSION=$(basename "$AGENT")
HPC=/hpc2hdd/home/dsaa2012_065
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

if [ $# -eq 0 ]; then
  echo "usage: $0 TASK [TASK...]" >&2
  exit 2
fi

echo "checkout : $AGENT"
echo "version  : $VERSION"
echo

# The Slurm time limit must be derived from each task's own wall-clock budget,
# not fixed. agent3 gives the two released tasks 300 minutes while the rest get
# 150, and the final evaluation runs after the autonomous loop. A fixed 4h limit
# is fine for the 150-minute tasks and silently truncates a 300-minute one, which
# would end that task mid-search and make its "frozen" number mean something else.
# Ask the config builder for the cap and add the evaluation tail.
limit_for() {
  "$PY" - "$1" <<'PYEOF'
import sys, tempfile
from pathlib import Path
sys.path.insert(0, ".")
from analysis import freeze_all_tasks as f
name = sys.argv[1]
with tempfile.TemporaryDirectory() as w:
    work = Path(w) / name
    work.mkdir()
    _, config = f.build_config(name, work)
minutes = config["execution"]["max_runtime_minutes"]
# 60 minutes of headroom: the test export, encoder load and process teardown
# all happen after the loop's own clock stops.
print(minutes + 60)
PYEOF
}

for task in "$@"; do
  minutes=$(limit_for "$task")
  if [ -z "$minutes" ] || [ "$minutes" -lt 30 ]; then
    echo "  $task: could not determine time limit" >&2
    exit 1
  fi
  hh=$(printf "%02d" $((minutes / 60)))
  mm=$(printf "%02d" $((minutes % 60)))
  job=$(/opt/slurm/bin/sbatch --parsable \
    --job-name="$VERSION-$task" \
    --partition=emergency_cpu \
    --nodes=1 \
    --cpus-per-task=8 \
    --time="${hh}:${mm}:00" \
    --output="$HPC/$VERSION-$task-%j.out" \
    --error="$HPC/$VERSION-$task-%j.err" \
    --wrap="cd $AGENT && \
      export HF_HOME=$HPC/try_4_cluster/hf HF_HUB_OFFLINE=1 \
        TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 \
        FINAL_AGENT_TASK_ROOT=$HPC/unc_full/try_1 \
        FINAL_AGENT_BENCH_ROOT=$HPC/unc_full/try_4/benchmarks \
        FINAL_AGENT_EXTRA_ROOT=$HPC/unc_full/trec6 && \
      export AIGC_API_KEY=\"\$(cat $HPC/final_agent_cluster/.aigc_api_key)\" && \
      $PY -u -m analysis.freeze_all_tasks --task $task")
  echo "  $task -> job $job (limit ${hh}:${mm})"
done
