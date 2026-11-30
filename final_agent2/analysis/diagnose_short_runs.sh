#!/bin/bash
# Why did some benchmark runs stop after a single LLM call?
#
# Three tasks reported `maximum_runtime_reached` with one call each, which is
# implausible: one call is the first plan, and there should be several rounds
# before the wall clock runs out. Either the run spent its budget on a very slow
# experiment, or the time limit is being consumed by something other than
# experiments. This prints the evidence needed to tell which.
HPC=/hpc2hdd/home/dsaa2012_065
AGENT=$HPC/final_agent_cluster/final_agent
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

for task in ag_news yelp_full 20news_4class; do
  echo "############################## $task"
  out=$(ls -t $HPC/fa-llm-$task-*.out 2>/dev/null | head -1)
  echo "  log: $out"
  grep -E '^\[|RESULT|exit ' "$out" 2>/dev/null | tail -6 | sed 's/^/    /'
done

echo
echo "############################## stop reasons and timings"
"$PY" - "$AGENT/analysis/freeze_record_llm.json" <<'EOF'
import json
import sys

record = json.load(open(sys.argv[1], encoding="utf-8"))
for name in sorted(record.get("tasks") or {}):
    entry = record["tasks"][name]
    stop = entry.get("stop") or {}
    print(f"  {name:<16} stop={stop.get('reason')} "
          f"experiments={stop.get('completed_experiments')} "
          f"elapsed={stop.get('elapsed_seconds')} "
          f"agent={entry.get('agent_seconds')} "
          f"test_seconds={entry.get('test_seconds')}")
EOF

echo
echo "############################## experiment count per task"
for task in ag_news yelp_full 20news_4class; do
  d=$(ls -dt $AGENT/runs_llm_freeze/$task/runs/*/ 2>/dev/null | head -1)
  if [ -n "$d" ]; then
    n=$(ls -d "$d"experiments/exp_* 2>/dev/null | wc -l)
    echo "  $task: $n experiment dir(s) in $(basename "$d")"
    ls "$d"experiments 2>/dev/null | sed 's/^/      /'
  fi
done
