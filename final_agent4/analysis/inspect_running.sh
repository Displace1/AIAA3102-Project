#!/bin/bash
# Inspect the two running tasks: where they write, and how far they have got.
#
# Written as a script rather than an inline command because nested quoting
# through PowerShell mangled the previous attempt. It checks the run directory
# the agent creates (named after the task), lists its experiments, and shows the
# tail of the job log -- enough to tell "working" from "stuck".
A=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent
HPC=/hpc2hdd/home/dsaa2012_065

for task in qqp yelp_full; do
  echo "########## $task"

  base="$A/runs_llm_freeze/$task/runs"
  if [ -d "$base" ]; then
    latest=$(ls -dt "$base"/*/ 2>/dev/null | head -1)
    if [ -n "$latest" ]; then
      echo "  run dir : $(basename "$latest")"
      n=$(find "$latest/experiments" -maxdepth 1 -type d -name 'exp_*' 2>/dev/null | wc -l)
      echo "  experiments: $n"
      if [ -d "$latest/experiments" ]; then
        for d in "$latest/experiments"/exp_*; do
          [ -d "$d" ] || continue
          metrics=""
          if [ -f "$d/metrics.json" ]; then
            metrics="has metrics.json"
          else
            metrics="running"
          fi
          printf "    %-8s %s\n" "$(basename "$d")" "$metrics"
        done
      fi
    else
      echo "  no run directory yet"
    fi
  else
    echo "  no runs dir at $base"
  fi

  echo "  --- job log tail ---"
  log=$(ls -t "$HPC"/fa-llm-"$task"-*.out 2>/dev/null | head -1)
  if [ -n "$log" ]; then
    tail -5 "$log" | sed 's/^/    /'
  else
    echo "    no log found"
  fi
  echo
done
