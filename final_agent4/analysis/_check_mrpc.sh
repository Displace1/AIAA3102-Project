#!/bin/bash
# Why does mrpc report no tokens/cost in both versions?
HPC=/hpc2hdd/home/dsaa2012_065
BASE=$HPC/final_agent_cluster
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

for v in fa3 fa4; do
  echo "################ $v mrpc"
  rundirs=$(ls -d "$BASE/$v/runs_llm_freeze/mrpc/runs"/*/ 2>/dev/null | head -1)
  echo "run dir: $rundirs"
  echo "-- planner_decisions.jsonl line count:"
  wc -l "$rundirs/planner_decisions.jsonl" 2>/dev/null
  echo "-- budget_ledger.jsonl:"
  ls -l "$rundirs/budget_ledger.jsonl" 2>/dev/null || echo "   (no ledger)"
  echo "-- experiments:"
  ls -1 "$rundirs/experiments" 2>/dev/null
  echo "-- stop reason:"
  cat "$rundirs/stop_reason.json" 2>/dev/null | head -20
  echo
done

echo "################ comparison: how many planner calls did each task make?"
for v in fa3 fa4; do
  echo "-- $v"
  for d in "$BASE/$v/runs_llm_freeze"/*/runs/*/; do
    [ -d "$d" ] || continue
    task=$(echo "$d" | sed 's|.*/runs_llm_freeze/||; s|/runs/.*||')
    n=$(wc -l < "$d/planner_decisions.jsonl" 2>/dev/null || echo 0)
    ledger=0
    [ -f "$d/budget_ledger.jsonl" ] && ledger=$(wc -l < "$d/budget_ledger.jsonl")
    printf "   %-15s planner_lines=%-4s ledger_lines=%s\n" "$task" "$n" "$ledger"
  done
done
