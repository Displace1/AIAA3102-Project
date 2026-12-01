#!/bin/bash
# One-screen status of the eight-task benchmark sweep.
#
# Shows what is still queued or running, plus the RESULT line of every task that
# has already written one. The RESULT line carries the test score, the token
# count and the cost, so this single view answers both "how did it do" and "is
# anything stuck".
HPC=/hpc2hdd/home/dsaa2012_065
A=$HPC/final_agent_cluster/final_agent
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

echo "=== queue ==="
/opt/slurm/bin/squeue -u "$USER" 2>&1 | head -10

echo
echo "=== results written so far ==="
for task in 20news_4class ag_news cifar10 credit_card mrpc qqp sms_spam yelp_full; do
  line=$(grep -h "RESULT $task" "$HPC"/fa-llm-"$task"-14234*.out 2>/dev/null | tail -1)
  if [ -n "$line" ]; then
    echo "  $line"
  else
    echo "  $task: still running"
  fi
done

echo
echo "=== experiments completed per task ==="
for task in 20news_4class ag_news cifar10 credit_card mrpc qqp sms_spam yelp_full; do
  dir=$(ls -dt "$A"/runs_llm_freeze/"$task"/runs/*/ 2>/dev/null | head -1)
  if [ -z "$dir" ]; then
    echo "  $task: no run directory"
    continue
  fi
  total=$(find "$dir"experiments -maxdepth 1 -type d -name 'exp_*' 2>/dev/null | wc -l)
  done_count=$(find "$dir"experiments -maxdepth 2 -name 'metrics.json' 2>/dev/null | wc -l)
  final="no"
  [ -f "$dir/final/test_metrics.json" ] && final="yes"
  echo "  $task: $done_count/$total experiments have metrics, final_eval=$final"
done
