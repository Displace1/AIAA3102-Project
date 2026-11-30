#!/bin/bash
# Print the input-identifying fields of every task2 experiment on the cluster.
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python
R=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent/runs_frozen_cluster/task2/runs
for d in "$R"/*/experiments/exp_00*; do
  "$PY" "$HOME/fa_probe.py" "$d/metrics.json"
done
