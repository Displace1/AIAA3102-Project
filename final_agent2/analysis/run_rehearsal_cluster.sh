#!/bin/bash
# Rehearse the full unseen-task delivery chain on the cluster.
#
# What "unseen task" means operationally: a config whose TEST split has no
# labels. The chain is agent -> lock -> export -> predict, and all four steps
# must work without a human editing anything in between. The rehearsal builds
# exactly that shape from the released datasets by stripping the label column.
#
# This is the check that matters for deployment: it exercises the same code
# paths a real submission would, on the same machine, with the same offline
# encoder cache and the same thread limits.
set -u

cd /hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent || exit 1

export HF_HOME=/hpc2hdd/home/dsaa2012_065/try_4_cluster/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=12
export SUPERAGENT_ENCODER_THREADS=12
export FINAL_AGENT_TASK_ROOT=/hpc2hdd/home/dsaa2012_065/unc_full/try_1
export PYTHONPATH=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent

PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

echo "=== host $(hostname), $(nproc) cpus ==="
echo "=== task root $FINAL_AGENT_TASK_ROOT ==="

"$PY" -u scripts/rehearse_unseen_flow.py
status=$?
echo "REHEARSAL EXIT $status"
exit $status
