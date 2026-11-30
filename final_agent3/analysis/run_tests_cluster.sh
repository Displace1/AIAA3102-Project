#!/bin/bash
# Run the deployed test suite and print only the summary.
#
# The controller prints its own progress lines, so the tail of the output is
# not the verdict. Filtering for the unittest summary is what makes this
# script's result readable in one line.
cd /hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent || exit 1

export HF_HOME=/hpc2hdd/home/dsaa2012_065/try_4_cluster/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8

PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

"$PY" -m unittest discover -s tests -q > /tmp/fa_tests_$$.log 2>&1
status=$?

echo "--- summary ---"
grep -E '^(OK|FAILED|Ran )' /tmp/fa_tests_$$.log
echo "--- failures ---"
grep -E '^(ERROR|FAIL):' /tmp/fa_tests_$$.log || echo "none"
echo "EXIT $status"
rm -f /tmp/fa_tests_$$.log
