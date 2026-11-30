#!/bin/bash
# One-command proof that the deployed copy is runnable.
#
# Runs the three checks that actually gate a submission, in the order a reader
# should care about them:
#
#   1. deployment_check   can this host run the agent at all
#   2. test suite         does the code behave as specified here
#   3. rehearsal          can it deliver predictions when test has no labels
#
# The rehearsal is last because it is the slowest (it trains real models), and
# because it is the one that answers the question the Unseen Task actually asks.
cd /hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent || exit 1

export HF_HOME=/hpc2hdd/home/dsaa2012_065/try_4_cluster/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8
export FINAL_AGENT_TASK_ROOT=/hpc2hdd/home/dsaa2012_065/unc_full/try_1

PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python
overall=0

echo "############ 1/3 deployment_check"
"$PY" -u analysis/deployment_check.py 2>&1 | tail -9
[ "${PIPESTATUS[0]}" -eq 0 ] || overall=1

echo
echo "############ 2/3 test suite"
"$PY" -m unittest discover -s tests -q > /tmp/fa_t.$$.log 2>&1
grep -E '^(OK|FAILED|Ran )' /tmp/fa_t.$$.log
grep -E '^(ERROR|FAIL):' /tmp/fa_t.$$.log | head -5
tail -1 /tmp/fa_t.$$.log | grep -q '^OK' || overall=1
rm -f /tmp/fa_t.$$.log

echo
echo "############ 3/3 unseen rehearsal"
"$PY" -u scripts/rehearse_unseen_flow.py 2>&1 | tail -8
[ "${PIPESTATUS[0]}" -eq 0 ] || overall=1

echo
echo "############ VERDICT"
if [ "$overall" -eq 0 ]; then
  echo "ALL THREE PASSED - deployment is runnable"
else
  echo "AT LEAST ONE CHECK FAILED"
fi
exit $overall
