#!/bin/bash
# Why does the deployed test suite fail where the local one passes?
#
# Most failures point at benchmark fixtures that were never shipped (they are
# research scratch data, not submission contents). That is expected. But four
# failures are in the agent itself -- controller loop, controller resume,
# refit defaults, task config -- and those would be real deployment bugs.
#
# This prints the traceback of exactly those four, so the cause can be read
# rather than guessed.
cd /hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent || exit 1

export HF_HOME=/hpc2hdd/home/dsaa2012_065/try_4_cluster/hf
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8

PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

for spec in \
  "test_controller_autonomous_loop.ControllerAutonomousLoopTests.test_controller_feedback_loop" \
  "test_controller_resume.ControllerResumeTests.test_controller_resumes_incomplete_experiment_without_rerunning_done" \
  "test_final_refit.FlagDefaultTest.test_task_config_defaults_to_false" \
  "test_task_config.TaskConfigTests.test_loads_task1_execution_settings"
do
  echo "################ $spec"
  "$PY" -m unittest "tests.$spec" 2>&1 | tail -25
done
