#!/bin/bash
# Dump the fields of every cluster task2 experiment that identify its inputs.
# Written to a single JSON object so the local reconciliation can read the
# cluster numbers without needing the machine.
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python
R=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent/runs_frozen_cluster/task2/runs
"$PY" - "$R" <<'EOF'
import glob
import json
import os
import sys

out = {}
for path in sorted(glob.glob(os.path.join(sys.argv[1], "*", "experiments",
                                          "exp_*", "metrics.json"))):
    record = json.load(open(path, encoding="utf-8"))
    out[os.path.basename(os.path.dirname(path))] = record
print(json.dumps(out, indent=1))
EOF
