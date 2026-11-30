#!/bin/bash
# Does the cluster run describe the same task config as the local run?
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python
BASE=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent/runs_frozen_cluster
for t in task1 task2; do
  for m in "$BASE/$t/runs"/*/run_manifest.json; do
    "$PY" - "$m" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
print(m["run_id"], m["config_sha256"], m.get("python_version"))
EOF
  done
  echo "  config file sha:"
  "$PY" - "$BASE/$t/task_config.json" <<'EOF'
import hashlib, sys
print("   ", hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())
EOF
done
