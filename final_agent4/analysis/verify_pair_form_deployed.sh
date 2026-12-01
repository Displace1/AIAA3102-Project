#!/bin/bash
# Prove the deployed code builds the new pair features before spending hours on it.
#
# The whole reason for this re-run is that the adapter used to return [A-B]
# alone; if the deployed copy still did, every job submitted now would repeat
# the same failure and the logs would look identical. So check the shape
# directly, on this host, with the interpreter the jobs use.
A=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

cd "$A" || exit 1

"$PY" - <<'EOF'
import numpy as np
from adapters.text_embedding_logistic import (
    DEFAULT_PAIR_FORM, PAIR_FORMS, pair_features)

a = np.array([[1.0, 0.0, 0.0, 0.0]])
b = np.array([[0.0, 1.0, 0.0, 0.0]])

print("PAIR_FORMS         :", PAIR_FORMS)
print("DEFAULT_PAIR_FORM  :", DEFAULT_PAIR_FORM)

default = pair_features(a, b)
diff = pair_features(a, b, form="diff")
print("default shape      :", default.shape, "->", default[0])
print("diff    shape      :", diff.shape, "->", diff[0])

assert DEFAULT_PAIR_FORM == "a_and_diff", "default is not a_and_diff"
assert default.shape == (1, 8), f"default width {default.shape} != (1, 8)"
assert diff.shape == (1, 4), f"diff width {diff.shape} != (1, 4)"
np.testing.assert_allclose(default[0], [1, 0, 0, 0, 1, -1, 0, 0])
print("\nOK: default keeps A alongside A-B")
EOF

echo
echo "=== what the registry now plans for a text_pair task ==="
"$PY" - <<'EOF'
from superagent.experiment_registry import ExperimentRegistry

plans = ExperimentRegistry(random_seed=42).default_plans_for(
    {"modality": "text_pair"})
for plan in plans:
    form = (plan.hyperparameters or {}).get("pair_form")
    print(f"  {plan.experiment_id}  {plan.adapter_name:<34} pair_form={form}")
EOF
