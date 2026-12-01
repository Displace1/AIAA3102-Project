#!/bin/bash
# Detailed dump of both frozen sweeps, for cross-version comparison.
HPC=/hpc2hdd/home/dsaa2012_065
BASE=$HPC/final_agent_cluster
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

for v in fa3 fa4; do
  echo "################ $v"
  "$PY" - "$BASE/$v/analysis/freeze_record_llm.json" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("frozen_at:", d.get("frozen_at"), "fingerprint:", (d.get("code_sha256") or "")[:16])
tasks = d.get("tasks") or {}
total_cost = 0.0
total_tokens = 0
for k in sorted(tasks):
    v = tasks[k]
    t = v.get("test") or {}
    s = v.get("stop") or {}
    tok = v.get("tokens") or {}
    ex = (v.get("config") or {}).get("execution") or {}
    acc = t.get("accuracy")
    ci = t.get("ci") or {}
    f1 = t.get("f1_macro")
    cost = tok.get("cost_rmb") or 0
    total_cost += float(cost)
    total_tokens += int(tok.get("total_tokens") or 0)
    print("%-15s test_acc=%-9s f1=%-9s exp=%-3s/%-3s stop=%-32s tok=%-8s rmb=%-8s" % (
        k,
        ("%.4f" % acc) if isinstance(acc, (int, float)) else "-",
        ("%.4f" % f1) if isinstance(f1, (int, float)) else "-",
        s.get("completed_experiments") or "-", ex.get("max_experiments") or "-",
        s.get("reason") or "-",
        tok.get("total_tokens") or "-",
        cost))
print("TOTAL tokens=%d cost=%.4f RMB" % (total_tokens, total_cost))
PYEOF
  echo
done
