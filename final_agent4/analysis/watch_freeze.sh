#!/bin/bash
# Progress view for the two frozen sweeps. Safe to run at any time: reads only.
HPC=/hpc2hdd/home/dsaa2012_065
BASE=$HPC/final_agent_cluster
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

echo "=== running / pending"
/opt/slurm/bin/squeue -u dsaa2012_065 -o '%10i %18j %10T %10M %R' | grep -E 'fa3-|fa4-|JOBID' | sort -k2

for v in fa3 fa4; do
  echo
  echo "=== $v results so far"
  rec="$BASE/$v/analysis/freeze_record_llm.json"
  if [ -f "$rec" ]; then
    "$PY" - "$rec" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
print("  set fingerprint:", (d.get("code_sha256") or "")[:16],
      "frozen_at:", d.get("frozen_at"))
n_done = 0
for k, v in sorted((d.get("tasks") or {}).items()):
    t = v.get("test") or {}
    s = v.get("stop") or {}
    acc = t.get("accuracy")
    shown = "%.4f" % acc if isinstance(acc, (int, float)) else "-"
    ok = "OK " if v.get("completed") else ".. "
    if v.get("completed"):
        n_done += 1
    print("  %s%-15s test=%-8s exp=%-3s %s" % (
        ok, k, shown, s.get("completed_experiments") or "-",
        s.get("reason") or "-"))
print("  completed: %d" % n_done)
PYEOF
  else
    echo "  (no record yet)"
  fi
  echo "  jobs still active: $(/opt/slurm/bin/squeue -u dsaa2012_065 -h -n "$v-" | wc -l)"
done

echo
echo "=== failures"
ls -1 $HPC/fa3-*.err $HPC/fa4-*.err 2>/dev/null | while read f; do
  [ -s "$f" ] && echo "  NONEMPTY: $f ($(wc -c < "$f") bytes)"
done
echo "  (only non-empty error logs are listed)"
