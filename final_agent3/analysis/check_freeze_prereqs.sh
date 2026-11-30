#!/bin/bash
# Is everything the 10-task freeze needs actually present on the cluster?
#
# Three things have to exist and they live in different places:
#   1. the two released tasks under TASK_ROOT
#   2. the eight development benchmark splits (research data, kept in try_4)
#   3. the API key, without which planner_mode=llm cannot start at all
#
# Run this before submitting anything that costs an hour per task.
PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python

echo "=== released tasks ==="
T=/hpc2hdd/home/dsaa2012_065/unc_full/try_1
for d in Released_Task1-In_Vehicle_Coupon_Recommendation \
         Released_Task2-Headlines_CTR; do
  if [ -d "$T/$d" ]; then
    echo "  OK   $d"
    ls "$T/$d" | head -4 | sed 's/^/         /'
  else
    echo "  MISS $d"
  fi
done

echo
echo "=== development benchmarks (search widely) ==="
for root in "$HOME/unc_full" "$HOME" "$HOME/try_4_cluster" \
            /hpc2hdd/home/dsaa2012_065; do
  [ -d "$root" ] || continue
  found=$(find "$root" -maxdepth 4 -type d -name benchmarks 2>/dev/null | head -3)
  [ -n "$found" ] && echo "  found under $root:" && echo "$found" | sed 's/^/    /'
done

echo
echo "=== benchmark contents if found ==="
B=$(find "$HOME" -maxdepth 5 -type d -name benchmarks 2>/dev/null | head -1)
if [ -n "$B" ]; then
  echo "  $B"
  for t in sms_spam ag_news qqp mrpc yelp_full 20news_4class credit_card cifar10; do
    if [ -d "$B/$t" ]; then
      n=$(find "$B/$t" -name '*.csv' 2>/dev/null | wc -l)
      echo "    OK   $t ($n csv files)"
    else
      echo "    MISS $t"
    fi
  done
else
  echo "  NO benchmarks directory found under \$HOME (maxdepth 5)"
fi

echo
echo "=== API key present? (existence only, never printed) ==="
for f in "$HOME/.aigc_api_key" "$HOME/api_key.txt" \
         /hpc2hdd/home/dsaa2012_065/final_agent_cluster/api_key.txt; do
  if [ -f "$f" ]; then echo "  OK   $f"; fi
done
if [ -n "${AIGC_API_KEY:-}" ]; then echo "  OK   AIGC_API_KEY set in env"; fi
if [ -z "${AIGC_API_KEY:-}" ] && [ ! -f "$HOME/.aigc_api_key" ]; then
  echo "  NOTE no key found; planner_mode=llm will refuse to start"
fi

echo
echo "=== llm config ==="
C=/hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent/configs/llm.json
[ -f "$C" ] && "$PY" -c "
import json,sys
d=json.load(open(sys.argv[1]))
print('  model     ', d.get('model'))
print('  base_url  ', d.get('base_url'))
print('  budget_rmb', d.get('budget_rmb') or d.get('hard_limit_rmb'))
" "$C" || echo "  missing $C"
