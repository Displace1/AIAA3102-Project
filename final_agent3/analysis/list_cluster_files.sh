#!/bin/bash
# List the files actually shipped to the cluster, so the local tree can be
# compared against it. A missing `scripts/` directory is not cosmetic: the
# verification scripts a grader might run live there.
cd /hpc2hdd/home/dsaa2012_065/final_agent_cluster/final_agent || exit 1
find . -type f \
  \( -name '*.py' -o -name '*.json' -o -name '*.txt' -o -name '*.md' \) \
  -not -path './runs*' -not -path '*__pycache__*' \
  | sed 's|^\./||' | sort
