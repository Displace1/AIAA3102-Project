#!/bin/bash
# Inspect the cifar10 split: manifest, per-class counts, and image sizes.
#
# The reported 0.882 needs explaining. A small CNN trained from scratch on CPU
# in about an hour does not reach that on CIFAR-10, so either the split is much
# easier than full CIFAR-10 (fewer classes, fewer rows, downsampled images) or
# something leaks. The manifest is the first thing to read.
B=/hpc2hdd/home/dsaa2012_065/unc_full/try_4/benchmarks/cifar10

echo "=== manifest ==="
cat "$B/split_manifest.json" 2>/dev/null || echo "  (none)"

echo
echo "=== class counts ==="
for split in train validation test; do
  echo "  $split:"
  if [ -d "$B/data/$split" ]; then
    for d in "$B/data/$split"/*/; do
      [ -d "$d" ] || continue
      printf "    %-12s %s\n" "$(basename "$d")" "$(find "$d" -type f | wc -l)"
    done
  else
    echo "    missing"
  fi
done

echo
echo "=== image size sample ==="
first=$(find "$B/data/train" -type f \( -name '*.png' -o -name '*.jpg' \) 2>/dev/null | head -1)
if [ -n "$first" ]; then
  echo "  $first"
  P=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/try4-embed/bin/python
  "$P" - "$first" <<'EOF'
import sys
from PIL import Image
im = Image.open(sys.argv[1])
print(f"  size={im.size} mode={im.mode}")
EOF
fi

echo
echo "=== overlap check: identical filenames in train and test ==="
if [ -d "$B/data/train" ] && [ -d "$B/data/test" ]; then
  find "$B/data/train" -type f -printf '%f\n' 2>/dev/null | sort > /tmp/tr.$$
  find "$B/data/test" -type f -printf '%f\n' 2>/dev/null | sort > /tmp/te.$$
  n=$(comm -12 /tmp/tr.$$ /tmp/te.$$ | wc -l)
  echo "  shared filenames: $n"
  rm -f /tmp/tr.$$ /tmp/te.$$
fi
