"""What is actually in a benchmark task? Labels, distribution, text shape.

Written after reporting yelp_full's nature from memory rather than from the
data. The manifest gives the counts, but the label values and what a row looks
like are what make a result interpretable: "0.567 on 5 classes" means something
different if the classes are balanced than if one holds 40% of the rows.
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

base = Path(sys.argv[1])
data = base / "data"

manifest_path = base / "split_manifest.json"
if manifest_path.is_file():
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print("manifest:")
    for key in ("task", "format", "text_columns", "target_column",
                "n_rows", "n_classes", "minority_rate", "split_sizes",
                "source", "downsample_method"):
        if key in manifest:
            print(f"  {key:<18} {manifest[key]}")
    print()

if not data.is_dir():
    raise SystemExit(f"no data directory at {data}")

with (data / "train.csv").open("r", encoding="utf-8-sig", newline="") as fh:
    reader = csv.DictReader(fh)
    columns = reader.fieldnames
    rows = list(reader)

print(f"columns: {columns}")
print(f"train rows: {len(rows)}")

label_column = "label" if "label" in columns else columns[-1]
counts = collections.Counter(row[label_column] for row in rows)
total = sum(counts.values())
print(f"\nlabel distribution in train ({len(counts)} distinct):")
for label, count in sorted(counts.items()):
    print(f"  {label!r:<10} {count:>7}  {100 * count / total:5.2f}%")

print("\nbaseline accuracies for reference:")
majority = max(counts.values()) / total
print(f"  majority class          {majority:.4f}")
print(f"  uniform random (1/k)    {1 / len(counts):.4f}")

text_column = (manifest.get("text_columns") or [columns[0]])[0]
print(f"\nfirst row's `{text_column}` (600 chars):")
print(f"  {rows[0][text_column][:600]!r}")
lengths = [len(row[text_column]) for row in rows]
lengths.sort()
print(f"\ntext length: min {lengths[0]}, "
      f"median {lengths[len(lengths) // 2]}, max {lengths[-1]}")
