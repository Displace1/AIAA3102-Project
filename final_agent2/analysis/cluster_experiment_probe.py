#!/usr/bin/env python3
"""Print the parts of each task2 experiment's metrics that identify its input.

If the two machines fed LogisticRegression the same matrix, the embedding cache
keys and the row counts must agree. If they agree but validation accuracy does
not, the difference is in the solver (version, BLAS, convergence), not in the
data or the model weights. That distinction is the whole question here.
"""
import glob
import json
import sys

pattern = sys.argv[1]
for path in sorted(glob.glob(pattern)):
    record = json.loads(open(path, encoding="utf-8").read())
    cache = record.get("embedding_cache") or {}
    keys = []
    for split in ("train", "validation"):
        for column in (cache.get(split) or {}).get("columns", []):
            keys.append(column.get("key"))
    print(json.dumps({
        "exp": path.split("exp_")[-1].split("/")[0].split("\\")[0],
        "val": record.get("validation_accuracy"),
        "train": record.get("train_accuracy"),
        "features": record.get("feature_count"),
        "dim": record.get("embedding_dim"),
        "gap": record.get("generalization_gap"),
        "threshold": (record.get("decision_rule") or {}).get("threshold"),
        "keys": keys,
    }))
