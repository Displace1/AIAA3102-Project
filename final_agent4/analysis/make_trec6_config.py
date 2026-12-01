"""Build a task config for TREC-6 from its manifest, without touching code.

The point of this task is that the agent has never seen it: nothing in the
codebase mentions TREC, so a working run demonstrates the agent routes and
selects on data properties rather than on recognising a known dataset. The
config is therefore written from the manifest's declared columns and metric
alone -- the same information an unseen task would supply.

Metric is macro_f1 rather than accuracy because the classes are extremely
unbalanced: ABBR holds 1.6% of rows, so a model that never predicts ABBR still
scores about 0.84 accuracy while scoring near zero on macro-F1. Reporting
accuracy here would hide total failure on the rare class.

    python -m analysis.make_trec6_config --data-root D:/nya/AIAA3102/trec6 \
        --out runs_trec6/task_config.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", default="runs_trec6/task_config.json")
    parser.add_argument("--metric", default="macro_f1")
    parser.add_argument("--max-experiments", type=int, default=12)
    parser.add_argument("--max-minutes", type=int, default=150)
    arguments = parser.parse_args()

    root = Path(arguments.data_root).resolve()
    manifest_path = root / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    data = root / "data"
    for split in ("train", "val", "test"):
        candidate = data / f"{split}.csv"
        if not candidate.is_file():
            raise SystemExit(f"missing split: {candidate}")

    config = {
        "run_type": "development_run",
        "task": {"name": "trec6", "metric": arguments.metric},
        "data": {
            "format": "csv_split",
            "train": str(data / "train.csv"),
            "validation": str(data / "val.csv"),
            "test": str(data / "test.csv"),
            "target_column": manifest["target_column"],
            "columns": {"text": manifest["text_columns"]},
        },
        "execution": {
            "random_seed": manifest.get("split_seed", 42),
            # Test is only read by the explicit final-evaluate step.
            "evaluate_test": False,
            "planner_mode": "llm",
            "initial_deterministic_experiments": 2,
            "max_experiments": arguments.max_experiments,
            "max_runtime_minutes": arguments.max_minutes,
            "no_improvement_patience": 3,
            "minimum_improvement": 0.001,
            "maximum_planner_errors": 2,
            "maximum_same_experiment_errors": 2,
            "experiment_timeout_seconds": 7200,
            "maximum_memory_mb": 16384,
            "maximum_cpu_threads": 8,
            "resource_poll_interval_seconds": 0.2,
        },
    }

    out_path = Path(arguments.out)
    if not out_path.is_absolute():
        out_path = PROJECT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"wrote {out_path}")
    print(f"  rows      train {manifest['split_sizes']['train']}, "
          f"val {manifest['split_sizes']['validation']}, "
          f"test {manifest['split_sizes']['test']}")
    print(f"  classes   {manifest['n_classes']} "
          f"({', '.join(manifest.get('label_names', {}).values())})")
    print(f"  minority  {manifest['minority_rate'] * 100:.2f}% of rows")
    print(f"  metric    {arguments.metric}")


if __name__ == "__main__":
    main()
