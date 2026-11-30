"""Dump every metric recorded for one task in the earlier try_4 benchmark run.

Written to answer "list all metrics, both sides" without hand-copying from a
JSON file. Prints the per-experiment block and any final/summary block, and
lists which keys exist so it is obvious when a metric was never recorded on one
side -- an absent metric is different from a metric that came out equal.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / "try_4" / "results" / "benchmark_cross_analysis.json"
RESULTS = PROJECT / "try_4" / "results" / "benchmark_results.json"


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "mrpc"

    cross = json.loads(SOURCE.read_text(encoding="utf-8"))
    record = next((r for r in cross if r.get("task") == task), None)
    if record is None:
        raise SystemExit(f"no cross-analysis record for {task}")

    print(f"=== try_4 cross-analysis: {task} ===")
    print("top-level keys:", sorted(record.keys()))
    for key, value in record.items():
        if key == "experiments":
            continue
        if isinstance(value, (int, float, str)) or value is None:
            print(f"  {key}: {value}")

    print("\nper-experiment:")
    experiments = record.get("experiments") or []
    if experiments:
        keys = []
        for experiment in experiments:
            for key in experiment:
                if key not in keys:
                    keys.append(key)
        print("  fields:", keys)
        for experiment in experiments:
            print(f"  --- {experiment.get('exp')} "
                  f"{experiment.get('adapter')} ({experiment.get('source')})")
            for key in keys:
                if key in ("exp", "adapter", "source"):
                    continue
                value = experiment.get(key)
                if isinstance(value, float):
                    print(f"      {key:<22} {value:.6f}")
                else:
                    print(f"      {key:<22} {value}")

    results = json.loads(RESULTS.read_text(encoding="utf-8"))
    summary = next((r for r in results if r.get("task") == task), None)
    if summary:
        print("\n=== try_4 benchmark_results: final ===")
        for key, value in summary.items():
            if key in ("adapters",):
                print(f"  {key}: {len(value)} entries")
            else:
                print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
