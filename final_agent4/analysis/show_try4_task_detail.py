"""Per-experiment detail for one task from the earlier try_4 benchmark run.

Needed to attribute a large delta. If, in the earlier run, the resnet18
experiments each stopped early (timeout or few epochs), then a big improvement
now is a training-budget effect, not a modelling improvement. Reading only the
final selected score cannot tell those apart.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

SOURCE = (Path(__file__).resolve().parents[2] / "try_4" / "results"
          / "benchmark_cross_analysis.json")


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "cifar10"
    records = json.loads(SOURCE.read_text(encoding="utf-8"))
    for record in records:
        if record.get("task") != task:
            continue
        print(f"task {task}  metric {record.get('metric')}  "
              f"n_experiments {record.get('n_experiments')}")
        print(f"{'exp':<8}{'adapter':<32}{'accuracy':>10}{'macro_f1':>10}"
              f"  source")
        for experiment in record.get("experiments") or []:
            accuracy = experiment.get("accuracy")
            f1 = experiment.get("macro_f1")
            acc_text = f"{accuracy:.4f}" if isinstance(accuracy, float) else "—"
            f1_text = f"{f1:.4f}" if isinstance(f1, float) else "—"
            print(f"{experiment.get('exp'):<8}"
                  f"{experiment.get('adapter', ''):<32}"
                  f"{acc_text:>10}{f1_text:>10}  "
                  f"{experiment.get('source')}")
        print(f"\nselected family: {record.get('selected_family')}")
        print(f"gap (embedding - tfidf): {record.get('gap_pp')} pp")
        return
    print(f"no record for {task}")


if __name__ == "__main__":
    main()
