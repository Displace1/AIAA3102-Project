"""Print a readable per-task detail view from the LLM freeze record.

Separate from `summarise_llm_freeze` on purpose: that one produces the compact
table for the report, this one shows the reasoning behind each row -- which
experiment was selected, how many ran, why the run stopped. Reading a score
without knowing it came from "stopped early with no improvement" versus "hit the
experiment cap" invites the wrong conclusion.
"""
from __future__ import annotations

import json
from pathlib import Path

RECORD = Path(__file__).resolve().parents[1] / "analysis" / "freeze_record_llm.json"


def main():
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    tasks = record.get("tasks") or {}
    for name in sorted(tasks):
        entry = tasks[name]
        stop = entry.get("stop") or {}
        if not entry.get("completed"):
            print(f"== {name}: NOT COMPLETED")
            print(f"   reason {stop or entry.get('reason')}")
            print()
            continue

        test = entry.get("test") or {}
        lock = entry.get("lock") or {}
        tokens = entry.get("tokens") or {}
        ci = test.get("ci") or {}
        print(f"== {name}")
        accuracy = test.get("accuracy")
        print(f"   test {accuracy:.6f} on {test.get('samples')} rows"
              if accuracy is not None else "   test none")
        if ci:
            print(f"   95% CI [{ci.get('ci_low'):.4f}, {ci.get('ci_high'):.4f}]")
        print(f"   macro_f1 {test.get('f1_macro')}  pr_ap {test.get('pr_ap')}"
              f"  roc_auc {test.get('roc_auc')}")
        print(f"   selected {lock.get('selected_experiment')} "
              f"({lock.get('selected_model')})  val "
              f"{lock.get('validation_accuracy')}")
        print(f"   experiments {stop.get('completed_experiments')}  "
              f"stop {stop.get('reason')}  elapsed {stop.get('elapsed_seconds')}s")
        print(f"   tokens {tokens.get('total_tokens'):,} = "
              f"in {tokens.get('input_tokens'):,} + "
              f"out {tokens.get('output_tokens'):,}  "
              f"calls {tokens.get('llm_calls')}  "
              f"cost {tokens.get('cost_rmb')} RMB")
        print()


if __name__ == "__main__":
    main()
