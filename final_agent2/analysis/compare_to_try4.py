"""Compare the current LLM freeze against the earlier try_4 benchmark run.

Two runs of the same agent on the same eight benchmark splits, months apart in
code but both driven by the LLM planner. What changed between them:

  earlier (try_4, 2026-11-26)   this freeze (2026-11-30)
  ---------------------------   ------------------------------------------
  pair form [A, A-B, A*B]       only [A-B]        (A*B withdrawn)
  mpnet encoder                 bge-large         (larger, allowed by row cap)
  experiment timeout 600s       7200s             (encoder cost accounted for)
  max_runtime_minutes 40/90     40/90             (unchanged -- the real cap)

So this is close to a controlled comparison: same splits, same planner, same
budgets, and the differences are the three changes that were measured as
improvements. Where a task moved, the reason should be one of those three.

A caveat that must travel with any such table: the two runs did not use the
same wall-clock budget in practice. Several tasks here stopped at
`maximum_runtime_reached` after three experiments, so a task that looks worse
may simply have explored less. The comparison marks which tasks were
time-limited rather than presenting one clean number against another.

    python -m analysis.compare_to_try4
"""
from __future__ import annotations

import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
EARLIER = PROJECT.parent / "try_4" / "results" / "benchmark_results.json"
CURRENT = PROJECT / "analysis" / "freeze_record_llm.json"
OUT = PROJECT / "analysis" / "llm_vs_try4_benchmarks.json"

# Tasks where the earlier run and the current one used a different metric would
# not be comparable at all; both used these, kept explicit for the reader.
METRICS = {
    "20news_4class": "accuracy",
    "ag_news": "macro_f1",
    "cifar10": "accuracy",
    "credit_card": "macro_f1",
    "mrpc": "macro_f1",
    "qqp": "macro_f1",
    "sms_spam": "macro_f1",
    "yelp_full": "accuracy",
}


def earlier_rows():
    """Earlier results, with the score pulled from the metric that was declared.

    `benchmark_results.json` stores `test` as the metric's own value, but for
    macro_f1 tasks that field is the accuracy while `test_macro_f1` holds the
    f1. Comparing those tasks on `test` against a current f1 is comparing two
    different things, which is exactly the error this function exists to
    prevent. The declared metric decides which field is used.
    """
    records = json.loads(EARLIER.read_text(encoding="utf-8"))
    out = {}
    for record in records:
        task = record["task"]
        metric = METRICS.get(task, record.get("metric") or "accuracy")
        if metric == "macro_f1":
            score = record.get("test_macro_f1")
        else:
            score = record.get("test")
        record = dict(record)
        record["score_on_declared_metric"] = score
        record["metric_used"] = metric
        out[task] = record
    return out


def current_rows():
    record = json.loads(CURRENT.read_text(encoding="utf-8"))
    out = {}
    for name, entry in (record.get("tasks") or {}).items():
        test = entry.get("test") or {}
        stop = entry.get("stop") or {}
        tokens = entry.get("tokens") or {}
        metric = METRICS.get(name, "accuracy")
        # Same rule as the earlier side: read the score for the declared metric,
        # not whichever number happens to sit in the accuracy field.
        score = (test.get("f1_macro") if metric == "macro_f1"
                 else test.get("accuracy"))
        out[name] = {
            "score_on_declared_metric": score,
            "accuracy": test.get("accuracy"),
            "macro_f1": test.get("f1_macro"),
            "metric_used": metric,
            "val": (entry.get("lock") or {}).get("validation_accuracy"),
            "selected": (entry.get("lock") or {}).get("selected_experiment"),
            "model": (entry.get("lock") or {}).get("selected_model"),
            "experiments": stop.get("completed_experiments"),
            "stop": stop.get("reason"),
            "tokens": tokens.get("total_tokens"),
            "cost": tokens.get("cost_rmb"),
            "completed": bool(entry.get("completed")),
        }
    return out


def main():
    before = earlier_rows()
    after = current_rows()

    rows = []
    for task in sorted(METRICS):
        old = before.get(task) or {}
        new = after.get(task) or {}
        old_score = old.get("score_on_declared_metric")
        new_score = new.get("score_on_declared_metric")
        delta = (None if old_score is None or new_score is None
                 else round((new_score - old_score) * 100, 2))
        rows.append({
            "task": task,
            "metric": METRICS[task],
            "try4_score": old_score,
            "try4_selected": old.get("selected"),
            "try4_model": old.get("model"),
            "try4_cost": old.get("llm_cost"),
            "freeze_score": new_score,
            "freeze_accuracy": new.get("accuracy"),
            "freeze_macro_f1": new.get("macro_f1"),
            "freeze_selected": new.get("selected"),
            "freeze_model": new.get("model"),
            "freeze_experiments": new.get("experiments"),
            "freeze_stop": new.get("stop"),
            "freeze_tokens": new.get("tokens"),
            "freeze_cost": new.get("cost"),
            "delta_pp": delta,
            "completed": new.get("completed"),
        })

    OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    print(f"{'task':<16}{'metric':<10}{'try_4':>9}{'now':>9}{'delta':>8}"
          f"{'exp':>5}{'tok':>9}  stop")
    for row in rows:
        old = f"{row['try4_score']:.4f}" if row["try4_score"] is not None else "—"
        new = (f"{row['freeze_score']:.4f}"
               if row["freeze_score"] is not None else "—")
        delta = f"{row['delta_pp']:+.2f}" if row["delta_pp"] is not None else "—"
        experiments = row["freeze_experiments"] if row["freeze_experiments"] else "—"
        tokens = f"{row['freeze_tokens']:,}" if row["freeze_tokens"] else "—"
        print(f"{row['task']:<16}{row['metric']:<10}{old:>9}{new:>9}{delta:>8}"
              f"{experiments!s:>5}{tokens:>9}  {row['freeze_stop'] or '—'}")

    deltas = [r["delta_pp"] for r in rows if r["delta_pp"] is not None]
    if deltas:
        wins = sum(1 for d in deltas if d > 0)
        unpaired = sum(1 for r in rows if r["delta_pp"] is None)
        print(f"\nmean delta {sum(deltas) / len(deltas):+.2f}pp  "
              f"({wins} better, {len(deltas) - wins} worse, "
              f"{unpaired} unpaired)")

    limited = [r["task"] for r in rows
               if (r["freeze_stop"] or "") == "maximum_runtime_reached"]
    if limited:
        print(f"time-limited this run (fewer experiments than the cap): "
              f"{', '.join(limited)}")
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    main()
