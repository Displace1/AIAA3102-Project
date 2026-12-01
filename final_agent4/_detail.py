import json
from pathlib import Path

base = Path(__file__).resolve().parent
rec = json.loads((base / "_cluster_results" / "fa4_record.json").read_text(encoding="utf-8"))

ORDER = ["task1", "task2", "sms_spam", "ag_news", "yelp_full", "20news_4class",
         "mrpc", "qqp", "credit_card", "cifar10", "trec6"]

print("set fingerprint:", rec.get("code_sha256"))
print("frozen_at      :", rec.get("frozen_at"))
print("host           :", rec.get("host"))
print("files          :", rec.get("file_count"))
print()

keys = set()
rows = []
for task in ORDER:
    t = (rec.get("tasks") or {}).get(task) or {}
    test = t.get("test") or {}
    stop = t.get("stop") or {}
    tok = t.get("tokens") or {}
    cfg = (t.get("config") or {})
    ex = cfg.get("execution") or {}
    lock = t.get("lock") or {}
    exps = t.get("experiments") or []
    row = {
        "task": task,
        "metric": (cfg.get("task") or {}).get("metric"),
        "exp": stop.get("completed_experiments"),
        "cap": ex.get("max_experiments"),
        "minutes_cap": ex.get("max_runtime_minutes"),
        "elapsed_s": stop.get("elapsed_seconds"),
        "agent_s": t.get("agent_seconds"),
        "test_s": t.get("test_seconds"),
        "reason": stop.get("reason"),
        "success": stop.get("successful_experiments"),
        "failed": stop.get("failed_experiments"),
        "test_acc": test.get("accuracy"),
        "test_f1": test.get("f1_macro"),
        "test_samples": test.get("samples"),
        "ci_low": (test.get("ci") or {}).get("ci_low"),
        "ci_high": (test.get("ci") or {}).get("ci_high"),
        "ci_half": (test.get("ci") or {}).get("half_width_pp"),
        "val_metric": lock.get("validation_metric_value"),
        "val_sel": lock.get("selection_metric"),
        "selected": lock.get("selected_experiment"),
        "model": lock.get("selected_model"),
        "tokens": tok.get("total_tokens") or 0,
        "in_tok": tok.get("input_tokens") or 0,
        "out_tok": tok.get("output_tokens") or 0,
        "calls": tok.get("llm_calls") or 0,
        "rmb": float(tok.get("cost_rmb") or 0),
        "completed": t.get("completed"),
        "n_exps_logged": len(exps),
    }
    rows.append(row)

# Print a wide machine-readable dump first, then compact tables.
print("=" * 150)
print("%-15s %-8s %5s %4s %6s %9s %8s %7s %-28s %8s %8s %9s"
      % ("task", "metric", "exp", "cap", "minCap", "elapsed_s", "agent_s", "test_s",
         "stop_reason", "succ", "fail", "test_acc"))
print("=" * 150)
for r in rows:
    print("%-15s %-8s %5s %4s %6s %9.0f %8.0f %7s %-28s %8s %8s %9s" % (
        r["task"], r["metric"], r["exp"], r["cap"], r["minutes_cap"],
        r["elapsed_s"] or 0, r["agent_s"] or 0,
        r["test_s"] if r["test_s"] is not None else "-",
        r["reason"], r["success"], r["failed"],
        ("%.6f" % r["test_acc"]) if isinstance(r["test_acc"], (int, float)) else "-"))

print()
print("=" * 150)
print("%-15s %10s %10s %9s %9s %10s %8s %6s %9s %10s"
      % ("task", "test_acc", "test_f1", "ci_low", "ci_high", "ci_half_pp",
         "samples", "calls", "tokens", "cost_rmb"))
print("=" * 150)
for r in rows:
    f = lambda v, p="%.4f": (p % v) if isinstance(v, (int, float)) else "-"
    print("%-15s %10s %10s %9s %9s %10s %8s %6s %9d %10.4f" % (
        r["task"], f(r["test_acc"], "%.6f"), f(r["test_f1"]),
        f(r["ci_low"]), f(r["ci_high"]), f(r["ci_half"], "%.2f"),
        r["test_samples"] or "-", r["calls"], r["tokens"], r["rmb"]))

print()
print("=" * 150)
print("%-15s %-9s %-28s %10s %9s"
      % ("task", "val_metric", "selected_model", "val_value", "selected_exp"))
print("=" * 150)
for r in rows:
    f = lambda v: ("%.4f" % v) if isinstance(v, (int, float)) else "-"
    print("%-15s %-9s %-28s %10s %9s" % (
        r["task"], r["val_sel"] or "-", (r["model"] or "-")[:28],
        f(r["val_metric"]), r["selected"] or "-"))

tot_tok = sum(r["tokens"] for r in rows)
tot_rmb = sum(r["rmb"] for r in rows)
tot_exp = sum(r["exp"] or 0 for r in rows)
tot_elapsed = sum(r["elapsed_s"] or 0 for r in rows)
print()
print("TOTAL  tasks=%d  experiments=%d  tokens=%d  cost=%.4f RMB  loop_time=%.1f min"
      % (len(rows), tot_exp, tot_tok, tot_rmb, tot_elapsed / 60))
print("all completed:", all(r["completed"] for r in rows))
