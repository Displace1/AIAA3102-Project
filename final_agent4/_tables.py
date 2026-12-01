import json
from pathlib import Path

base = Path(__file__).resolve().parent
rec = json.loads((base / "_cluster_results" / "fa4_record.json").read_text(encoding="utf-8"))

ORDER = ["task1", "task2", "sms_spam", "ag_news", "20news_4class",
         "cifar10", "credit_card", "mrpc", "qqp", "yelp_full", "trec6"]
CN = {
    "task1": "task1 (Coupon)", "task2": "task2 (Headlines)",
    "sms_spam": "sms_spam", "ag_news": "ag_news",
    "20news_4class": "20news_4class", "cifar10": "cifar10",
    "credit_card": "credit_card", "mrpc": "mrpc", "qqp": "qqp",
    "yelp_full": "yelp_full", "trec6": "trec6 (unseen)",
}

rows = []
for task in ORDER:
    t = rec["tasks"][task]
    test = t.get("test") or {}
    stop = t.get("stop") or {}
    tok = t.get("tokens") or {}
    cfg = t.get("config") or {}
    ex = cfg.get("execution") or {}
    lock = t.get("lock") or {}
    exps = t.get("experiments") or []
    ci = test.get("ci") or {}
    rows.append({
        "task": task,
        "cn": CN[task],
        "metric": (cfg.get("task") or {}).get("metric"),
        "exp": stop.get("completed_experiments"),
        "cap": ex.get("max_experiments"),
        "wall_cap": ex.get("max_runtime_minutes"),
        "elapsed_min": (stop.get("elapsed_seconds") or 0) / 60,
        "agent_min": (t.get("agent_seconds") or 0) / 60,
        "test_s": t.get("test_seconds"),
        "reason": stop.get("reason"),
        "succ": sum(1 for e in exps if e.get("validation_accuracy") is not None),
        "fail": sum(1 for e in exps if e.get("validation_accuracy") is None),
        "test_acc": test.get("accuracy"),
        "test_f1": test.get("f1_macro"),
        "test_auc": test.get("roc_auc"),
        "test_ap": test.get("pr_ap"),
        "n": test.get("samples"),
        "ci_low": ci.get("ci_low"),
        "ci_high": ci.get("ci_high"),
        "ci_half": ci.get("half_width_pp"),
        "val_acc": lock.get("validation_accuracy"),
        "sel": lock.get("selected_experiment"),
        "model": lock.get("selected_model"),
        "calls": tok.get("llm_calls") or 0,
        "in_tok": tok.get("input_tokens") or 0,
        "out_tok": tok.get("output_tokens") or 0,
        "tok": tok.get("total_tokens") or 0,
        "rmb": float(tok.get("cost_rmb") or 0),
    })

def f4(v):
    return ("%.4f" % v) if isinstance(v, (int, float)) else "-"

def f2(v):
    return ("%.2f" % v) if isinstance(v, (int, float)) else "-"

REASON = {
    "no_validation_improvement": "验证无提升",
    "maximum_experiments_reached": "实验数到顶",
    "maximum_runtime_reached": "墙钟到顶",
    "planner_requested_stop": "规划器主动停",
}

print("## 表 1：实验与预算")
print()
print("| 任务 | 选模指标 | 实验数/上限 | 墙钟预算 | 实际耗时 | 停止原因 |")
print("|---|---|---:|---:|---:|---|")
for r in rows:
    print("| %s | %s | %s/%s | %d 分 | %s 分 | %s |" % (
        r["cn"], r["metric"], r["exp"], r["cap"], r["wall_cap"],
        f2(r["elapsed_min"]), REASON.get(r["reason"], r["reason"])))
tot_exp = sum(r["exp"] or 0 for r in rows)
print("| **合计** | | **%d** | | **%s 分** | 11/11 完成 |" % (
    tot_exp, f2(sum(r["elapsed_min"] for r in rows))))
print()

print("## 表 2：测试集表现")
print()
print("| 任务 | 主指标 | 测试分 | 95% CI | 半宽 | 测试集行数 | macro-F1 | ROC-AUC |")
print("|---|---|---:|---|---:|---:|---:|---:|")
for r in rows:
    ci = "%s–%s" % (f4(r["ci_low"]), f4(r["ci_high"]))
    print("| %s | %s | **%s** | %s | %s pp | %s | %s | %s |" % (
        r["cn"], r["metric"], f4(r["test_acc"]), ci, f2(r["ci_half"]),
        r["n"], f4(r["test_f1"]), f4(r["test_auc"])))
print()

print("## 表 3：验证集与最终模型")
print()
print("| 任务 | 验证准确率 | 选中实验 | 模型 |")
print("|---|---:|---|---|")
for r in rows:
    print("| %s | %s | %s | `%s` |" % (
        r["cn"], f4(r["val_acc"]), r["sel"], r["model"]))
print()

print("## 表 4：LLM 预算消耗")
print()
print("| 任务 | 规划调用 | 输入 token | 输出 token | 总 token | 费用 (¥) | 占 ¥20 上限 |")
print("|---|---:|---:|---:|---:|---:|---:|")
for r in rows:
    print("| %s | %d | %s | %s | %s | %.4f | %.2f%% |" % (
        r["cn"], r["calls"], f"{r['in_tok']:,}", f"{r['out_tok']:,}",
        f"{r['tok']:,}", r["rmb"], r["rmb"] / 20 * 100))
t_tok = sum(r["tok"] for r in rows)
t_in = sum(r["in_tok"] for r in rows)
t_out = sum(r["out_tok"] for r in rows)
t_calls = sum(r["calls"] for r in rows)
t_rmb = sum(r["rmb"] for r in rows)
print("| **合计** | **%d** | **%s** | **%s** | **%s** | **%.4f** | **%.2f%%** |" % (
    t_calls, f"{t_in:,}", f"{t_out:,}", f"{t_tok:,}", t_rmb, t_rmb / (20 * 11) * 100))
print()
print("墙钟上限合计 %d 分 = %.1f 小时；实际循环耗时合计 %.1f 分 = %.1f 小时（任务并行运行）。" % (
    sum(r["wall_cap"] for r in rows), sum(r["wall_cap"] for r in rows) / 60,
    sum(r["elapsed_min"] for r in rows), sum(r["elapsed_min"] for r in rows) / 60))
