"""Produce the token-usage table for the LLM freeze.

The freeze record holds per-task results; this turns it into the two things the
report needs:

  1. a per-task table: test score, tokens, cost, how the run ended
  2. a total, so the reader can see the whole exercise stayed inside budget

Nothing is recomputed from logs. Token counts come from the same
`budget_ledger.jsonl` the budget manager enforces against, so the reported
spend is the enforced spend.

A caveat the table must carry: these numbers come from the LLM planner and are
NOT comparable with the deterministic freeze. The deterministic run answers
"what does the fixed baseline list achieve"; this one answers "what does the
planner do, and what does it cost". Mixing them would misreport both.

    python -m analysis.summarise_llm_freeze            # read + print
    python -m analysis.summarise_llm_freeze --markdown  # markdown table
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RECORD = PROJECT / "analysis" / "freeze_record_llm.json"
OUT_JSON = PROJECT / "analysis" / "llm_token_summary.json"
OUT_MD = PROJECT / "analysis" / "llm_token_summary.md"


def load():
    if not RECORD.is_file():
        raise SystemExit(f"no freeze record at {RECORD}")
    return json.loads(RECORD.read_text(encoding="utf-8"))


def rows(record):
    out = []
    for name, entry in (record.get("tasks") or {}).items():
        tokens = entry.get("tokens") or {}
        test = entry.get("test") or {}
        stop = entry.get("stop") or {}
        lock = entry.get("lock") or {}
        ci = test.get("ci") or {}
        out.append({
            "task": name,
            "completed": bool(entry.get("completed")),
            "test_accuracy": test.get("accuracy"),
            "test_macro_f1": test.get("f1_macro"),
            "ci_low": ci.get("ci_low"),
            "ci_high": ci.get("ci_high"),
            "test_rows": test.get("samples"),
            "selected_experiment": lock.get("selected_experiment"),
            "selected_model": lock.get("selected_model"),
            "experiments_completed": stop.get("completed_experiments"),
            "stop_reason": stop.get("reason"),
            "llm_calls": tokens.get("llm_calls", 0),
            "input_tokens": tokens.get("input_tokens", 0),
            "output_tokens": tokens.get("output_tokens", 0),
            "total_tokens": tokens.get("total_tokens", 0),
            "cost_rmb": tokens.get("cost_rmb", 0.0),
            "agent_seconds": entry.get("agent_seconds"),
            "test_seconds": entry.get("test_seconds"),
        })
    return sorted(out, key=lambda r: r["task"])


def totals(table):
    return {
        "tasks": len(table),
        "completed": sum(1 for r in table if r["completed"]),
        "llm_calls": sum(r["llm_calls"] for r in table),
        "input_tokens": sum(r["input_tokens"] for r in table),
        "output_tokens": sum(r["output_tokens"] for r in table),
        "total_tokens": sum(r["total_tokens"] for r in table),
        "cost_rmb": round(sum(r["cost_rmb"] for r in table), 6),
        "budget_if_all_at_limit_rmb": 20.0 * len(table),
    }


def fmt(value, digits=4):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def markdown(record, table, summary):
    lines = []
    lines.append("# LLM planner freeze: per-task token usage\n")
    lines.append(f"Model: `{record.get('models', ['?'])[0]}`, "
                 f"planner mode: **llm**\n")
    lines.append(f"Code fingerprint: `{record.get('code_sha256')}`  ")
    lines.append(f"Frozen at: {record.get('frozen_at')}  ")
    lines.append(f"Host: {record.get('host')}\n")

    lines.append("## Per task\n")
    lines.append("| 任务 | test | 95% CI | 实验数 | LLM 调用 | 输入 token "
                 "| 输出 token | 总 token | 费用 (¥) | 结束原因 |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for r in table:
        ci = (f"[{fmt(r['ci_low'])}, {fmt(r['ci_high'])}]"
              if r["ci_low"] is not None else "—")
        lines.append(
            f"| {r['task']} | {fmt(r['test_accuracy'])} | {ci} "
            f"| {fmt(r['experiments_completed'])} | {r['llm_calls']} "
            f"| {r['input_tokens']:,} | {r['output_tokens']:,} "
            f"| {r['total_tokens']:,} | {r['cost_rmb']:.4f} "
            f"| {fmt(r['stop_reason'])} |")
    lines.append(
        f"| **合计** | | | | **{summary['llm_calls']}** "
        f"| **{summary['input_tokens']:,}** | **{summary['output_tokens']:,}** "
        f"| **{summary['total_tokens']:,}** | **{summary['cost_rmb']:.4f}** | |")
    lines.append("")
    lines.append(f"完成 {summary['completed']}/{summary['tasks']} 个任务。")
    lines.append(f"总花费 ¥{summary['cost_rmb']:.4f}；若每个任务都顶到上限，"
                 f"总预算为 ¥{summary['budget_if_all_at_limit_rmb']:.2f}。"
                 f"实际用量是上限的 "
                 f"{100 * summary['cost_rmb'] / summary['budget_if_all_at_limit_rmb']:.2f}%。")
    lines.append("")
    lines.append("## 这份表不能和什么比较\n")
    lines.append(
        "`freeze_record_cluster.json` 是**确定性 planner** 的结果，token 恒为 0。"
        "两者回答的是不同问题：那份衡量固定基线列表能达到什么，这份衡量 planner "
        "如何探索及其成本。把两组数字并排或取平均都是错的。")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--markdown", action="store_true")
    arguments = parser.parse_args()

    record = load()
    table = rows(record)
    summary = totals(table)

    payload = {"summary": summary, "tasks": table,
               "planner_mode": "llm",
               "model": (record.get("models") or [None])[0],
               "code_sha256": record.get("code_sha256"),
               "not_comparable_with": "analysis/freeze_record_cluster.json "
                                      "(deterministic planner, zero tokens)"}
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    text = markdown(record, table, summary)
    OUT_MD.write_text(text, encoding="utf-8")

    if arguments.markdown:
        print(text)
    else:
        print(f"{'task':<16}{'test':>8}{'tokens':>10}{'in':>9}{'out':>8}"
              f"{'calls':>7}{'cost':>9}  stop")
        for r in table:
            print(f"{r['task']:<16}{fmt(r['test_accuracy']):>8}"
                  f"{r['total_tokens']:>10,}{r['input_tokens']:>9,}"
                  f"{r['output_tokens']:>8,}{r['llm_calls']:>7}"
                  f"{r['cost_rmb']:>9.4f}  {fmt(r['stop_reason'])}")
        print(f"{'TOTAL':<16}{'':>8}{summary['total_tokens']:>10,}"
              f"{summary['input_tokens']:>9,}{summary['output_tokens']:>8,}"
              f"{summary['llm_calls']:>7}{summary['cost_rmb']:>9.4f}")
        print(f"\ncompleted {summary['completed']}/{summary['tasks']}")
        print(f"wrote {OUT_JSON.name} and {OUT_MD.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
