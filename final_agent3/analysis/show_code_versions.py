"""Which code version produced each task's numbers, and when.

Needed because the ten-task record spans several intermediate revisions: the
pair-form work went through "diff only", then "a_and_diff default", then "both
forms with a controlled pair". A table that lists all ten as one agent's results
would be wrong, so the fingerprint and start time are printed per task and
grouped.
"""
from __future__ import annotations

import json
from pathlib import Path

RECORD = Path(__file__).resolve().parents[1] / "analysis" / "freeze_record_llm.json"


def main():
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    tasks = record.get("tasks") or {}

    rows = []
    for name, entry in tasks.items():
        fingerprint = (entry.get("code_sha256") or "")[:8]
        stop = entry.get("stop") or {}
        config = (entry.get("config") or {}).get("execution") or {}
        rows.append({
            "task": name,
            "fingerprint": fingerprint,
            "started": entry.get("started_at"),
            "experiments": stop.get("completed_experiments"),
            "reason": stop.get("reason"),
            "max_experiments": config.get("max_experiments"),
            "max_minutes": config.get("max_runtime_minutes"),
        })

    rows.sort(key=lambda r: (r["fingerprint"], r["task"]))
    print(f"{'fingerprint':<12}{'task':<16}{'started':<26}{'exp':>4}"
          f"{'max_exp':>8}{'cap_min':>8}  stop")
    for row in rows:
        print(f"{row['fingerprint']:<12}{row['task']:<16}"
              f"{str(row['started']):<26}{str(row['experiments']):>4}"
              f"{str(row['max_experiments']):>8}{str(row['max_minutes']):>8}"
              f"  {row['reason']}")

    groups = {}
    for row in rows:
        groups.setdefault(row["fingerprint"], []).append(row["task"])
    print()
    for fingerprint in sorted(groups):
        print(f"{fingerprint}: {len(groups[fingerprint])} task(s) -- "
              f"{', '.join(sorted(groups[fingerprint]))}")


if __name__ == "__main__":
    main()
