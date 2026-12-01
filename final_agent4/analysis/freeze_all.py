"""Frozen evaluation of all eleven tasks: one code version, one record.

What "frozen" requires here
---------------------------
A frozen run is not eleven independent experiments that happen to run on the same
day. It is a set of results that can be attributed to one exact source tree, so
three things must hold and be checkable afterwards:

    1. every task ran the same fingerprint
    2. every task used the same config template, differing only in data and
       budget
    3. the record says which fingerprint produced each number

`freeze_all_tasks --task X` already records a per-task fingerprint, which is what
caught the earlier problem: ten results spanning four different fingerprints,
presented as one agent's work. This driver adds the checks that must happen
BEFORE spending cluster hours:

    python -m analysis.freeze_all --check     # verify prerequisites, no jobs
    python -m analysis.freeze_all --submit    # submit all eleven
    python -m analysis.freeze_all --report    # summarise what came back

The check is deliberately strict and fails loudly. A frozen run that starts on
mismatched data or a missing encoder wastes an hour per task and produces numbers
nobody can defend.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from analysis import freeze_all_tasks as freeze  # noqa: E402

OUT = PROJECT / "analysis" / "freeze_all_manifest.json"


def current_fingerprint():
    digest, per_file = freeze.code_fingerprint()
    return digest, per_file


def check_tasks():
    """Everything that must be true before submitting.

    Returns a list of problems, empty when the set is usable.
    """
    problems = []
    digest, per_file = current_fingerprint()
    print(f"code fingerprint {digest}")
    print(f"  {len(per_file)} files")
    print()

    names = freeze.all_task_names()
    print(f"{'task':<16}{'max_exp':>8}{'cap_min':>9}  data")
    for name in names:
        with __import__("tempfile").TemporaryDirectory() as workspace:
            work = Path(workspace) / name
            work.mkdir()
            try:
                _, config = freeze.build_config(name, work)
            except Exception as error:  # noqa: BLE001
                problems.append(f"{name}: config build failed: {error}")
                print(f"{name:<16}{'—':>8}{'—':>9}  BUILD FAILED")
                continue

        execution = config["execution"]
        data = config["data"]

        # Every referenced path must exist on this host.
        missing = []
        for key in ("train", "validation", "test", "train_features",
                    "train_labels", "validation_features",
                    "validation_labels", "test_features",
                    "train_directory", "validation_directory",
                    "test_directory"):
            value = data.get(key)
            if isinstance(value, str) and not Path(value).exists():
                missing.append(key)
        status = "ok" if not missing else f"MISSING {missing}"
        if missing:
            problems.append(f"{name}: missing data for {missing}")
        print(f"{name:<16}{execution['max_experiments']:>8}"
              f"{execution['max_runtime_minutes']:>9}  {status}")

        # A frozen run must not evaluate test during development.
        if execution.get("evaluate_test"):
            problems.append(f"{name}: evaluate_test must be False")

    # The encoder must load offline, or every text task fails at run time.
    try:
        from adapters.text_embedding_logistic import ALLOWED_ENCODERS, load_encoder
        for encoder_name in ALLOWED_ENCODERS:
            load_encoder(encoder_name)
        print(f"\nencoders load offline: {len(ALLOWED_ENCODERS)}")
    except Exception as error:  # noqa: BLE001
        problems.append(f"encoder load failed: {type(error).__name__}: {error}")
        print(f"\nENCODER LOAD FAILED: {error}")

    return problems, digest, per_file


def submit():
    digest, per_file = current_fingerprint()
    names = freeze.all_task_names()

    manifest = {
        "submitted_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
        "code_sha256": digest,
        "file_count": len(per_file),
        "tasks": names,
        "note": ("One frozen set. Every task must report this fingerprint in "
                 "freeze_record_llm.json; a different one means the tree "
                 "changed mid-run and the results are not attributable to a "
                 "single version."),
    }
    OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {OUT.name} with fingerprint {digest[:16]}")

    script = PROJECT / "analysis" / "retry_tasks.sh"
    if not script.is_file():
        raise SystemExit(f"missing submit script: {script}")

    command = ["bash", str(script), *names]
    print(f"\nsubmitting {len(names)} tasks...")
    finished = subprocess.run(
        command, cwd=str(script.parent.parent), text=True,
        capture_output=True,
        env={**os.environ, "PATH": f"/opt/slurm/bin:{os.environ.get('PATH', '')}"})
    print(finished.stdout)
    if finished.returncode != 0:
        print(finished.stderr[-2000:])
        raise SystemExit(f"submission failed with {finished.returncode}")
    return 0


def report():
    record_path = PROJECT / "analysis" / "freeze_record_llm.json"
    if not record_path.is_file():
        raise SystemExit(f"no record at {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    tasks = record.get("tasks") or {}

    expected = None
    if OUT.is_file():
        expected = json.loads(OUT.read_text(encoding="utf-8")).get("code_sha256")

    print(f"expected fingerprint {expected[:16] if expected else '?'}")
    print()
    print(f"{'task':<16}{'fp':>10}{'test':>9}{'exp':>5}{'tokens':>9}"
          f"{'cost':>9}  stop")
    mismatched = []
    for name in sorted(tasks):
        entry = tasks[name]
        fingerprint = (entry.get("code_sha256") or "")[:8]
        if expected and entry.get("code_sha256") != expected:
            mismatched.append(name)
        test = entry.get("test") or {}
        stop = entry.get("stop") or {}
        tokens = entry.get("tokens") or {}
        accuracy = test.get("accuracy")
        f1 = test.get("f1_macro")
        shown = (f"{accuracy:.4f}" if accuracy is not None
                 else (f"{f1:.4f}" if f1 is not None else "—"))
        print(f"{name:<16}{fingerprint:>10}{shown:>9}"
              f"{str(stop.get('completed_experiments') or '—'):>5}"
              f"{str(tokens.get('total_tokens') or 0):>9,}"
              f"{tokens.get('cost_rmb') or 0:>9.4f}"
              f"  {stop.get('reason') or '—'}")

    print()
    missing = [n for n in (freeze.all_task_names()) if n not in tasks]
    if missing:
        print(f"not yet recorded: {', '.join(missing)}")
    if mismatched:
        print(f"WRONG FINGERPRINT: {', '.join(mismatched)}")
        print("  those results are not part of this frozen set")
        return 1
    if not missing:
        print("complete: every task recorded under one fingerprint")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--report", action="store_true")
    arguments = parser.parse_args()

    if arguments.check:
        problems, _, _ = check_tasks()
        print()
        if problems:
            print(f"{len(problems)} PROBLEM(S):")
            for problem in problems:
                print(f"  {problem}")
            return 1
        print("prerequisites satisfied")
        return 0
    if arguments.submit:
        return submit()
    if arguments.report:
        return report()
    parser.error("give one of --check, --submit, --report")


if __name__ == "__main__":
    raise SystemExit(main())
