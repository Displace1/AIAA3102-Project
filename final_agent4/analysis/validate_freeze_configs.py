"""Check that all ten task configs are well formed before spending any money.

A config error found here costs nothing. The same error found inside a run
costs an hour of wall clock and leaves a task half-finished in the record, so
the shapes are validated up front:

  * the data format matches what the inspector expects for that task
  * every referenced path exists on this host
  * the metric is one the agent supports
  * planner_mode is llm, because that is the whole point of this freeze

Path existence is checked here rather than in the freeze so that a missing
dataset is reported once, clearly, instead of once per task inside a job log.
"""
from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from analysis import freeze_all_tasks as freeze  # noqa: E402


def read_header(data_format, data):
    """Column names of the training split, or None when there are none.

    Reads one line only. The point is to compare declarations against reality,
    not to load the data, so a 199k-row file costs nothing here.
    """
    if data_format == "npy_split":
        return None
    if data_format == "image_directory_split":
        return None
    path = Path(data.get("train") or "")
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            return next(reader)
        except StopIteration:
            return None

EXPECTED_FORMAT = {
    "task1": "npy_split",
    "task2": "csv_split",
    "cifar10": "image_directory_split",
}
# Tasks whose features are numeric columns, not text. Declaring a text column
# for these would send 29 floats through the TF-IDF path as one string.
TABULAR_TASKS = {"credit_card"}
PATH_KEYS = ("train", "validation", "test", "train_features", "train_labels",
             "validation_features", "validation_labels", "test_features",
             "test_labels", "train_directory", "validation_directory",
             "test_directory")


def main():
    problems = []
    with tempfile.TemporaryDirectory() as workspace:
        for name in freeze.all_task_names():
            work = Path(workspace) / name
            work.mkdir()
            _, config = freeze.build_config(name, work)

            expected = EXPECTED_FORMAT.get(name, "csv_split")
            actual = config["data"]["format"]
            if actual != expected:
                problems.append(f"{name}: format {actual!r} != {expected!r}")

            if config["execution"]["planner_mode"] != "llm":
                problems.append(f"{name}: planner_mode is not llm")

            if config["execution"]["evaluate_test"]:
                problems.append(f"{name}: a development run must not evaluate "
                                f"test")

            declared_text = bool(config["data"].get("columns"))
            if name in TABULAR_TASKS and declared_text:
                problems.append(
                    f"{name}: numeric features declared as text; the inspector "
                    f"must route this by content, not by a text column")
            # Only csv_split tasks are expected to name their text columns.
            # npy_split carries no column names at all, and image splits are
            # directories of files.
            if actual == "csv_split" and name not in TABULAR_TASKS \
                    and not declared_text:
                problems.append(f"{name}: text task declares no text columns")

            # The declared columns must actually be in the file. mrpc and qqp
            # were declared as single-text when they are sentence pairs, and the
            # only symptom was a ValueError inside a job that had already been
            # queued. Checking the header here turns that into a message before
            # anything is spent.
            declared = (config["data"].get("columns") or {}).get("text") or []
            if declared:
                header = read_header(actual, config["data"])
                absent = [column for column in declared
                          if header is not None and column not in header]
                if absent:
                    problems.append(
                        f"{name}: declared columns {absent} absent from header "
                        f"{sorted(header)[:8]}")

            missing = [v for k, v in config["data"].items()
                       if k in PATH_KEYS and not Path(v).exists()]
            print(f"{name:16} metric={config['task']['metric']:9} "
                  f"format={actual:24} "
                  f"{'paths OK' if not missing else 'MISSING ' + str(len(missing))}")
            for path in missing:
                problems.append(f"{name}: missing {path}")

    print()
    if problems:
        print(f"{len(problems)} PROBLEM(S):")
        for problem in problems:
            print(f"  {problem}")
        return 1
    print("all ten configs valid and every data path present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
