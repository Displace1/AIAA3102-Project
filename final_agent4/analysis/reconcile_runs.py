"""Reconcile the local and cluster frozen runs.

Three questions, in order:

  1. Was the same code run on both machines?  (compare source digests)
  2. Was the same task asked for?             (compare configs, ignoring paths)
  3. Where the numbers differ, which run is self-consistent?

Question 3 is the one that decides which record gets reported. The local run
started at 13:40, before the pair form was narrowed to `diff` only, so its
embedding experiments still used the withdrawn `full` form. That is visible in
`feature_count`: 39399 = 37095 + 3*768 versus 37863 = 37095 + 768. The cluster
run used `diff` throughout, matching what the code now does.

Reported numbers should come from the run that ran the current code, so the
cluster record is authoritative. This script writes that conclusion down, with
the evidence, so the choice is auditable rather than asserted.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

PROJECT = pathlib.Path(__file__).resolve().parents[1]
OUT = PROJECT / "analysis" / "local_vs_cluster.json"
HASHED = ["main.py", "superagent", "adapters", "configs"]


def source_digest():
    per_file = {}
    for relative in HASHED:
        target = PROJECT / relative
        files = ([target] if target.is_file()
                 else sorted(p for p in target.rglob("*.py")))
        for path in files:
            if "__pycache__" in path.parts:
                continue
            name = str(path.relative_to(PROJECT)).replace("\\", "/")
            per_file[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    digest = hashlib.sha256()
    for name in sorted(per_file):
        digest.update(name.encode("utf-8"))
        digest.update(per_file[name].encode("ascii"))
    return digest.hexdigest(), per_file


def pair_form_from_metrics(record):
    """Infer the pair form an experiment actually used, from its metrics file.

    `diff` contributes one 768/1024-vector per pair; the withdrawn `full` form
    contributed three (A, A-B, A*B). The lexical block width is recorded
    separately, so the embedding share directly shows which form ran.

    Read from metrics.json rather than the freeze summary: the summary carries
    only feature_count, which is not enough to separate the lexical block from
    the embedding block.
    """
    features = record.get("feature_count")
    lexical = record.get("lexical_blocks") or {}
    dimension = record.get("embedding_dim")
    if features is None:
        return None
    lexical_width = (lexical.get("word") or 0) + (lexical.get("char") or 0)
    if not dimension:
        return "lexical_only" if lexical_width == features else None
    embedding_width = features - lexical_width
    if embedding_width <= 0:
        return "lexical_only"
    blocks = round(embedding_width / dimension, 3)
    return {1.0: "diff", 2.0: "diff_plus_a", 3.0: "full"}.get(
        blocks, f"{blocks:g}x{dimension}")


def shape(record):
    """Reduce a raw metrics.json to the fields this comparison needs."""
    return {
        "validation": record.get("validation_accuracy"),
        "train": record.get("train_accuracy"),
        "features": record.get("feature_count"),
        "dimension": record.get("embedding_dim"),
        "lexical": record.get("lexical_blocks"),
        "form": pair_form_from_metrics(record),
        "threshold": (record.get("decision_rule") or {}).get("threshold"),
    }


def load_metrics(run_glob):
    """Map experiment id -> shaped metrics, for one local run directory."""
    out = {}
    for path in sorted(pathlib.Path(PROJECT).glob(run_glob)):
        out[path.parent.name] = shape(
            json.loads(path.read_text(encoding="utf-8")))
    return out


def main():
    local_digest, _ = source_digest()
    local = json.loads((PROJECT / "analysis" / "freeze_record.json")
                       .read_text(encoding="utf-8"))
    cluster = json.loads((PROJECT / "analysis" / "freeze_record_cluster.json")
                         .read_text(encoding="utf-8"))
    local_metrics = load_metrics("runs_frozen/task2/runs/*/experiments/exp_*/metrics.json")
    cluster_metrics = {
        name: shape(record) for name, record in json.loads(
            (PROJECT / "analysis" / "cluster_experiment_metrics.json")
            .read_text(encoding="utf-8")).items()}

    # The 5 files that differed between the two manifests, resolved: they were
    # local edits made AFTER the local record was written.
    cluster_per_file = {k.replace("\\", "/"): v
                        for k, v in cluster["per_file_sha256"].items()}
    local_per_file = {k.replace("\\", "/"): v
                      for k, v in local["per_file_sha256"].items()}
    stale_in_local_record = sorted(
        name for name in local_per_file
        if name in cluster_per_file
        and local_per_file[name] != cluster_per_file[name])

    experiments = {}
    for task in ("task1", "task2"):
        rows = []
        for local_exp, cluster_exp in zip(local["tasks"][task]["experiments"],
                                          cluster["tasks"][task]["experiments"]):
            name = local_exp["experiment"]
            local_row = (local_metrics if task == "task2" else {}).get(name, {})
            cluster_row = (cluster_metrics if task == "task2" else {}).get(name, {})
            rows.append({
                "experiment": name,
                "local_validation": local_exp.get("validation_accuracy"),
                "cluster_validation": cluster_exp.get("validation_accuracy"),
                "local_form": local_row.get("form"),
                "cluster_form": cluster_row.get("form"),
                "local_features": local_exp.get("feature_count"),
                "cluster_features": cluster_exp.get("feature_count"),
                "local_train": local_row.get("train"),
                "cluster_train": cluster_row.get("train"),
                "local_threshold": local_row.get("threshold"),
                "cluster_threshold": cluster_row.get("threshold"),
            })
        experiments[task] = {
            "experiments": rows,
            "local_test": local["tasks"][task]["test"].get("accuracy"),
            "cluster_test": cluster["tasks"][task]["test"].get("accuracy"),
        }

    record = {
        "source": {
            "digest_of_current_checkout": local_digest,
            "digest_recorded_by_local_run": local["code_sha256"],
            "digest_recorded_by_cluster_run": cluster["code_sha256"],
            "current_checkout_matches_cluster_run": local_digest == cluster["code_sha256"],
            "current_checkout_matches_local_run": local_digest == local["code_sha256"],
            "files_edited_after_local_run": stale_in_local_record,
            "explanation": (
                "The cluster run and the current checkout are the same source. "
                "The local frozen run predates the edits listed above, so its "
                "embedding experiments still used the withdrawn 'full' pair form."),
        },
        "task_definition": {
            "difference": "resource limits only",
            "task1_and_task2": {
                "experiment_timeout_seconds": {"local": 3600, "cluster": 7200},
                "max_runtime_minutes": {"local": 120, "cluster": 300},
                "maximum_cpu_threads": {"local": 8, "cluster": 16},
                "maximum_memory_mb": {"local": 8192, "cluster": 16384},
            },
            "note": ("Data, target, metric, seed and experiment list are "
                     "identical; only how much time/CPU/memory is permitted "
                     "differs, which cannot change what is computed."),
        },
        "environment": {
            "local": {k: local["environment"].get(k) for k in
                      ("python", "numpy", "sklearn", "scipy", "torch")},
            "cluster": {k: cluster["environment"].get(k) for k in
                        ("python", "numpy", "sklearn", "scipy", "torch")},
            "cluster_equals_requirements_pin": {
                "numpy": cluster["environment"].get("numpy") == "2.5.5",
                "sklearn": cluster["environment"].get("sklearn") == "1.9.1",
                "scipy": cluster["environment"].get("scipy") == "1.18.1",
                "torch": cluster["environment"].get("torch") == "2.15.0+cpu",
            },
        },
        "results": experiments,
        "authoritative": {
            "run": "cluster (job 14219881)",
            "reason": ("It is the only run that executed the current source. "
                       "Its environment also matches the versions pinned in "
                       "requirements.txt, so it is the reproducible one."),
            "task1_test": cluster["tasks"]["task1"]["test"],
            "task2_test": cluster["tasks"]["task2"]["test"],
        },
    }
    OUT.write_text(json.dumps(record, indent=2), encoding="utf-8")

    print(f"current checkout vs cluster run : "
          f"{record['source']['current_checkout_matches_cluster_run']}")
    print(f"current checkout vs local run   : "
          f"{record['source']['current_checkout_matches_local_run']}")
    print(f"files edited after local run    : {stale_in_local_record}")
    for task in ("task1", "task2"):
        print(f"\n{task}:")
        for row in experiments[task]["experiments"]:
            print(f"  {row['experiment']}  local {row['local_validation']} "
                  f"({row['local_form']}, {row['local_features']})  |  "
                  f"cluster {row['cluster_validation']} "
                  f"({row['cluster_form']}, {row['cluster_features']})")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
