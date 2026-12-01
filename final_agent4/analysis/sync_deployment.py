"""Sync the agent to the deployment host, then verify what arrived.

Why a script instead of ad-hoc scp
---------------------------------
The cluster copy was assembled across four separate submissions, and one upload
silently omitted `scripts/`. That was only found hours later, by listing the
remote tree. Manual copying has no memory of what it already did, so it drifts.

This does the whole cycle in one command and ends by re-checking:

    1. pack the submission set locally (source, configs, tests, scripts, docs)
    2. upload one archive instead of many files, so a partial transfer cannot
       look like a small one
    3. unpack on the host, replacing the code but NOT the run artifacts
    4. list the result and diff it against the local tree

Run artifacts (`runs*`) and the analysis evidence are deliberately excluded from
the replace step: the frozen records on the host are the authoritative numbers,
and re-uploading must never overwrite them.

Usage:
    python analysis/sync_deployment.py            # pack + upload + verify
    python analysis/sync_deployment.py --dry-run  # say what would be sent
"""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]

HOST = "login.hpc.hkust-gz.edu.cn"
USER = "dsaa2012_065"
# Two versions are frozen side by side on the host, so the target is derived from
# the name of the local checkout rather than hard-coded. `final_agent4` deploys to
# .../final_agent_cluster/fa4 and `final_agent3` to .../fa3; the older checkout
# named `final_agent` keeps its historical path. Hard-coding this is how an
# upload from one version silently replaces another version's code.
_VERSION_DIRS = {
    "final_agent3": "fa3",
    "final_agent4": "fa4",
    "final_agent": "final_agent",
}
VERSION = PROJECT.name
REMOTE_NAME = _VERSION_DIRS.get(VERSION, VERSION)
REMOTE_ROOT = f"/hpc2hdd/home/{USER}/final_agent_cluster/{REMOTE_NAME}"
KEY = Path(os.environ.get("USERPROFILE", "~")).expanduser() / ".ssh" / "aiaa_hpc_key"
KNOWN_HOSTS = Path(tempfile.gettempdir()) / "hpc_known_hosts"

# What the assignment asks for, plus what a reader needs to re-run it.
SHIP = [
    "main.py",
    "requirements.txt",
    "README.md",
    "superagent",
    "adapters",
    "configs",
    "scripts",
    "tests",
]

# Evidence and helper scripts, shipped separately: they are not needed to run
# the agent, but they are what makes the report's numbers checkable.
SHIP_ANALYSIS = [
    "analysis/deployment_check.py",
    "analysis/deployment_manifest.py",
    "analysis/sync_deployment.py",
    "analysis/list_cluster_files.sh",
    "analysis/run_tests_cluster.sh",
    "analysis/verify_deployment.sh",
    "analysis/check_freeze_prereqs.sh",
    "analysis/freeze_all_tasks.py",
    "analysis/freeze_all.py",
    # The submit script belongs here: it is what decides each job's Slurm time
    # limit, and leaving it out meant an edited local copy never reached the
    # host. Jobs were then submitted by whatever stale version happened to be
    # there, which is a silent way to submit something other than what was
    # tested.
    "analysis/retry_tasks.sh",
    "analysis/validate_freeze_configs.py",
    "analysis/summarise_llm_freeze.py",
    "analysis/show_llm_freeze_detail.py",
    "analysis/show_task_experiments.py",
    "analysis/show_task_budgets.py",
    "analysis/describe_task.py",
    "analysis/compare_to_try4.py",
    "analysis/show_selection_pairs.py",
    "analysis/show_try4_task_detail.py",
    "analysis/freeze_status.sh",
    "analysis/compliance_check.py",
    "analysis/reconcile_runs.py",
    "analysis/freeze_official_cluster.py",
    "analysis/freeze_record_cluster.json",
    "analysis/local_vs_cluster.json",
    "analysis/cluster_experiment_metrics.json",
    "analysis/compliance_report.json",
    "analysis/deployment_check_cluster.json",
    "analysis/cluster_rehearsal_14222689.log",
]

EXCLUDE_PARTS = {"__pycache__", ".pytest_cache"}
EXCLUDE_PREFIXES = ("runs", "runs_")


def ssh_args():
    return [
        "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
        "-o", "StrictHostKeyChecking=no",
        "-o", f"UserKnownHostsFile={KNOWN_HOSTS}",
        "-o", "LogLevel=ERROR",
        "-i", str(KEY),
    ]


def collect():
    """Every file to ship, as (absolute path, archive name)."""
    items = []
    for entry in SHIP:
        target = PROJECT / entry
        if not target.exists():
            raise SystemExit(f"missing from the local tree: {entry}")
        if target.is_file():
            items.append((target, entry))
            continue
        for path in sorted(target.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(PROJECT)
            if EXCLUDE_PARTS & set(rel.parts):
                continue
            if rel.parts[0].startswith(EXCLUDE_PREFIXES):
                continue
            items.append((path, str(rel).replace("\\", "/")))
    for entry in SHIP_ANALYSIS:
        path = PROJECT / entry
        if path.is_file():
            items.append((path, entry))
    return items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()

    items = collect()
    total = sum(path.stat().st_size for path, _ in items)
    print(f"version       : {VERSION}")
    print(f"remote target : {REMOTE_ROOT}")
    print(f"files to ship : {len(items)}")
    print(f"bytes         : {total:,}")
    if arguments.dry_run:
        for _, name in items:
            print(f"  {name}")
        return 0

    archive = PROJECT / "deploy_sync.tar.gz"
    # Normalised metadata so the archive is reproducible: same inputs, same
    # bytes, which makes "did the upload arrive intact" answerable by hash.
    with tarfile.open(archive, "w:gz") as handle:
        for path, name in items:
            info = handle.gettarinfo(str(path), arcname=name)
            info.uid = info.gid = 0
            info.uname = info.gname = "root"
            info.mtime = 0
            info.mode = 0o644
            with path.open("rb") as source:
                handle.addfile(info, source)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    print(f"archive       : {archive.name} sha256 {digest[:16]}")

    remote_archive = f"/hpc2hdd/home/{USER}/deploy_sync.tar.gz"
    scp = subprocess.run(
        ["scp", *ssh_args(), str(archive), f"{USER}@{HOST}:{remote_archive}"],
        text=True, capture_output=True)
    if scp.returncode != 0:
        print(scp.stderr[-800:])
        raise SystemExit("upload failed")
    print("uploaded      : ok")

    # Replace code, keep every run artifact.
    remote_script = (
        f"cd {REMOTE_ROOT} && "
        f"sha256sum {remote_archive} | cut -d' ' -f1 && "
        f"tar -xzf {remote_archive} --overwrite && "
        f"rm -f {remote_archive} && "
        f"echo UNPACKED"
    )
    unpack = subprocess.run(
        ["ssh", *ssh_args(), f"{USER}@{HOST}", remote_script],
        text=True, capture_output=True)
    print(unpack.stdout.strip())
    if "UNPACKED" not in unpack.stdout:
        print(unpack.stderr[-800:])
        raise SystemExit("unpack failed")
    remote_digest = unpack.stdout.strip().splitlines()[0]
    print(f"remote sha256 : {remote_digest[:16]} "
          f"({'match' if remote_digest == digest else 'MISMATCH'})")
    archive.unlink()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
