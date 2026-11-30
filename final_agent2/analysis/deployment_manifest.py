"""What does the deployed copy contain, compared with what it should?

The cluster copy was assembled by hand across several attempts, and one upload
silently omitted `scripts/`. That omission matters because `requirements.txt`
and the test suite are submission contents, not conveniences, so "the code runs"
is not the same as "the deployment is complete".

This compares the local tree against a file listing produced on the remote host,
and separates two categories:

  required   submission contents the assignment names. Missing ones are a
             compliance problem even if the code executes
  optional   analysis and verification helpers. Missing ones only reduce what a
             reader can re-run

Run locally, passing the listing on stdin or as a file:
    ssh ... 'bash analysis/list_cluster_files.sh' > cluster_files.txt
    python analysis/deployment_manifest.py cluster_files.txt
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]

# Submission contents named by the assignment, or needed to reproduce a run.
REQUIRED_EXACT = {
    "main.py",
    "requirements.txt",
    "README.md",
}

# Directories whose *.py files are the agent itself. A missing file here is a
# correctness problem, not a packaging one.
CODE_ROOTS = ("superagent", "adapters", "configs")

# Present locally, useful to ship, but not required for the agent to run.
OPTIONAL_ROOTS = ("analysis", "scripts", "tests")


def local_files():
    out = set()
    for path in sorted(PROJECT.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(PROJECT)).replace("\\", "/")
        if ("__pycache__" in rel or rel.startswith("runs")
                or rel.startswith(".")):
            continue
        out.add(rel)
    return out


def main():
    listing = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if listing is None:
        raise SystemExit("usage: deployment_manifest.py <cluster_files.txt>")
    remote = {line.strip() for line in
              listing.read_text(encoding="utf-8-sig").splitlines()
              if line.strip()}
    local = local_files()

    def in_roots(name, roots):
        return any(name.startswith(root + "/") for root in roots)

    required_local = {n for n in local
                      if n in REQUIRED_EXACT or in_roots(n, CODE_ROOTS)}
    optional_local = {n for n in local if in_roots(n, OPTIONAL_ROOTS)}

    missing_required = sorted(required_local - remote)
    missing_optional = sorted(optional_local - remote)

    print(f"local files considered : {len(required_local) + len(optional_local)}")
    print(f"files present remotely : {len(remote)}")
    print()
    print(f"MISSING required ({len(missing_required)}):")
    for name in missing_required:
        print(f"  {name}")
    if not missing_required:
        print("  none")
    print()
    print(f"MISSING optional ({len(missing_optional)}):")
    for name in missing_optional:
        print(f"  {name}")
    if not missing_optional:
        print("  none")
    print()
    verdict = "COMPLETE" if not missing_required else "INCOMPLETE"
    print(f"deployment: {verdict}")
    return 0 if not missing_required else 1


if __name__ == "__main__":
    raise SystemExit(main())
