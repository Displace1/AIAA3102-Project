"""Compute the code fingerprint the same way freeze_all_tasks does.

Run on any host to prove the deployed copy is the revision being reported. The
digest covers exactly the files that can affect a result, so two hosts with the
same digest are running the same agent.
"""
import hashlib
import pathlib
import sys

HASHED = ["main.py", "superagent", "adapters", "configs"]


def main():
    root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    per_file = {}
    for relative in HASHED:
        target = root / relative
        files = ([target] if target.is_file()
                 else sorted(p for p in target.rglob("*.py")))
        for path in files:
            if "__pycache__" in path.parts:
                continue
            name = str(path.relative_to(root)).replace("\\", "/")
            per_file[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    digest = hashlib.sha256()
    for name in sorted(per_file):
        digest.update(name.encode("utf-8"))
        digest.update(per_file[name].encode("ascii"))
    print(f"{digest.hexdigest()}  {len(per_file)} files  {root}")


if __name__ == "__main__":
    main()
