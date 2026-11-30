#!/usr/bin/env python3
"""Which cluster files differ from the manifest the cluster run itself wrote?

`freeze_official.py` records a sha256 for every file under HASHED_PATHS
(main.py, superagent, adapters, configs) and derives one digest over them. Two
runs of the same code must produce the same digest, so a difference between the
local digest and the cluster digest means different source, not different data.

This checks the cluster copy against its own manifest first: if the files
changed after the run started, the results describe code that no longer exists
there. Only then is it worth asking which file differs from the local copy.
"""
import hashlib
import json
import pathlib
import sys

PROJECT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
RECORD = PROJECT / "analysis" / "freeze_record_cluster.json"

record = json.loads(RECORD.read_text(encoding="utf-8"))
manifest = record["per_file_sha256"]
print(f"manifest files : {len(manifest)}")
print(f"manifest digest: {record['code_sha256']}")

changed, missing = [], []
for name, expected in sorted(manifest.items()):
    path = PROJECT / name
    if not path.is_file():
        missing.append(name)
        continue
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        changed.append(name)

print(f"missing on disk now : {missing if missing else 'none'}")
print(f"changed since the run: {changed if changed else 'none'}")

# Recompute the digest the way freeze_official.py does, to prove the manifest
# and the digest agree (a mismatch would mean the record itself is corrupt).
digest = hashlib.sha256()
for name in sorted(manifest):
    digest.update(name.encode("utf-8"))
    digest.update(manifest[name].encode("ascii"))
print(f"recomputed digest  : {digest.hexdigest()}")
print(f"self-consistent    : {digest.hexdigest() == record['code_sha256']}")

# Extra files present on the cluster but absent from the manifest: any *.py
# under the hashed roots that the run did not see.
roots = ["superagent", "adapters", "configs"]
extra = []
for root in roots:
    for path in sorted((PROJECT / root).rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = str(path.relative_to(PROJECT))
        if rel not in manifest:
            extra.append(rel)
main_py = PROJECT / "main.py"
if main_py.is_file() and "main.py" not in manifest:
    extra.append("main.py")
print(f"extra files not hashed: {extra if extra else 'none'}")
