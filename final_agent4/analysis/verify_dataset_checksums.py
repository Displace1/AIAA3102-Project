"""Verify a dataset against the checksums recorded in its manifest.

Run on both hosts: the point of moving data to a deployment machine is that the
numbers computed there describe the same bytes. A silent truncation during
transfer is the failure mode this catches, and it would show up later as a
score difference attributed to the wrong cause.
"""
import hashlib
import json
import pathlib
import sys


def main():
    root = pathlib.Path(sys.argv[1])
    manifest = json.loads((root / "split_manifest.json").read_text(encoding="utf-8"))

    expected = manifest.get("data_sha256") or {}
    if not expected:
        raise SystemExit(f"no data_sha256 in {root / 'split_manifest.json'}")

    all_ok = True
    for name, want in sorted(expected.items()):
        path = root / "data" / name
        if not path.is_file():
            print(f"  {name:<12} MISSING")
            all_ok = False
            continue
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        status = "OK" if got == want else "MISMATCH"
        if got != want:
            all_ok = False
        print(f"  {name:<12} {status:<9} {got[:16]}  {path.stat().st_size:,} bytes")

    print(f"\n{'all checksums match' if all_ok else 'CHECKSUM PROBLEM'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
