"""Score-independent S-W9b stream selection from the unmodified S-W9 tree."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

REVISION = "758afd5ce9df98a731a51e9ec87cedd76290c8b7"
MANIFEST = "981870ef1299d8f8df017103563e0b2e57d5e3537f09e6162d4d587f44d5b569"
OLD_MANIFEST = "953300f6d8eb1e932775f40201dcbe958aeca6bba2420e8f6dd0b3799616a696"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_manifest(rows, expected):
    # Hash the exact bytes used by benchmark_p3.write_json and the filed manifests.
    if sha((json.dumps(rows, indent=2) + "\n").encode()) != expected:
        raise ValueError("unexpected stream manifest")


def independent(data, excluded):
    # Every common 128-byte run contains an aligned 64-byte chunk.
    return not any(data[i:i+64] in old for i in range(0, 2048, 64) for old in excluded)


def select(root, heldout, previous, formats):
    """Take the first 100 eligible files in path hash order. No scores enter selection."""
    check_manifest(previous, OLD_MANIFEST)
    tree = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", REVISION],
                                   cwd=root, text=True).splitlines()
    blocked = {row["file"] for row in previous}.union(*formats.values())
    excluded = [heldout.read_bytes()]
    excluded.extend((root / p).read_bytes() for p in tree if "readme" in p.lower())
    excluded.extend(b"".join((root / f).read_bytes() for f in group) for group in formats.values())
    excluded.extend((root / row["file"]).read_bytes() for row in previous)
    # Exclude mutable coordination logs and benchmark/trainer implementation files.
    rows = []
    for path in sorted(tree, key=lambda p: sha(p.encode())):
        if (path in blocked or "readme" in path.lower() or Path(path).name == "AGENTS.md"
                or "heldout" in path.lower() or path == "tests/test_update_store.py"
                or path.startswith(("bench/cpu/", "training/experiments/", "training/evals/", "tests/data/"))):
            continue
        raw = (root / path).read_bytes()
        if len(raw) < 2049 or b"\x00" in raw:
            continue
        original = subprocess.check_output(["git", "show", f"{REVISION}:{path}"], cwd=root)
        if raw != original:
            raise ValueError(f"modified source: {path}")
        for offset in range((len(raw) - 2049) // 2, -1, -64):
            data = raw[offset:offset+2049]
            if not independent(data, excluded):
                continue
            # Also prevent 128-byte repetitions between training and the local probe.
            if any(data[i:i+64] in data[1024:] for i in range(0, 1024, 64)):
                continue
            rows.append(dict(file=path, offset=offset, sha256=sha(data),
                             train_sha256=sha(data[:1025]), probe_sha256=sha(data[1024:])))
            excluded.append(data)
            break
        if len(rows) == 100:
            check_manifest(rows, MANIFEST)
            return rows
    raise ValueError("need 100 independent files")
