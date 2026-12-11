"""Seal/verify the immutable release. Manifest seals a *prior* code commit.

The manifest cannot contain its own Git commit or hash. implementation_commit
therefore names the complete immutable implementation tree from before adding
mask.bin/manifest.json. An independently recorded manifest SHA seals the release.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import subprocess

from common import (ROOT, DESIGN_SHA, SPEC_SHA, PIN, MASK_SHA, DEVELOPMENT, TARGET,
                    Invalid, digest, sha, json_bytes, read_json, require,
                    verify_runtime, verify_reference, producer, write_new)
from projector import pack_observation

CHECKER_FILES = ("checker/__init__.py", "checker/verifier.py", "checker/client.py",
                 "projector.py", "common.py", "release.py",
                 "runtime.lock.json", "requirements.lock")
# notebook is at the repo root, matching the earlier R5 notebook convention.
MEASUREMENT_FILES = ("design.md", "build-spec.md", "reference/pins.json",
                     "evidence.py", "truthset_builder.py", "truth_audit.py",
                     "decision.py", "score_runner.py", "budget.py",
                     "measure.py", "acceptance.py", "README.md",
                     "../r5-next-measurement.ipynb")


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def verify_upstream():
    pins = verify_reference()
    full_pin = _git("rev-parse", PIN + "^{commit}").decode().strip()
    require(full_pin == PIN, "wrong reference commit object")
    notebook = json.loads(_git("show", f'{pins["repaired_notebook_commit"]}:r5-notebook.ipynb'))
    assignments = ast.parse("".join(notebook["cells"][3]["source"]))
    frozen = next(ast.literal_eval(node.value) for node in assignments.body
                  if isinstance(node, ast.Assign) and
                  any(isinstance(t, ast.Name) and t.id == "SOURCE_HASHES" for t in node.targets))
    require(frozen == pins["source_hashes"], "source pins differ from repaired notebook")
    for path, expected in frozen.items():
        require(sha(_git("show", f"{PIN}:{path}")) == expected,
                f"upstream commit hash mismatch: {path}")
    require(digest(ROOT / "design.md") == DESIGN_SHA, "frozen design changed")
    require(digest(ROOT / "build-spec.md") == SPEC_SHA, "build spec changed")
    source = "".join(json.loads((ROOT.parent / "r5-next-measurement.ipynb")
                                 .read_bytes())["cells"][0]["source"]).encode("utf-8")
    require(source == (ROOT / "design.md").read_bytes(), "notebook top cell differs from design")
    return pins


def build_mask():
    stream = producer()
    counts = [0] * 1024
    n = 0
    used = []
    for seed in DEVELOPMENT:
        learning, _, _ = stream.Stream(seed).events(0)
        for e in learning:
            if (e.label, e.subtype, e.inhibitory) == (0, 0, False):
                n += 1
                used.append(e.x.seed)
                payload = pack_observation(e.x)
                for w in range(1024):
                    counts[w] += (payload[w // 8] >> (w % 8)) & 1
    require(n == 48 and len(set(used)) == 48, "wrong development cases")
    wires = sorted(range(1024), key=lambda w: (-counts[w], w))[:16]
    mask = bytearray(128)
    for w in wires:
        mask[w // 8] |= 1 << (w % 8)
    frozen = bytes(mask)
    require(sha(frozen) == MASK_SHA, "development mask does not match frozen digest")
    return frozen, wires


def make_manifest(commit):
    verify_runtime(producer=True)
    pins = verify_upstream()
    require(len(commit) == 40 and all(c in "0123456789abcdef" for c in commit) and
            _git("rev-parse", commit+"^{commit}").decode().strip() == commit,
            "full implementation commit required")
    files = (*CHECKER_FILES, *MEASUREMENT_FILES,
             *("reference/" + p for p in pins["source_hashes"]))
    file_hashes = {}
    repo = ROOT.parent
    for p in files:
        path = (ROOT / p).resolve()
        rel = path.relative_to(repo).as_posix()
        expected = sha(_git("show", f"{commit}:{rel}"))
        require(digest(path) == expected, f"file differs from implementation commit: {p}")
        file_hashes[p] = expected
    mask, wires = build_mask()
    manifest = {
        "schema_version": "r5v1", "implementation_commit": commit,
        "readout_commit": PIN, "repaired_notebook_commit": pins["repaired_notebook_commit"],
        "source_hashes": pins["source_hashes"],
        "design_sha256": DESIGN_SHA, "build_spec_sha256": SPEC_SHA,
        "runtime": read_json(ROOT / "runtime.lock.json"),
        "runtime_lock_sha256": digest(ROOT / "runtime.lock.json"),
        "dependency_lock_sha256": digest(ROOT / "requirements.lock"),
        "files": file_hashes, "checker_files": list(CHECKER_FILES),
        "predicate_id": "admissible-as-unrelated/affirmative-class0-subtype0/r5v1",
        "target_context": TARGET, "offer": "unrelated",
        "observation": {"wires": 1024, "bytes": 128, "layout": "wire w: byte w//8, bit w%8 (LSB-first)"},
        "decision": {"admit_byte": 1, "reject_byte": 0, "reject_at_or_above": 12,
                     "stateless": True, "errors_are_not_decisions": True},
        "model": {"file": "checker/mask.bin", "bytes": 128, "sha256": MASK_SHA,
                  "wire_ids": wires, "development_seeds": list(DEVELOPMENT),
                  "learning_examples": 48, "ranking": "count descending; wire ID ascending"},
        "resources": {"threads": 1, "gpu_hours": 0, "incremental_peak_max_bytes": 64 * 1024**2,
                      "integrated_peak_strictly_below_bytes": 10_000_000_000},
    }
    return mask, json_bytes(manifest)


def verify_release(expected_sha, *, full=True):
    verify_runtime(producer=full)
    path = ROOT / "checker/manifest.json"
    require(len(expected_sha) == 64 and digest(path) == expected_sha, "manifest seal mismatch")
    m = read_json(path)
    require(m["schema_version"] == "r5v1" and m["readout_commit"] == PIN and
            m["design_sha256"] == DESIGN_SHA and m["build_spec_sha256"] == SPEC_SHA and
            m["target_context"] == TARGET and m["decision"]["reject_at_or_above"] == 12 and
            m["model"]["sha256"] == MASK_SHA and m["model"]["bytes"] == 128 and
            m["observation"]["bytes"] == 128, "unsupported release contract")
    require(digest(ROOT / "checker/mask.bin") == MASK_SHA, "frozen mask hash mismatch")
    require(tuple(m["checker_files"]) == CHECKER_FILES, "checker dependency set mismatch")
    files = m["files"] if full else CHECKER_FILES
    for name in files:
        require(digest(ROOT / name) == m["files"][name], f"implementation hash mismatch: {name}")
    require(m["runtime"] == read_json(ROOT / "runtime.lock.json") and
            m["runtime_lock_sha256"] == digest(ROOT / "runtime.lock.json") and
            m["dependency_lock_sha256"] == digest(ROOT / "requirements.lock"),
            "runtime lock mismatch")
    if full:
        require(verify_reference()["source_hashes"] == m["source_hashes"], "producer pins mismatch")
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--implementation-commit", required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="New directory for mask.bin and manifest.json (never overwrites)")
    args = parser.parse_args()
    mask, manifest = make_manifest(args.implementation_commit)
    args.output.mkdir(parents=True, exist_ok=True)
    write_new(args.output / "mask.bin", mask, 0o644)
    write_new(args.output / "manifest.json", manifest, 0o644)
    print("mask SHA-256:", sha(mask))
    print("manifest SHA-256:", sha(manifest))


if __name__ == "__main__":
    main()
