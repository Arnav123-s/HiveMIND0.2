"""Checkpoint input names and manifest validation (no model or kernel code)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

# Backward-compatible default for callers of the original P3 loader. New
# exports must supply their own expected digest, not disable verification.
LEGACY_P3_SHA256 = "a6c84d2aab6c638c1f73d3a850466e259415996d91229e8fcf2391790e4f282f"


def checked_sha256(value, label="expected packed SHA-256"):
    if (not isinstance(value, str) or len(value) != 64
            or any(c not in "0123456789abcdefABCDEF" for c in value)):
        raise ValueError(f"{label} must be a 64-digit hexadecimal SHA-256")
    return value.lower()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path):
    """Read the training export summary JSON, not the scale file."""
    if path is None:
        return {}
    manifest = json.loads(Path(path).read_text())
    if not isinstance(manifest, dict):
        raise ValueError("export manifest must be a JSON object")
    manifest["packed_sha256"] = checked_sha256(
        manifest.get("packed_sha256"), "manifest packed_sha256")
    if "eval_slice_sha256" in manifest:
        manifest["eval_slice_sha256"] = checked_sha256(
            manifest["eval_slice_sha256"], "manifest eval_slice_sha256")
    if "held_bpb_final" in manifest:
        bpb = manifest["held_bpb_final"]
        if (isinstance(bpb, bool) or not isinstance(bpb, (int, float))
                or not math.isfinite(bpb) or bpb < 0):
            raise ValueError("manifest held_bpb_final must be finite and nonnegative")
    return manifest


def resolve_packed_sha256(explicit=None, manifest=None, *, default=LEGACY_P3_SHA256):
    """Resolve an externally supplied digest and reject conflicting inputs."""
    manifest_sha = (manifest or {}).get("packed_sha256")
    if explicit is not None:
        explicit = checked_sha256(explicit)
        if manifest_sha is not None and explicit != manifest_sha:
            raise ValueError("expected packed SHA-256 conflicts with the manifest")
        return explicit
    return manifest_sha if manifest_sha is not None else default


def directory_inputs(directory, prefix=None):
    """Resolve one export family; never silently mix p3 and p3b artifacts."""
    directory = Path(directory)
    suffix = "_packed_weights.bin"
    if prefix is None:
        candidates = sorted(p.name[:-len(suffix)] for p in directory.glob("*" + suffix)
                            if p.is_file())
        if len(candidates) != 1:
            raise ValueError(f"expected one packed export in {directory}, found {candidates}; "
                             "select one with --export-prefix")
        prefix = candidates[0]
    if not prefix or Path(prefix).name != prefix or prefix in (".", ".."):
        raise ValueError("export prefix must be a single filename prefix")

    def first_file(*suffixes):
        return next((p for s in suffixes
                     if (p := directory / f"{prefix}_{s}").is_file()), None)

    return {
        "prefix": prefix,
        "packed": directory / f"{prefix}{suffix}",
        "scales": directory / f"{prefix}_scales.json",
        "shared": first_file("fp32_tensors.npz", "state_dict.pt",
                             "shared_state.npz", "shared_state.pt"),
        "heldout": first_file("eval_slice.bin", "heldout.bin"),
        "manifest": first_file("summary.json"),
    }


# Original 5,000-step export. Pin the hash list too, so that replacing both a
# tensor file and its adjacent digest cannot silently change the benchmark.
P3B_HASHES = "f73f0600aebc82eeb6eea3d9f6953f2b3e7062b903bf0deb709e41b06f35078c"


def p3b_inputs(directory):
    """Verify the six S-W8 artifacts. Never execute the archived runner."""
    files = directory_inputs(directory, "p3b")
    hashes = Path(directory) / "p3b_hashes.txt"
    if sha256_file(hashes) != P3B_HASHES:
        raise ValueError("P3b hash list mismatch")
    expected = {name: digest for digest, name in
                (line.split() for line in hashes.read_text().splitlines())}
    for suffix in ("summary.json", "packed_weights.bin", "scales.json",
                   "fp32_tensors.npz", "eval_slice.bin", "run.py"):
        path = Path(directory) / ("p3b_" + suffix)
        if sha256_file(path) != expected[path.name]:
            raise ValueError(f"{path.name} SHA-256 mismatch")
    return files, read_manifest(files["manifest"])
