"""Control 3: loader-independent weight-space cross-check.

Shares NO code path with the measuring loader in jsd_clone_check.py.
No imports from jsd_clone_check, ternary_base, load_backbone, adapter_params,
read_adapter, activate_cell, encode_prompt, answer_logits, or pair_token_metrics.

Steps:
  1. Download each of the four role-cell safetensors from the pinned store
     revision, using huggingface_hub directly.
  2. Verify SHA-256 with hashlib directly (not via verify_store.sha).
     Expected digests are hard-coded from manifests/r1-files.json at the
     store revision 71f3b5baad9042e785bca254e0190cbebb7de60f.
  3. Load each file with safetensors.torch.load_file (plain; not via read_adapter).
  4. For every LoRA projection (keys ending in .lora_A.weight / .lora_B.weight),
     compute delta_W = (alpha / r) * B @ A  with alpha=32, r=16 → scale=2.0.
  5. For each of the six cell pairs:
       frobenius_sum: Σ_proj ||delta_W_left - delta_W_right||_F
       cosine_mean  : mean per-projection (1 − cosine_similarity)
  6. If <out>/results.json exists and is MEASURED, check that the Frobenius
     ranking of the six pairs agrees with the JSD median ranking:
       − Kendall tau-b of the two orderings must be ≥ 0 (no systematic inversion)
       − Any pair whose JSD calls CLONES (≤ 0.0001 bits) must not rank last in
         Frobenius distance (a CLONES pair far apart in weight space voids the run)
     If results.json is absent or NOT MEASURED, the cross-check is skipped and
     the receipt says ordering_cross_check: "skipped — no measured JSD results".

Usage (run after the main jsd_clone_check.py pass):
    python scripts/ctrl_weight_space.py [--out DIR] [--cache-dir DIR]

Writes:
    <out>/ctrl_weight_space.json
"""
import argparse
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STORE          = "asrinna118/hivemind-cells"
STORE_REVISION = "71f3b5baad9042e785bca254e0190cbebb7de60f"
LORA_ALPHA     = 32.0
LORA_RANK      = 16.0
DELTA_SCALE    = LORA_ALPHA / LORA_RANK   # 2.0 for g81 rank-16 alpha-32 adapters
CLONE_THRESHOLD_BITS = 1e-4

CELLS = ("g81sources", "g81code", "g81data", "g81words")

# SHA-256 of the four role-cell safetensors at STORE_REVISION.
# Hard-coded from manifests/r1-files.json (scripts/verify_store.py::expected()).
# This control never calls verify_store; it verifies independently.
EXPECTED_SHA256 = {
    "g81/t80.g81sources.safetensors": "7e9c338acf013af5636a3f177e9075467182e4a76ce21cb11a6b36cba1a828d9",
    "g81/t80.g81code.safetensors":    "718256182dd142955b37276acf8113601cbb42420b3a3f939ee5737c0c3d56bd",
    "g81/t80.g81data.safetensors":    "e0d45aa07ba386c8bf84eb2d7d7930e47a7013d2458b2fcb9118a1310256886a",
    "g81/t80.g81words.safetensors":   "8c18b1413d25291ef32536d75b43504c3a2ae0bccf1ddf73cb1976c74bc866af",
}


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write(path, obj):
    tmp = path.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(obj, indent=2) + "\n")
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _kendall_tau_b(xs, ys):
    """Kendall tau-b for two equal-length sequences with possible ties."""
    n = len(xs)
    con = dis = t_x = t_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0 and dy == 0:
                t_x += 1
                t_y += 1
            elif dx == 0:
                t_x += 1
            elif dy == 0:
                t_y += 1
            elif (dx > 0) == (dy > 0):
                con += 1
            else:
                dis += 1
    denom_sq = (con + dis + t_x) * (con + dis + t_y)
    if denom_sq == 0:
        return 0.0
    import math
    return (con - dis) / math.sqrt(denom_sq)


def run(args):
    path = args.out / "ctrl_weight_space.json"
    result = {
        "status": "NOT MEASURED", "blocker": "startup",
        "control": "weight_space",
        "store": STORE, "store_revision": STORE_REVISION,
        "delta_scale": DELTA_SCALE,
        "pairs": [],
        "ordering_cross_check": None,
        "kendall_tau_b": None,
    }
    _write(path, result)

    def stage(name):
        result["blocker"] = f"interrupted during {name}"
        _write(path, result)

    try:
        import torch
        from safetensors.torch import load_file
        from huggingface_hub import hf_hub_download

        # ── 1. Download and SHA-verify each cell ─────────────────────────────
        raw_factors = {}   # cell_name → {proj_key: {"A": tensor, "B": tensor}}
        store_receipts = {}

        for cell in CELLS:
            store_path = f"g81/t80.{cell}.safetensors"
            stage(f"download and verify {store_path}")
            expected = EXPECTED_SHA256.get(store_path)
            if not expected:
                raise ValueError(f"no expected SHA-256 for {store_path} in EXPECTED_SHA256")

            local = Path(hf_hub_download(
                repo_id=STORE, revision=STORE_REVISION, repo_type="model",
                filename=store_path, cache_dir=str(args.cache_dir),
                token=os.environ.get("HF_TOKEN"),
            ))
            actual = _sha256(local)
            if actual != expected:
                raise ValueError(
                    f"SHA-256 mismatch for {store_path}: {actual} != {expected}"
                )
            store_receipts[store_path] = {"expected_sha256": expected, "sha256": actual}

            # ── 2. Load directly with safetensors — no read_adapter ──────────
            stage(f"load factors for {cell}")
            tensors = load_file(str(local), device="cpu")

            # Group by projection prefix: strip .lora_A.weight / .lora_B.weight
            projections = {}
            for key, tensor in tensors.items():
                if key.endswith(".lora_A.weight"):
                    proj = key[: -len(".lora_A.weight")]
                    projections.setdefault(proj, {})["A"] = tensor.float()
                elif key.endswith(".lora_B.weight"):
                    proj = key[: -len(".lora_B.weight")]
                    projections.setdefault(proj, {})["B"] = tensor.float()

            if not projections:
                raise ValueError(f"{cell}: no lora_A/lora_B keys found in safetensors file")
            incomplete = [p for p, d in projections.items() if "A" not in d or "B" not in d]
            if incomplete:
                raise ValueError(f"{cell}: incomplete A/B pairs for projections: {incomplete}")
            raw_factors[cell] = projections

        # All cells must expose the same set of projections for a valid comparison.
        proj_sets = {cell: set(raw_factors[cell]) for cell in CELLS}
        reference_projs = proj_sets[CELLS[0]]
        for cell in CELLS[1:]:
            if proj_sets[cell] != reference_projs:
                raise ValueError(
                    f"projection key mismatch: {CELLS[0]} has {len(reference_projs)} "
                    f"but {cell} has {len(proj_sets[cell])}"
                )
        projs_sorted = sorted(reference_projs)
        result["projection_count"] = len(projs_sorted)

        # ── 3. Compute delta_W = scale * B @ A per cell per projection ────────
        stage("delta_W computation")
        delta_w = {}   # cell → list of flattened delta_W tensors (one per projection)
        with torch.no_grad():
            for cell in CELLS:
                dws = []
                for proj in projs_sorted:
                    A = raw_factors[cell][proj]["A"]   # shape: (rank, in_features)
                    B = raw_factors[cell][proj]["B"]   # shape: (out_features, rank)
                    if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[1]:
                        raise ValueError(
                            f"{cell}/{proj}: unexpected A/B shapes {A.shape} / {B.shape}"
                        )
                    dW = DELTA_SCALE * (B @ A)         # shape: (out_features, in_features)
                    if not torch.isfinite(dW).all():
                        raise ValueError(f"{cell}/{proj}: non-finite delta_W")
                    dws.append(dW.view(-1))             # flatten for cosine / frobenius
                delta_w[cell] = dws

        # ── 4. Pairwise distances across the six pairs ────────────────────────
        stage("pairwise distance computation")
        pair_records = []
        with torch.no_grad():
            for left, right in itertools.combinations(CELLS, 2):
                frob_sum = 0.0
                cos_sum  = 0.0
                for dw_l, dw_r in zip(delta_w[left], delta_w[right]):
                    diff        = dw_l - dw_r
                    frob_sum   += diff.norm(p=2).item()
                    dot         = (dw_l * dw_r).sum()
                    norm_l      = dw_l.norm(p=2)
                    norm_r      = dw_r.norm(p=2)
                    if norm_l.item() == 0.0 or norm_r.item() == 0.0:
                        cos_dist = 0.0 if norm_l.item() == norm_r.item() == 0.0 else 1.0
                    else:
                        cos_dist = (1.0 - (dot / (norm_l * norm_r)).clamp(-1.0, 1.0)).item()
                    cos_sum    += cos_dist

                n_proj = len(delta_w[left])
                pair_records.append({
                    "cells": [left, right],
                    "frobenius_sum": frob_sum,
                    "cosine_mean": cos_sum / n_proj,
                })

        result["pairs"]          = pair_records
        result["store_receipts"] = store_receipts

        # ── 5. Ordering cross-check against JSD results ───────────────────────
        stage("ordering cross-check")
        jsd_path = args.out / "results.json"
        if not jsd_path.exists():
            result["ordering_cross_check"] = "skipped — no results.json in --out directory"
        else:
            try:
                jsd_data = json.loads(jsd_path.read_text())
            except Exception as exc:
                result["ordering_cross_check"] = f"skipped — results.json unreadable: {exc}"
                jsd_data = None

            if jsd_data and jsd_data.get("status") != "MEASURED":
                result["ordering_cross_check"] = (
                    f"skipped — results.json status is {jsd_data.get('status')!r}, not MEASURED"
                )
            elif jsd_data:
                # Build a dict: frozenset({left,right}) → jsd_median
                jsd_by_pair = {
                    frozenset(pair["cells"]): pair["median_jsd_bits"]
                    for pair in jsd_data.get("pairs", [])
                }
                frob_by_pair = {
                    frozenset(rec["cells"]): rec["frobenius_sum"]
                    for rec in pair_records
                }
                common = set(jsd_by_pair) & set(frob_by_pair)
                if len(common) != 6:
                    raise ValueError(
                        f"only {len(common)}/6 pairs appear in both results.json and weight-space output"
                    )
                pairs_sorted = sorted(common, key=lambda p: frozenset(p))
                jsd_vals  = [jsd_by_pair[p]  for p in pairs_sorted]
                frob_vals = [frob_by_pair[p] for p in pairs_sorted]

                tau = _kendall_tau_b(jsd_vals, frob_vals)
                result["kendall_tau_b"] = tau

                # Check: any pair with JSD ≤ floor must not rank last in Frobenius
                max_frob_pair = max(common, key=lambda p: frob_by_pair[p])
                clone_pairs   = {p for p in common if jsd_by_pair[p] <= CLONE_THRESHOLD_BITS}
                if clone_pairs and max_frob_pair in clone_pairs:
                    raise ValueError(
                        f"ordering void: pair {set(max_frob_pair)} has JSD "
                        f"{jsd_by_pair[max_frob_pair]:.6e} bits (≤ floor) "
                        f"but ranks last (most distant) in Frobenius — "
                        f"CLONES verdict contradicted by weight space"
                    )
                if tau < 0:
                    raise ValueError(
                        f"ordering void: Kendall tau-b = {tau:.4f} < 0 — "
                        f"JSD and Frobenius orderings are systematically inverted"
                    )
                result["ordering_cross_check"] = (
                    f"PASS — Kendall tau-b = {tau:.4f}; "
                    f"no CLONES pair ranks last in Frobenius"
                )
                print(
                    f"PASS — ordering cross-check: Kendall tau-b = {tau:.4f}  "
                    f"(CLONES pairs checked: {len(clone_pairs)})"
                )

        result.update(status="PASS", blocker=None)
        _write(path, result)
        print(
            f"PASS — weight-space check: {len(pair_records)} pairs computed; "
            f"frobenius range [{min(r['frobenius_sum'] for r in pair_records):.6g}, "
            f"{max(r['frobenius_sum'] for r in pair_records):.6g}]"
        )
        return 0

    except Exception as exc:
        result["blocker"] = (
            f"{result['blocker'].removeprefix('interrupted during ')}: "
            f"{type(exc).__name__}: {exc}"
        )
        print(f"FAIL — {result['blocker']}", file=sys.stderr)
        try:
            _write(path, result)
        except Exception:
            pass
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",       type=Path,
                        default=ROOT / "runs" / "jsd_clone_check")
    parser.add_argument("--cache-dir", type=Path,
                        default=ROOT / "runs" / "jsd_clone_check_store")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
        with (args.out / ".ctrl_weight_space.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run(args)
    except (ImportError, OSError) as exc:
        print(f"NOT MEASURED — {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
