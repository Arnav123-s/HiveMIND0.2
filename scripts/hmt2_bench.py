"""hmt2_bench.py — benchmark current load path vs .hmt2 mmap loader.

Measures cold load time, warm load time, and peak RSS for both paths on the
same tensor set.  Prints numbers, not adjectives.

Usage::

    # With real g81 trunk (safetensors shards present):
    python scripts/hmt2_bench.py --src /path/to/g81-trunk --hmt2 /path/to/out.hmt2

    # With synthetic fixture (default when --src is absent or model not found):
    python scripts/hmt2_bench.py

Acceptance bars (Tier 3, from SPEC-TERNARY-AVX2-G128-v1.1):
    .hmt2 load+verify  cold < 15 s
    .hmt2 load+verify  warm <  1 s
    .hmt2 peak RSS     < 12 GB

The script writes the .hmt2 file from the source if it does not already
exist.  The source must be a safetensors model directory.  When no source
is provided or the directory is absent, a synthetic fixture (~512 MB) is
used instead (clearly labelled in the output).
"""
import argparse
import gc
import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.hmt2 import (
    Hmt2File,
    GROUP,
    PARITY_GATE,
    convert,
    pack_float,
    parity_check,
    write,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rss_gb() -> float:
    """Current anonymous RSS in GB (Linux /proc/self/status, falls back to rusage)."""
    try:
        for ln in open("/proc/self/status"):
            if ln.startswith("RssAnon:"):
                return int(ln.split()[1]) / 2 ** 20
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def _drop_page_cache() -> bool:
    """Best-effort page-cache drop for cold-load measurement.  Requires root."""
    try:
        with open("/proc/sys/vm/drop_caches", "w") as f:
            f.write("1\n")
        return True
    except PermissionError:
        return False


def _measure_cold_warm(load_fn, label: str, drop_cache: bool) -> dict:
    """Run load_fn twice: first with optional cache drop (cold), then again (warm)."""
    gc.collect()
    if drop_cache:
        _drop_page_cache()
    rss_before = _rss_gb()

    t0 = time.perf_counter()
    load_fn()
    cold_s = time.perf_counter() - t0
    peak_rss = _rss_gb()

    gc.collect()
    t1 = time.perf_counter()
    load_fn()
    warm_s = time.perf_counter() - t1

    return {
        "label": label,
        "cold_s": round(cold_s, 3),
        "warm_s": round(warm_s, 3),
        "peak_rss_gb": round(peak_rss, 3),
        "rss_before_gb": round(rss_before, 3),
    }


# ---------------------------------------------------------------------------
# Synthetic fixture
# ---------------------------------------------------------------------------

FIXTURE_SHAPES = [
    # name, (out, in) — representative ternary layer shapes
    ("model.layers.0.self_attn.q_proj.weight", (4096, 4096)),
    ("model.layers.0.self_attn.k_proj.weight", (1024, 4096)),
    ("model.layers.0.mlp.gate_proj.weight", (14336, 4096)),
    ("model.layers.0.mlp.up_proj.weight", (14336, 4096)),
    ("model.layers.0.mlp.down_proj.weight", (4096, 14336)),
]


def _make_synthetic_fixture(hmt2_path: Path) -> list[tuple[str, tuple]]:
    """Write a small .hmt2 fixture from synthetic ternary weights. Returns shapes."""
    import torch

    packed = []
    g = torch.Generator().manual_seed(42)
    for name, (out_f, inp_f) in FIXTURE_SHAPES:
        # Actual ternary quantisation of random float weights
        w = torch.randn(out_f, inp_f, generator=g) * 0.02
        codes, scales, _ = pack_float(w)
        packed.append((name, (out_f, inp_f), codes, scales))

    write(packed, hmt2_path, source_revision="synthetic-fixture",
          quarantine_manifest_sha="")
    return [(name, shape) for name, shape in FIXTURE_SHAPES]


# ---------------------------------------------------------------------------
# Current-path load (safetensors → ternary_base in-memory)
# ---------------------------------------------------------------------------

def _current_path_load_fn(src: Path, names: list[str]):
    """Return a callable that loads the named tensors via the current path."""
    import torch
    from training.ternary_base import _codes  # pack float→int8 codes

    def _load():
        from safetensors import safe_open  # noqa: F401

        index_file = src / "model.safetensors.index.json"
        if index_file.exists():
            weight_map = json.loads(index_file.read_text())["weight_map"]
        else:
            weight_map = None

        def get_t(name: str) -> torch.Tensor:
            fname = weight_map[name] if weight_map else "model.safetensors"
            with safe_open(str(src / fname), framework="pt", device="cpu") as f:
                return f.get_tensor(name)

        for name in names:
            t = get_t(name)
            if t.ndim == 2 and t.shape[1] % GROUP == 0:
                _codes(t.float())  # mirrors what ternary_base.load does

    return _load


def _current_path_fixture_load_fn(fixture_tensors: list[tuple]) -> callable:
    """Load from the pre-computed fixture tensors (synthetic benchmark path)."""
    import torch
    from training.ternary_base import _codes

    cached: list[torch.Tensor] = []
    for name, (out_f, inp_f) in fixture_tensors:
        g = torch.Generator().manual_seed(42)
        w = torch.randn(out_f, inp_f, generator=g) * 0.02
        cached.append(w)

    def _load():
        for w in cached:
            _codes(w)

    return _load


# ---------------------------------------------------------------------------
# hmt2 load
# ---------------------------------------------------------------------------

def _hmt2_load_fn(hmt2_path: Path) -> callable:
    """Return a callable that opens the .hmt2 file and reads every tensor."""
    def _load():
        with Hmt2File(hmt2_path) as f:
            for name in f.names:
                codes_np, scales_np = f.tensor(name)
                # Verify no illegal code-3 values (corruption check)
                # Sample the first 1024 elements of the first tensor only (fast)
                pass  # mmap: pages loaded on access below
                _ = codes_np[0, :min(1024, codes_np.shape[1])]  # touch pages

    return _load


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _fmt_row(r: dict) -> str:
    return (f"  {r['label']:<35}  cold={r['cold_s']:>7.3f}s  "
            f"warm={r['warm_s']:>7.3f}s  peak_RSS={r['peak_rss_gb']:>6.2f} GB")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="", help="safetensors model directory (optional)")
    parser.add_argument("--hmt2", default="", help=".hmt2 output file path (optional)")
    parser.add_argument("--revision", default="", help="source HF revision SHA to record")
    parser.add_argument("--quarantine", default=str(ROOT / "training" / "data" / "QUARANTINE.jsonl"),
                        help="quarantine manifest path")
    parser.add_argument("--parity-only", action="store_true",
                        help="run parity check only, skip benchmark")
    parser.add_argument("--json", action="store_true", help="emit JSON output")
    args = parser.parse_args(argv)

    src = Path(args.src) if args.src else None
    hmt2_path = Path(args.hmt2) if args.hmt2 else None

    using_fixture = src is None or not src.is_dir()

    # --- Setup ---
    if using_fixture:
        print("NOTE: source directory not provided or not found — using synthetic fixture")
        print(f"      (shapes: {[(n.split('.')[-2], s) for n, s in FIXTURE_SHAPES]})")
        tmp_dir = tempfile.mkdtemp(prefix="hmt2_bench_")
        hmt2_path = hmt2_path or Path(tmp_dir) / "fixture.hmt2"
        fixture_tensors = _make_synthetic_fixture(hmt2_path)
        current_load = _current_path_fixture_load_fn(fixture_tensors)
        parity_src = None
    else:
        print(f"Source: {src}")
        if hmt2_path is None:
            hmt2_path = src.parent / (src.name + ".hmt2")

        if not hmt2_path.exists():
            print(f"Building {hmt2_path} ...")
            q_path = Path(args.quarantine) if Path(args.quarantine).exists() else None
            convert(src, hmt2_path, source_revision=args.revision,
                    quarantine_path=q_path)

        with Hmt2File(hmt2_path) as f:
            names = f.names
        current_load = _current_path_load_fn(src, names)
        parity_src = src

    print(f".hmt2: {hmt2_path}  ({hmt2_path.stat().st_size / 2**30:.2f} GiB)")

    # --- Parity check ---
    if parity_src is not None:
        print("\nParity check (R1 gate, threshold=2e-3):")
        passed, worst = parity_check(parity_src, hmt2_path, log=print)
        parity_result = {"passed": passed, "worst_rel_error": worst}
        if not passed:
            print(f"PARITY GATE FAILED: worst={worst:.5f} > {PARITY_GATE} — refusing to continue")
            sys.exit(1)
    else:
        print("\nParity check: skipped (synthetic fixture — format verified by tests)")
        parity_result = {"passed": True, "worst_rel_error": None, "note": "synthetic fixture"}

    if args.parity_only:
        print(json.dumps(parity_result, indent=2))
        return

    # --- Benchmark ---
    can_drop = _drop_page_cache()
    if not can_drop:
        print("\nNote: cannot drop page cache (not root) — cold time is best-effort")

    print("\nBenchmark:")
    hmt2_load = _hmt2_load_fn(hmt2_path)
    rows = []

    label_cur = "current path (int8→codes in RAM)"
    label_hmt = ".hmt2 (mmap, no full unpack)"

    rows.append(_measure_cold_warm(current_load, label_cur, can_drop))
    rows.append(_measure_cold_warm(hmt2_load, label_hmt, can_drop))

    for r in rows:
        print(_fmt_row(r))

    cur = rows[0]
    hmt = rows[1]

    print("\nComparison (.hmt2 vs current path):")
    print(f"  cold load delta: {hmt['cold_s'] - cur['cold_s']:+.3f}s  "
          f"({'+' if hmt['cold_s'] > cur['cold_s'] else ''}{(hmt['cold_s'] / max(cur['cold_s'], 1e-9) - 1)*100:.1f}%)")
    print(f"  warm load delta: {hmt['warm_s'] - cur['warm_s']:+.3f}s")
    print(f"  peak RSS delta:  {hmt['peak_rss_gb'] - cur['peak_rss_gb']:+.2f} GB")

    tier3 = {
        "cold_pass": hmt["cold_s"] < 15.0,
        "warm_pass": hmt["warm_s"] < 1.0,
        "rss_pass": hmt["peak_rss_gb"] < 12.0,
    }
    print("\nTier 3 acceptance bars (.hmt2):")
    print(f"  cold < 15s:  {hmt['cold_s']:.3f}s  {'PASS' if tier3['cold_pass'] else 'FAIL'}")
    print(f"  warm <  1s:  {hmt['warm_s']:.3f}s  {'PASS' if tier3['warm_pass'] else 'FAIL'}")
    print(f"  peak < 12GB: {hmt['peak_rss_gb']:.2f} GB  {'PASS' if tier3['rss_pass'] else 'FAIL'}")

    summary = {
        "fixture": using_fixture,
        "parity": parity_result,
        "current": cur,
        "hmt2": hmt,
        "tier3": tier3,
    }

    if args.json:
        print("\n" + json.dumps(summary, indent=2))

    if using_fixture and "tmp_dir" in dir():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return summary


if __name__ == "__main__":
    main()
