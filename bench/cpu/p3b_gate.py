"""Verify the pinned P3b export and measure automatic and forced CPU paths on the same 130,816 targets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from checkpoint_inputs import sha256_file
from cpu_steal import elapsed, snapshot
from portable import executable_path

HASHES = {
    "p3b_packed_weights.bin": "6fe8152f81b45f0b2d89950a6236c527bcb3728ff079f2bdc0e3b3bd7cf88dfe",
    "p3b_scales.json": "74f3fcb797a05ceb377b01f311f67017c73f5e0adf24909a3e909f5f9d8ab824",
    "p3b_fp32_tensors.npz": "e47617067f5ab5dfa9c7277bf500a057b737d8977621e57c0d96dc1960e3a4c3",
    "p3b_eval_slice.bin": "01b4911466cbbd52eeae16865babfc6327d4e71473634f7c506e0134d140b58c",
}
REFERENCE = 2.170342976457641  # P3b held_bpb_final (unrounded)
BACKENDS = {"scalar": "scalar_fallback", "avx512": "avx512_vpopcntdq",
            "avx2": "avx2", "neon": "neon"}


def available(host):
    return ["scalar"] + [b for b in ("avx512", "avx2", "neon")
                         if host["has_avx512_vpopcntdq" if b == "avx512" else "has_" + b]]


BLOCKS, SHARD = 256, 8


def prepare(export, shared):
    for name, expected in HASHES.items():
        if sha256_file(export / name) != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
    # Same HMP3SH01 layout as pytorch_ref.export_shared_fp32, without loading PyTorch.
    keys = ["tok.weight"] + [
        f"blocks.{i}.ln{ln}.{param}" for i in range(12)
        for ln in (1, 2) for param in ("weight", "bias")
    ] + ["lnf.weight", "lnf.bias"]
    with np.load(export / "p3b_fp32_tensors.npz", allow_pickle=False) as state, shared.open("wb") as f:
        f.write(b"HMP3SH01" + struct.pack("<5I", 256, 768, 12, 12, 512))
        for key in keys:
            value = state[key]
            shape = (256, 768) if key == "tok.weight" else (768,)
            if value.dtype != np.float32 or value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid tensor {key}")
            f.write(value.tobytes())


def summarize(rows):
    rows = sorted(rows, key=lambda r: r["held_out_bpb_offset"])
    offsets = [r["held_out_bpb_offset"] for r in rows]
    if offsets != list(range(0, BLOCKS, SHARD)) or any(
        r["held_out_bpb_blocks"] != SHARD or r["packed_sha256"] != HASHES["p3b_packed_weights.bin"]
        or r["bitplanes"] != 16 or len(r["held_out_logits_sha256"]) != 64
        or not math.isfinite(r["held_out_total_nll"]) for r in rows
    ):
        raise ValueError("Incomplete or inconsistent P3b evaluation")
    nll = math.fsum(r["held_out_total_nll"] for r in rows)
    bpb = nll / (511 * BLOCKS * math.log(2))
    backends = sorted(set(r["active_primary_backend"] for r in rows))
    return dict(backend="+".join(backends), bpb=bpb, targets=511 * BLOCKS,
                prefill_threads=sorted(set(r["prefill_threads"] for r in rows)),
                max_autotune_s=max(r["autotune_seconds"] for r in rows),
                eval_seconds=sum(r["held_out_bpb_seconds"] for r in rows),
                delta=abs(bpb - REFERENCE), passed=abs(bpb - REFERENCE) <= 0.0005,
                peak_rss_mib=max(r["peak_rss_mib"] for r in rows),
                shards=[dict(offset=r["held_out_bpb_offset"], nll=r["held_out_total_nll"],
                             logits_sha256=r["held_out_logits_sha256"]) for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="Parallel single-thread forced workers")
    parser.add_argument("--baseline", type=Path, help="Optional pinned scalar summary with shards")
    args = parser.parse_args()
    engine = executable_path("binary_engine")

    with tempfile.TemporaryDirectory() as tmp:
        shared = Path(tmp) / "shared.bin"
        prepare(args.export, shared)

        common = [engine, "--packed", args.export / "p3b_packed_weights.bin",
                  "--expected-sha256", HASHES["p3b_packed_weights.bin"],
                  "--scales", args.export / "p3b_scales.json", "--shared", shared,
                  "--held", args.export / "p3b_eval_slice.bin"]
        info = Path(tmp) / "info.json"
        start = snapshot()
        subprocess.run([*common, "--plan", "--threads", "1", "--json-out", info], check=True)
        plan_trial = elapsed(start)
        host = json.loads(info.read_text())
        forced = available(host)

        def score(job):
            backend, offset = job
            dest = Path(tmp) / f"{backend}-{offset}.json"
            start = snapshot()
            subprocess.run([
                *common, "--threads", "auto" if backend == "auto" else "1",
                "--eval-bpb", "--eval-backend", backend, "--bpb-offset", str(offset),
                "--bpb-blocks", str(SHARD), "--json-out", dest,
            ], check=True)
            trial = elapsed(start)
            return backend, dict(json.loads(dest.read_text()), **trial)

        jobs = [(b, i) for i in range(0, BLOCKS, SHARD) for b in forced]
        with ThreadPoolExecutor(args.jobs) as pool:
            results = list(pool.map(score, jobs))
        # A tuned worker owns the available cores. Do not oversubscribe it.
        results.extend(score(("auto", i)) for i in range(0, BLOCKS, SHARD))
    paths = {b: summarize([row for tag, row in results if tag == b]) for b in [*forced, "auto"]}
    # Keep timings outside shards, whose exact numeric content is pinned.
    for backend, path in paths.items():
        path["trials"] = [row for tag, row in results if tag == backend]
    expected = BACKENDS
    dispatched = all(paths[b]["backend"] == expected[b] for b in forced)
    exact = all(p["shards"] == paths["scalar"]["shards"] for p in paths.values())
    baseline = None
    if args.baseline:
        baseline = json.loads(args.baseline.read_text())["shards"] == paths["scalar"]["shards"]
    passed = dispatched and exact and baseline is not False and all(
        p["passed"] and p["max_autotune_s"] <= 2 and p["peak_rss_mib"] * 2**20 < 2e9
        for p in paths.values())
    report = dict(hashes=HASHES, reference_bpb=REFERENCE, paths=paths, bit_exact=exact,
                  cpu=host["cpu_model"], baseline_exact=baseline, forced_dispatch=dispatched,
                  jobs=args.jobs, plan_trial=plan_trial, passed=passed)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not passed:
        raise SystemExit("P3b gate failed")


if __name__ == "__main__":
    main()
