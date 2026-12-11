"""Verify the pinned P3b export and measure both CPU paths on the same 130,816 targets."""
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

HASHES = {
    "p3b_packed_weights.bin": "6fe8152f81b45f0b2d89950a6236c527bcb3728ff079f2bdc0e3b3bd7cf88dfe",
    "p3b_scales.json": "74f3fcb797a05ceb377b01f311f67017c73f5e0adf24909a3e909f5f9d8ab824",
    "p3b_fp32_tensors.npz": "e47617067f5ab5dfa9c7277bf500a057b737d8977621e57c0d96dc1960e3a4c3",
    "p3b_eval_slice.bin": "01b4911466cbbd52eeae16865babfc6327d4e71473634f7c506e0134d140b58c",
}
REFERENCE = 2.17034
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


def summarize(rows, mode="prefill"):
    rows = sorted(rows, key=lambda r: r["held_out_bpb_offset"])
    offsets = [r["held_out_bpb_offset"] for r in rows]
    if offsets != list(range(0, BLOCKS, SHARD)) or any(
        r["held_out_bpb_blocks"] != SHARD or r["packed_sha256"] != HASHES["p3b_packed_weights.bin"]
        or r.get("held_out_mode", "prefill") != mode
        or r["bitplanes"] != 16 or len(r["held_out_logits_sha256"]) != 64
        or r["active_primary_backend"] != rows[0]["active_primary_backend"] for r in rows
    ):
        raise ValueError("Incomplete or inconsistent P3b evaluation")
    nll = math.fsum(r["held_out_total_nll"] for r in rows)
    bpb = nll / (511 * BLOCKS * math.log(2))
    return dict(backend=rows[0]["active_primary_backend"], bpb=bpb, targets=511 * BLOCKS,
                delta=abs(bpb - REFERENCE), passed=abs(bpb - REFERENCE) <= 0.0005,
                peak_rss_mib=max(r["peak_rss_mib"] for r in rows),
                shards=[dict(offset=r["held_out_bpb_offset"], nll=r["held_out_total_nll"],
                             logits_sha256=r["held_out_logits_sha256"]) for r in rows])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--decode", action="store_true", help="score by growing each prefix token by token")
    args = parser.parse_args()
    mode = "decode" if args.decode else "prefill"
    engine = Path(__file__).resolve().with_name("binary_engine")
    backends = ("scalar", "avx512")
    with tempfile.TemporaryDirectory() as tmp:
        shared = Path(tmp) / "shared.bin"
        prepare(args.export, shared)

        def score(job):
            backend, offset = job
            dest = Path(tmp) / f"{backend}-{offset}.json"
            subprocess.run([
                engine, "--packed", args.export / "p3b_packed_weights.bin",
                "--expected-sha256", HASHES["p3b_packed_weights.bin"],
                "--scales", args.export / "p3b_scales.json", "--shared", shared,
                "--held", args.export / "p3b_eval_slice.bin", "--threads", "1",
                "--decode-bpb" if args.decode else "--eval-bpb", "--eval-backend", backend, "--bpb-offset", str(offset),
                "--bpb-blocks", str(SHARD), "--json-out", dest,
            ], check=True)
            row = json.loads(dest.read_text())
            if args.decode and row["decode_subset_sum"] != (backend == "avx512"):
                raise ValueError("Unexpected subset-sum dispatch")
            return backend, row

        jobs = [(b, i) for i in range(0, BLOCKS, SHARD) for b in backends]
        with ThreadPoolExecutor(args.jobs) as pool:
            results = list(pool.map(score, jobs))
    paths = {b: summarize([row for tag, row in results if tag == b], mode) for b in backends}
    exact = paths["scalar"]["shards"] == paths["avx512"]["shards"]
    report = dict(hashes=HASHES, mode=mode, reference_bpb=REFERENCE, paths=paths, bit_exact=exact)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not exact or not all(p["passed"] for p in paths.values()):
        raise SystemExit("P3b gate failed")


if __name__ == "__main__":
    main()
