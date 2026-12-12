"""Time paired P3b decode and prefill in separate, alternating engine processes."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

from checkpoint_inputs import sha256_file
from p3b_gate import BACKENDS, HASHES, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--simd", choices=["avx2", "avx512", "neon"], default="avx2")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--pairs", type=int, default=6)
    args = parser.parse_args()
    if args.pairs < 1 or args.threads < 1 or not 1 <= args.tokens <= 512:
        parser.error("pairs and threads must be positive and tokens must be in 1..512")

    engine = Path(__file__).resolve().with_name("binary_engine")
    args.output.mkdir(parents=True, exist_ok=True)
    backends = ["scalar", args.simd]
    runs = {b: [] for b in backends}
    settings = dict(engine_sha256=sha256_file(engine), inputs=HASHES,
                    affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                    openmp={k: os.environ[k] for k in ("OMP_PLACES", "OMP_PROC_BIND", "OMP_DYNAMIC")
                            if k in os.environ})
    with tempfile.TemporaryDirectory() as tmp:
        shared = Path(tmp) / "shared.bin"
        prepare(args.export, shared)
        for i in range(args.pairs):
            order = backends if i % 2 == 0 else backends[::-1]
            for backend in order:
                dest = Path(tmp) / f"{i}-{backend}.json"
                subprocess.run([
                    engine, "--packed", args.export / "p3b_packed_weights.bin",
                    "--expected-sha256", HASHES["p3b_packed_weights.bin"],
                    "--scales", args.export / "p3b_scales.json", "--shared", shared,
                    "--eval-backend", backend, "--bench", "--bitplanes", "16",
                    "--threads", str(args.threads), "--bench-tokens", str(args.tokens),
                    "--json-out", dest,
                ], check=True)
                row = json.loads(dest.read_text())
                if (row["active_primary_backend"] != BACKENDS[backend] or
                        row["threads_used"] != args.threads or row["bench_tokens"] != args.tokens or
                        row["bitplanes"] != 16 or row["packed_sha256"] != HASHES["p3b_packed_weights.bin"]):
                    raise ValueError(f"Unexpected engine configuration for {backend}")
                # Keep the measured primary rates only. Forced runs have no comparison arm.
                metrics = {k: v for k, v in row.items()
                           if k.startswith(("decode_", "prefill_")) and "_scalar_" not in k}
                runs[backend].append(dict(pair=i+1, order=order, peak_rss_mib=row["peak_rss_mib"], **metrics))
    settings.update(cpu_model=row["cpu_model"], bitplanes=16, bench_tokens=args.tokens,
                    threads=args.threads, pairs=args.pairs)
    for b in backends:
        data = dict(settings, backend=BACKENDS[b], runs=runs[b])
        (args.output / f"{b}.json").write_text(json.dumps(data, indent=2) + "\n")

    stats = {}
    for mode in ("decode", "prefill_512"):
        for suffix in ("single_thread", "all_threads"):
            key = f"{mode}_tokens_per_s_{suffix}"
            base, simd = ([r[key] for r in runs[b]] for b in backends)
            ratios = [v / s for s, v in zip(base, simd)]
            stats[key] = dict(scalar_median=median(base), simd_median=median(simd),
                              paired_speedups=ratios, median_paired_speedup=median(ratios),
                              ratio_of_medians=median(simd) / median(base))
    peaks = {b: max(r["peak_rss_mib"] for r in runs[b]) for b in backends}
    report = dict(settings, simd=args.simd, peak_rss_mib=peaks, throughput=stats)
    (args.output / "paired.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
