"""Paired Linux CPU timings. Compile the same driver against the two Git snapshots."""
import argparse
from itertools import permutations
import json
from math import ceil
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

from p3b_gate import HASHES, prepare

HERE = Path(__file__).resolve().parent


def build(ref, dest, legacy=False, check_lut=False):
    sha = subprocess.check_output(["git", "rev-parse", "--verify", ref + "^{commit}"],
                                  cwd=HERE, text=True).strip()
    dest.mkdir()
    for name in ("Makefile", "engine.cpp", "engine.h", "kernel.cpp", "kernel.h", "kernel_scalar.cpp"):
        (dest / name).write_bytes(subprocess.check_output(
            ["git", "show", f"{sha}:bench/cpu/{name}"], cwd=HERE))
    objects = ["engine.o", "kernel.o", "kernel_scalar.o"]
    subprocess.run(["make", "-j3", *objects], cwd=dest, check=True)
    flags = ["-DLEGACY_STEP_ONLY"] if legacy else []
    if check_lut:
        flags.append("-DEXPECT_SUBSET_SUM")
    subprocess.run(["g++", "-std=c++17", "-O3", "-fopenmp", "-I.", *flags,
                    HERE / "decode_bench.cpp", *objects, "-o", "run"], cwd=dest, check=True)
    return sha


def stats(trials):
    ms = sorted(x for r in trials for x in r["decode_ms"])
    return dict(median_ms=median(ms), p95_ms=ms[ceil(0.95 * len(ms)) - 1],
                prefill_ms=median(r["prefill_ms"] for r in trials),
                peak_rss_bytes=max(r["peak_rss_bytes"] for r in trials), samples=len(ms))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", default="HEAD")
    parser.add_argument("--baseline", default="HEAD^")
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    parser.add_argument("--stage", choices=("w4", "w5"), default="w5")
    parser.add_argument("--steps", type=int)
    args = parser.parse_args()
    w5 = args.stage == "w5"
    if args.steps is None:
        args.steps = 64 if w5 else 8
    if w5:
        modes = {"w4": ("base", "prefix"), "w5": ("candidate", "prefix")}
        orders = list(permutations(modes)) * 3
    else:
        modes = {"uncached": ("base", "uncached"), "old_step": ("base", "step"),
                 "w4": ("candidate", "prefix")}
        orders = list(permutations(modes))
    trials = {name: [] for name in modes}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shared = root / "shared.bin"
        prepare(args.export, shared)
        base = build(args.baseline, root / "base", legacy=not w5)
        candidate = build(args.candidate, root / "candidate", check_lut=w5)
        os.sched_setaffinity(0, {args.cpu})
        for block, order in enumerate(orders):
            for name in order:
                binary, mode = modes[name]
                row = json.loads(subprocess.check_output([
                    root / binary / "run", args.export, shared, mode, str(block),
                    str(args.steps), HASHES["p3b_packed_weights.bin"]]))
                trials[name].append(row)
                print(block, name, stats([row]), flush=True)
    exact = all(len({r["logits_sha256"] for r in pair}) == 1 for pair in zip(*trials.values()))
    summary = {key: stats(rows) for key, rows in trials.items()}
    old, new = summary["w4" if w5 else "uncached"], summary[args.stage]
    model = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name"))
    result = dict(baseline=base, candidate=candidate, cpu=model, pinned_cpu=args.cpu, threads=1,
                  backend="avx512_vpopcntdq", bitplanes=16, prompt_tokens=384, steps=args.steps,
                  inputs=HASHES, execution_order=orders, trials=trials, summary=summary,
                  median_speedup=old["median_ms"] / new["median_ms"],
                  prefill_change_pct=100 * (new["prefill_ms"] / old["prefill_ms"] - 1),
                  bit_exact=exact, p95_method="nearest rank over all timed token latencies")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if not exact:
        raise SystemExit("Paired logits disagree")


if __name__ == "__main__":
    main()
