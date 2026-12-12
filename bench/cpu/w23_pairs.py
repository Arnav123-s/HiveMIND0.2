"""Pair c558b5c and tiled forwards on one Linux CPU mask, with a fresh worker per mode."""
import argparse
from contextlib import contextmanager, ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from checkpoint_inputs import checked_sha256
from cpu_steal import quiet
from device_plan import check_timing
from w23_parity import BASE

ARMS = ("base", "candidate")
CASES = {"prefill": (1, 4, 7, 8, 16, 17, 32, 63, 128, 256, 512),
         "default": (128,), "default-session": (1024,), "deep": (128,)}


@contextmanager
def worker(tree, export, mode, threads):
    # Each arm loads its own native libraries and has its own RSS high-water mark.
    cmd = [sys.executable, "-u", Path(__file__).with_name("w23_worker.py").resolve(),
           tree, export, mode, str(threads)]
    with subprocess.Popen(cmd, cwd=tree, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as proc:
        if proc.stdout.readline().strip() != "ready":
            raise RuntimeError(f"{tree} {mode} failed during load")

        def measure(length, repeats):
            print(length, repeats, file=proc.stdin, flush=True)
            return json.loads(proc.stdout.readline())

        yield measure
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"{tree} {mode} worker failed")


def run_case(workers, length, pairs, min_seconds):
    # Warm both, then use equal work per arm even when one is much faster.
    def observe(arm, repeats):
        row = workers[arm](length, repeats)
        check_timing(row)
        checked_sha256(row["sha256"], "logits")
        if not math.isfinite(row["seconds"]) or row["seconds"] <= 0 or row["peak_rss_kib"] <= 0:
            raise ValueError("invalid duration or RSS")
        return row

    warmup = {a: observe(a, 1) for a in ARMS}
    repeats = max(1, math.ceil(min_seconds / min(r["seconds"] for r in warmup.values())))
    trials, accepted = [], []
    for i in range(3 * pairs):
        order = ARMS if i % 2 == 0 else ARMS[::-1]
        trial = {arm: observe(arm, repeats) for arm in order}
        trial.update(first=order[0], quiet=all(quiet(trial[a]) for a in ARMS))
        trials.append(trial)
        if trial["quiet"]:
            accepted.append(trial)
            if len(accepted) == pairs:
                break

    # Timing eligibility never hides a wrong digest or a memory spike.
    rows = [warmup, *trials]
    peak = {a: max(t[a]["peak_rss_kib"] for t in rows) for a in ARMS}
    exact = len({t[a]["sha256"] for t in rows for a in ARMS}) == 1
    complete = len(accepted) == pairs

    def ratio(a, b):
        return median(t[a]["seconds"] / t[b]["seconds"] for t in accepted) if complete else None

    ms = {a: median(t[a]["seconds"] for t in accepted) * 1000 / repeats for a in ARMS} if complete else None
    return dict(length=length, repeats=repeats, warmup=warmup, trials=trials,
                quiet_pairs=len(accepted), exact=exact, median_ms=ms,
                speedup=ratio("base", "candidate"), latency_ratio=ratio("candidate", "base"),
                peak_rss_kib=peak, rss_ratio=peak["candidate"] / peak["base"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (*ARMS, "export", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--min-seconds", type=float, default=.15)
    args = parser.parse_args()
    if not 1 <= args.threads <= len(set(args.cpus)) or not set(args.cpus) <= os.sched_getaffinity(0):
        parser.error("invalid thread count or unavailable CPUs")
    if args.pairs < 1 or not math.isfinite(args.min_seconds) or args.min_seconds <= 0:
        parser.error("pairs and minimum duration must be positive")
    os.sched_setaffinity(0, args.cpus)
    os.environ.update(OMP_WAIT_POLICY="PASSIVE", OPENBLAS_NUM_THREADS="1", OMP_DYNAMIC="FALSE",
                      OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
    roots = {arm: getattr(args, arm).resolve() for arm in ARMS}
    commits = {arm: subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()
               for arm, tree in roots.items()}
    if commits["base"] != BASE or roots["candidate"] != Path(__file__).resolve().parents[2]:
        parser.error("expected c558b5c and the checkout containing this runner")
    for tree in roots.values():
        subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "bench/cpu",
                        "training/experiments", "README.md"], cwd=tree, check=True)
    data = {(tree / "README.md").read_bytes()[4096:5121] for tree in roots.values()}
    if len(data) != 1 or len(next(iter(data))) != 1025:
        parser.error("training bytes differ or are incomplete")
    report = dict(commits=commits, training_sha256=hashlib.sha256(data.pop()).hexdigest(),
                  cpus=args.cpus, threads=args.threads, requested_pairs=args.pairs,
                  min_seconds=args.min_seconds, mkl_cbwr=os.getenv("MKL_CBWR"), cases=[])
    for mode, lengths in CASES.items():
        with ExitStack() as stack:
            workers = {a: stack.enter_context(worker(tree, args.export.resolve(), mode, args.threads))
                       for a, tree in roots.items()}
            for length in lengths:
                row = run_case(workers, length, args.pairs, args.min_seconds)
                row["mode"] = mode
                report["cases"].append(row)
                print({k: v for k, v in row.items() if k not in ("warmup", "trials")}, flush=True)
    cases = report["cases"]
    report["exact"] = all(r["exact"] for r in cases)
    report["timing_passed"] = all(
        r["latency_ratio"] <= 1.02 if r["length"] < 128 else r["speedup"] >= 1.25
        for r in cases) if all(r["quiet_pairs"] == args.pairs for r in cases) else None
    report["memory_passed"] = all(r["rss_ratio"] <= 1.02 for r in cases)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not (report["exact"] and report["timing_passed"] and report["memory_passed"]):
        raise SystemExit("W23 paired checks failed or incomplete")


if __name__ == "__main__":
    main()
