"""Rebuild three immutable revisions, interleave cached decode, and score P3b on Linux."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

from benchmark_p3 import hardware
from checkpoint_inputs import sha256_file
from p3b_gate import BLOCKS, HASHES, REFERENCE, SHARD, prepare
from portable import available_cpus, set_affinity

HERE = Path(__file__).resolve().parent
B = "d5fb8f17fb2947a2a4c5e7aac69cc67ef28b9106"
W4 = "c375fcb87c3e48d3d195166481170b7d22d7ec58"
LABELS = ("b", "w4", "w16")
ORDERS = list(permutations(LABELS))
STEPS = 64
# p3b_summary.txt, held_bpb_final. Also retain the original rounded gate.
P3B_BPB = 2.170342976457641
# SHA256 of the concatenated 32 *binary* scalar shard digests from w5-parity.json.
P3B_DIGEST = "dc8e0c7147a41047ca8666a7e3ce1f2144df162869be9b4bf179447fe51e3e9d"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE)


def build(label, sha, dest):
    dest.mkdir()
    names = ["Makefile", "engine.cpp", "engine.h", "kernel.cpp", "kernel.h", "kernel_scalar.cpp"]
    objects = ["engine.o", "kernel.o", "kernel_scalar.o"]
    files = git("ls-tree", "--name-only", f"{sha}:bench/cpu").decode().splitlines()
    if "dispatch.cpp" in files:
        names.extend(["device_plan.h", "xnor_tiles.inc"])
        headers = ("native_workspace.h", "native_platform.h", "msvc_cpu.h", "engine_math.h")
        names.extend(h for h in headers if h in files)
        if "laptop_plan.cpp" in files:
            names.append("laptop_plan.cpp")
            objects.append("laptop_plan.o")
        for unit in ("dispatch", "device_plan", "kernel_avx2", "pack_avx2", "xnor16_avx2"):
            names.append(unit + ".cpp")
            objects.append(unit + ".o")
    for name in names:
        (dest / name).write_bytes(git("show", f"{sha}:bench/cpu/{name}"))
    subprocess.run(["make", "-j3", "CXX=g++", "CXXFLAGS=-O3 -std=c++17 -Wall -Wextra",
                    "OMPFLAGS=-fopenmp", *objects], cwd=dest, check=True)
    subprocess.run(["g++", "-std=c++17", "-O3", "-fopenmp", "-I.", "-DBENCH_" + label.upper(),
                    HERE / "paired.cpp", *objects, "-o", "paired"], cwd=dest, check=True)
    return sha256_file(dest / "paired")


def stats(rows):
    times = sorted(t for row in rows for t in row["decode_ms"])
    prefills = [row["prefill_ms"] for row in rows]
    if any(not math.isfinite(t) or t <= 0 for t in times + prefills):
        raise ValueError("invalid time")
    return dict(samples=len(times), median_ms=median(times), median_tok_s=1000 / median(times),
                p95_ms=times[math.ceil(.95 * len(times)) - 1], max_ms=max(times),
                prefill_ms=median(prefills), peak_rss_bytes=max(r["peak_rss_bytes"] for r in rows))


def timing_summary(trials):
    for label in LABELS:
        rows = trials[label]
        if ([r["block"] for r in rows] != list(range(len(ORDERS))) or
                any(len(r["decode_ms"]) != STEPS for r in rows)):
            raise ValueError("incomplete timing run")
    hashes = ("prefill_sha256", "tokens_sha256", "logits_sha256")
    exact = {key: all(len({r[key] for r in triplet}) == 1
                      for triplet in zip(*(trials[k] for k in LABELS))) for key in hashes}
    summary = {k: stats(trials[k]) for k in LABELS}
    b, w4, new = (summary[k] for k in LABELS)
    speedup = min(b["median_ms"], w4["median_ms"]) / new["median_ms"]
    change = {k: 100 * (new["prefill_ms"] / summary[k]["prefill_ms"] - 1) for k in ("b", "w4")}
    checks = dict(median_vs_faster=speedup >= 1.15, p95_vs_b=new["p95_ms"] <= b["p95_ms"],
                  prefill_vs_b=new["prefill_ms"] <= 1.05 * b["prefill_ms"],
                  traces=all(exact.values()))
    return dict(summary=summary, median_speedup_vs_faster=speedup, prefill_change_pct=change,
                exact=exact, checks=checks, passed=all(checks.values()), trials=trials)


def ready(worker):
    if worker.stdout.read(1) != b"r":
        raise RuntimeError("worker failed before completing a turn")


def permit(worker):
    worker.stdin.write(b"g")
    worker.stdin.flush()


def race(commands, cpu):
    trials = {k: [] for k in LABELS}
    previous = available_cpus()
    if not set_affinity({cpu}):
        raise RuntimeError("Paired timing requires CPU affinity")
    try:
        for block, order in enumerate(ORDERS):
            with ExitStack() as stack:
                workers = {}
                for k in order:
                    workers[k] = stack.enter_context(subprocess.Popen(
                        [*commands[k], "race", str(block)], stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE))
                    ready(workers[k])  # warmup complete
                # One permit per prefill, then one per worker per position.
                for turn in range(-1, STEPS):
                    shift = max(0, turn) % len(order)
                    for k in order[shift:] + order[:shift]:
                        permit(workers[k])
                        ready(workers[k])
                for k, worker in workers.items():
                    permit(worker)  # hash and report outside all timers
                    row = json.loads(worker.stdout.readline())
                    if worker.wait():
                        raise RuntimeError(f"{k} failed")
                    trials[k].append(row)
                print("block", block, {k: stats([v[-1]]) for k, v in trials.items()}, flush=True)
    finally:
        if not set_affinity(previous):
            raise RuntimeError("Could not restore CPU affinity")
    return dict(pinned_cpu=cpu, prompt_tokens=384, steps=STEPS, prefill_orders=ORDERS,
                decode_order="Rotate each block's prefill order left by zero-based step modulo 3.",
                protocol="One worker at a time. Whole warm prefill and step, reset, timed prefill, "
                         "greedy steps. IPC, loading, argmax and hashing outside the clocks.",
                p95_method="nearest rank over all token calls", **timing_summary(trials))


def parity_summary(shards):
    paths = {}
    for k in LABELS:
        rows = sorted(shards[k], key=lambda row: row["offset"])
        if [row["offset"] for row in rows] != list(range(0, BLOCKS, SHARD)):
            raise ValueError("incomplete P3b shards")
        hashes = [bytes.fromhex(row["logits_sha256"]) for row in rows]
        if any(len(digest) != 32 for digest in hashes):
            raise ValueError("invalid digest")
        digest = hashlib.sha256(b"".join(hashes)).hexdigest()
        bpb = math.fsum(row["nll"] for row in rows) / (BLOCKS * 511 * math.log(2))
        paths[k] = dict(bpb=bpb, delta_bpb=abs(bpb - P3B_BPB), gate_delta_bpb=abs(bpb - REFERENCE),
                        digest=digest, matches_saved=digest == P3B_DIGEST,
                        peak_rss_bytes=max(r["peak_rss_bytes"] for r in rows), shards=rows)
    triplets = list(zip(*(paths[k]["shards"] for k in LABELS)))
    matched = sum(len({r["logits_sha256"] for r in group}) == 1 for group in triplets)
    checks = dict(scored_hashes=matched == BLOCKS // SHARD and all(
        p["matches_saved"] for p in paths.values()),
        quality=all(max(p["delta_bpb"], p["gate_delta_bpb"]) <= .0005 for p in paths.values()))
    return dict(blocks=BLOCKS, shard_blocks=SHARD, targets=BLOCKS * 511,
                reference_bpb=P3B_BPB, rounded_reference_bpb=REFERENCE, max_delta_bpb=.0005,
                saved_digest=P3B_DIGEST, matching_shards=matched, paths=paths,
                digest_format="SHA256 of 32 raw SHA256 digests, each over 8 x 511 x 256 "
                              "little-endian FP32 logits in block, token, vocabulary order.",
                checks=checks, passed=all(checks.values()))


def score(commands, jobs):
    def run(job):
        k, offset = job
        row = json.loads(subprocess.check_output([*commands[k], "score", str(offset)]))
        if row["offset"] != offset:
            raise ValueError("wrong shard")
        print("scored", k, offset, flush=True)
        return k, row

    shards = {k: [] for k in LABELS}
    with ThreadPoolExecutor(jobs) as pool:
        for k, row in pool.map(run, [(k, i) for i in range(0, BLOCKS, SHARD) for k in LABELS]):
            shards[k].append(row)
    return parity_summary(shards)


def metadata(refs, binaries):
    model = hardware()["model"]
    return dict(refs=refs, worker_sha256=binaries, driver_sha256=sha256_file(HERE / "paired.cpp"),
                inputs_sha256=HASHES, cpu=model, backend="avx512_vpopcntdq", bitplanes=16,
                compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
                threads_per_worker=1, paths_used={"b": "forward_step", "w4": "decode_prefix",
                                                  "w16": "forward_step with subset sums"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", default="HEAD")
    parser.add_argument("--cpu", type=int, default=min(available_cpus()))
    parser.add_argument("--jobs", type=int, default=1, help="concurrent scoring workers only")
    parser.add_argument("--phase", choices=("race", "parity", "both"), default="both")
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("The historical paired workers require Linux and GCC")
    refs = dict(b=B, w4=W4, w16=git("rev-parse", "--verify",
                                   args.candidate + "^{commit}").decode().strip())
    if git("merge-base", W4, refs["w16"]).decode().strip() != B or refs["w16"] == B:
        parser.error("candidate must descend from Engine B without S-W4")
    args.output.mkdir(parents=True, exist_ok=True)
    passed = True
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        shared = root / "shared.bin"
        prepare(args.export, shared)
        info = metadata(refs, {k: build(k, ref, root / k) for k, ref in refs.items()})
        commands = {k: [root / k / "paired", args.export, shared, HASHES["p3b_packed_weights.bin"]]
                    for k in LABELS}
        for phase in ("race", "parity"):
            if args.phase in (phase, "both"):
                result = race(commands, args.cpu) if phase == "race" else score(commands, args.jobs)
                path = args.output / f"w16-{phase}.json"
                path.write_text(json.dumps({**info, **result}, indent=2, allow_nan=False) + "\n")
                print(path, result["checks"], flush=True)
                passed &= result["passed"]
    if not passed:
        raise SystemExit("A keep line failed")


if __name__ == "__main__":
    main()
