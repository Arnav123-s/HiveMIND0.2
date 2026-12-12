#!/usr/bin/env python3
"""K17 CPU-only paired text screen. SCREEN is always an explicit, one-shot action."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time

import decision as d
from sources import HERE, PINS, prepare, sha


def cpu_only():
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONHASHSEED="0")
    d.check(not sys.flags.optimize and sys.platform.startswith("linux"), "need Linux and assertions")


def encoded(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def context(root):
    files = prepare(root)
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return dict(protocol="K17/text-v2", reference="876f661e2803e453afc3a9707820493f206f304e",
                upstream=list(PINS), source_sha256=sha(encoded(files)), cpu=cpu, gpu=0,
                threads=1, python=platform.python_version(),
                versions={lib: version(lib) for lib in ("torch", "numpy")})


def cpu_seconds():
    return sum(r.ru_utime + r.ru_stime for r in
               (resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)))


def write(dest, report):
    digest = sha(encoded(report))
    with dest.open("x") as f:
        json.dump(dict(report, sha256=digest), f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(dest, digest, flush=True)


def read(dest, mode, ctx):
    r = json.loads(dest.read_text())
    digest = r.pop("sha256")
    d.check(sha(encoded(r)) == digest and r["mode"] == mode and r["context"] == ctx
            and r["status"] == "PASS", f"invalid or stale {mode} receipt")
    return r["result"], digest


def validate_locks(folder, ctx, jobs):
    import preflight
    pre, pre_hash = read(folder/"preflight.json", "PREFLIGHT", ctx)
    preflight.validate(pre, jobs)
    lock, plan_hash = read(folder/"sizing.json", "PLAN", ctx)
    d.check(lock == d.plan(), "changed sizing receipt")
    return dict(preflight=pre_hash, sizing=plan_hash, projection=pre["projection"])


def pairs(folder, cores, start, cpu_start):
    """Per-core serial queues. Charge whole children and persist each arm before the decision."""
    results = [None] * (2 * len(d.SEEDS))
    stop = threading.Event()
    deadline = start + d.WALL_LIMIT_S - 2
    # Each new child can spend at most 360 CPU seconds. Reserve a full arm
    # even for other lanes still running and not yet in RUSAGE_CHILDREN.
    def lane(slot):
        core = cores[slot]
        for i in range(slot, len(d.SEEDS), len(cores)):
            seed = d.SEEDS[i]
            for order in (0, 1):
                if stop.is_set():
                    return
                side = (order+i) % 2
                cmd = ["taskset", "-c", str(core), sys.executable, HERE/"run.py",
                       "_worker", str(seed), str(side)]
                before = time.perf_counter()
                timeout = min(d.WORKER_TIMEOUT_S, deadline-before)
                d.check(timeout > 0 and cpu_seconds()-cpu_start + len(cores)*d.WORKER_TIMEOUT_S
                        < d.CPU_LIMIT_S, "screen budget exhausted")
                row = json.loads(subprocess.check_output(cmd, timeout=timeout))
                row.update(order=order, core=core, wall_s=time.perf_counter()-before)
                write(folder/f"arm-{seed}-{side}.json", row)
                d.memory_ok(row)
                results[2*i+side] = row
            d.check_pair(i, results[2*i:2*i+2])

    def guarded(slot):
        try:
            lane(slot)
        except BaseException:
            stop.set()
            raise

    with ThreadPoolExecutor(max_workers=len(cores)) as pool:
        list(pool.map(guarded, range(len(cores))))
    return results


def main():
    start, cpu_start = time.perf_counter(), cpu_seconds()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("PREFLIGHT", "PLAN", "VERIFY", "SCREEN"))
    parser.add_argument("--out", type=Path, default=Path("runs/k17"))
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    cores = sorted(os.sched_getaffinity(0))[:args.jobs]
    d.check(len(cores) == args.jobs, "insufficient CPU lanes, use --jobs 1 throughout")
    mode = args.mode
    with TemporaryDirectory(prefix="k17-") as tmp:
        root = Path(tmp)
        ctx = context(root)
        report = dict(context=ctx, mode=mode, started=datetime.now(timezone.utc).isoformat())
        if mode == "PLAN":
            dest = out/"sizing.json"
            report["result"] = d.plan()
        elif mode == "PREFLIGHT":
            import preflight
            dest = out/"preflight.json"
            d.check(not dest.exists(), "use a fresh receipt directory")
            report["result"] = preflight.run(root, cores[0], args.jobs)
        else:
            hashes = validate_locks(out, ctx, args.jobs)
            print("verified", json.dumps(hashes), flush=True)
            if mode == "VERIFY":
                return
            dest = out/"screen.json"
            d.check(not dest.exists(), "screen already complete")
            report.update(inputs=hashes, lock=d.plan(), cores=cores)
            write(out/"screen-plan.json", report)
            arms = pairs(out, cores, start, cpu_start)
            report["arms"] = arms
            report["result"] = d.screen(arms)
            # Sum of per-lane high water marks conservatively bounds concurrent RSS.
            report["peak_bound_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 + sum(
                max(r["peak_bytes"] for r in arms if r["core"] == core) for core in cores)
            d.check(report["peak_bound_bytes"] < d.RAM_LIMIT, "aggregate screen RAM")
        report.update(status="COMPLETE" if mode == "SCREEN" else "PASS",
                      wall_s=time.perf_counter()-start, aggregate_cpu_s=cpu_seconds()-cpu_start)
        if mode == "SCREEN":
            d.check(report["wall_s"] <= d.WALL_LIMIT_S and
                    report["aggregate_cpu_s"] <= d.CPU_LIMIT_S, "SCREEN budget")
        write(dest, report)
        print(f"{mode} completed in {report['wall_s']:.2f}s on CPU")
        print(json.dumps(report["result"], indent=2, allow_nan=False))


if __name__ == "__main__":
    cpu_only()
    if sys.argv[1:2] == ["_worker"] and os.environ.get("K17_TEMP"):
        resource.setrlimit(resource.RLIMIT_CPU, (d.WORKER_TIMEOUT_S, d.WORKER_TIMEOUT_S))
        from model import arm
        seed, side = map(int, sys.argv[2:])
        print(encoded(arm(seed, bool(side))).decode())
    else:
        main()
