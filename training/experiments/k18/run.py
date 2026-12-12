#!/usr/bin/env python3
"""K18 CPU-only paired text screen. SCREEN is always an explicit, one-shot action."""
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
    return dict(protocol="K18/text-v3", reference="876f661e2803e453afc3a9707820493f206f304e",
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
    """A phase runs opposite sides on the two cores. Join both before advancing."""
    d.check(len(cores) == len(set(cores)) == d.LANES, "need two distinct CPU lanes")
    results = [None] * (2 * len(d.SEEDS))
    deadline = start + d.WALL_LIMIT_S - 2

    def launch(i, order):
        slot = i % d.LANES
        core, seed, side = cores[slot], d.SEEDS[i], d.first_side(i) ^ order
        cmd = ["taskset", "-c", str(core), sys.executable, HERE/"run.py",
               "_worker", str(seed), str(side)]
        before = time.perf_counter()
        timeout = min(d.WORKER_TIMEOUT_S, deadline-before)
        d.check(timeout > 0, "screen wall budget exhausted")
        row = json.loads(subprocess.check_output(cmd, timeout=timeout))
        end_s = time.perf_counter()-start
        row.update(order=order, core=core, lane=slot, round=i//d.LANES,
                   start_s=before-start, end_s=end_s, wall_s=end_s-(before-start))
        write(folder/f"arm-{seed}-{side}.json", row)
        d.memory_ok(row)
        d.check(row["affinity"] == [core], "worker left pinned core")
        results[2*i+side] = row

    with ThreadPoolExecutor(max_workers=d.LANES) as pool:
        for base in range(0, len(d.SEEDS), d.LANES):
            indices = range(base, base + d.LANES)
            for order in (0, 1):
                # At a phase boundary RUSAGE_CHILDREN includes every prior arm.
                # Reserve both hard CPU limits plus a margin for the parent.
                d.check(cpu_seconds()-cpu_start + d.LANES*d.WORKER_TIMEOUT_S + 2
                        <= d.CPU_LIMIT_S, "screen CPU budget exhausted")
                futures = [pool.submit(launch, i, order) for i in indices]
                for future in futures:
                    future.result()
            for i in indices:
                d.check_pair(i, results[2*i:2*i+2])
    return results


def main():
    start, cpu_start = time.perf_counter(), cpu_seconds()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("PREFLIGHT", "PLAN", "VERIFY", "SCREEN"))
    parser.add_argument("--out", type=Path, default=Path("runs/k18"))
    parser.add_argument("--jobs", type=int, choices=(d.LANES,), default=d.LANES)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    cores = sorted(os.sched_getaffinity(0))[:args.jobs]
    d.check(len(cores) == args.jobs, "insufficient CPU lanes")
    mode = args.mode
    with TemporaryDirectory(prefix="k18-") as tmp:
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
    if sys.argv[1:2] == ["_worker"] and os.environ.get("K18_TEMP"):
        resource.setrlimit(resource.RLIMIT_CPU, (d.WORKER_TIMEOUT_S, d.WORKER_TIMEOUT_S))
        from model import arm
        seed, side = map(int, sys.argv[2:])
        affinity = sorted(os.sched_getaffinity(0))
        d.check(len(affinity) == 1 and seed in d.SEEDS and side in (0, 1), "worker arguments")
        result = arm(seed, bool(side))
        d.check(sorted(os.sched_getaffinity(0)) == affinity, "worker affinity changed")
        print(encoded(dict(result, affinity=affinity)).decode())
    else:
        main()
