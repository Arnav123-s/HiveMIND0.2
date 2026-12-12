#!/usr/bin/env python3
"""K20. Preflight and lock a design before the separate, explicit record run."""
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
import protocol as p
from sources import HERE, PINS, build, prepare, sha


def cpu_only():
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONHASHSEED="0")
    p.check(not sys.flags.optimize and sys.platform.startswith("linux"), "Linux, assertions required")


def encoded(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def context(root, cores):
    files = prepare(root)
    build(root)
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return dict(protocol="K20/512", upstream=list(PINS), source_sha256=sha(encoded(files)),
                binary_sha256=sha((root/"suffix.so").read_bytes()), cores=cores, cpu=cpu, gpu=0,
                compiler=subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip(),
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
    p.check(sha(encoded(r)) == digest and r["mode"] == mode and r["context"] == ctx
            and r["status"] == "PASS", f"invalid or stale {mode} receipt")
    return r["result"], digest


def validate_locks(folder, ctx):
    import preflight
    pre, pre_hash = read(folder/"preflight.json", "PREFLIGHT", ctx)
    preflight.validate(pre, ctx["cores"])
    lock, plan_hash = read(folder/"sizing.json", "PLAN", ctx)
    p.check(lock == p.plan(), "changed sizing receipt")
    return dict(preflight=pre_hash, sizing=plan_hash, projection=pre["projection"])


def pairs(cores, folder=None, start=None, cpu_start=None):
    """A barrier after each slot keeps opposing arms simultaneous across lanes."""
    pilot = folder is None
    rows = []

    def worker(meta):
        cmd = ["taskset", "-c", str(meta["core"]), sys.executable, HERE/"run.py",
               "_worker", str(meta["seed"]), meta["arm"], str(int(pilot))]
        before = time.perf_counter()
        row = json.loads(subprocess.check_output(cmd, timeout=p.TIMEOUT))
        p.check(all(row[k] == meta[k] for k in ("seed", "arm")), "worker identity")
        after = time.perf_counter()
        row.update(meta, started_s=before, ended_s=after, wall_s=after-before)
        if not pilot:
            write(folder / f"arm-{row['seed']}-{row['arm']}.json", row)
        return row

    waves = p.PILOT if pilot else d.schedule()
    with ThreadPoolExecutor(max_workers=2) as pool:
        for slot in p.slots(waves, cores):
            if not pilot:
                p.check(cpu_seconds()-cpu_start + 2*p.TIMEOUT + 3 < p.CPU and
                        time.perf_counter()-start + p.TIMEOUT + 3 < p.WALL, "screen budget exhausted")
            rows.extend(pool.map(worker, slot))
            if slot[0]["order"] == 1:
                for lane in (0, 1):
                    a, b = sorted(rows[-4+lane::2], key=lambda r: r["arm"])
                    p.memory((a, b))
                    p.check(a["initial"] == b["initial"], "unmatched pair")
    return rows


def main():
    start, cpu_start = time.perf_counter(), cpu_seconds()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("PREFLIGHT", "PLAN", "VERIFY", "SCREEN"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    cores = sorted(os.sched_getaffinity(0))[:2]
    p.check(len(cores) == 2, "need two CPU lanes")
    mode = args.mode
    with TemporaryDirectory(prefix="k20-") as tmp:
        root = Path(tmp)
        ctx = context(root, cores)
        report = dict(context=ctx, mode=mode, started=datetime.now(timezone.utc).isoformat())
        if mode == "PLAN":
            dest = out/"sizing.json"
            report["result"] = p.plan()
        elif mode == "PREFLIGHT":
            import preflight
            dest = out/"preflight.json"
            p.check(not dest.exists(), "use a fresh receipt directory")
            report["result"] = preflight.run(root, cores, pairs)
        else:
            hashes = validate_locks(out, ctx)
            print("verified", json.dumps(hashes), flush=True)
            if mode == "VERIFY":
                return
            dest = out/"screen.json"
            p.check(not dest.exists(), "screen already complete")
            report.update(inputs=hashes, lock=p.plan())
            write(out/"screen-plan.json", report)
            arms = pairs(cores, out, start, cpu_start)
            report["arms"] = arms
            report["peak_bound_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 + sum(
                max(r["peak_bytes"] for r in arms if r["core"] == core) for core in cores)
            p.check(report["peak_bound_bytes"] < p.RAM, "aggregate screen RAM")
            report["result"] = p.screen(arms, cores)
        report.update(status="COMPLETE" if mode == "SCREEN" else "PASS",
                      wall_s=time.perf_counter()-start, aggregate_cpu_s=cpu_seconds()-cpu_start)
        if mode == "SCREEN":
            p.check(report["wall_s"] <= p.WALL and report["aggregate_cpu_s"] <= p.CPU,
                    "SCREEN budget")
        write(dest, report)
        print(f"{mode} completed in {report['wall_s']:.2f}s on CPU")
        print(json.dumps(report["result"], indent=2, allow_nan=False))


if __name__ == "__main__":
    cpu_only()
    if sys.argv[1:2] == ["_worker"] and os.environ.get("K20_TEMP"):
        resource.setrlimit(resource.RLIMIT_CPU, (p.TIMEOUT, p.TIMEOUT))
        from model import arm
        row = arm(int(sys.argv[2]), sys.argv[3], bool(int(sys.argv[4])))
        row["affinity"] = sorted(os.sched_getaffinity(0))
        print(encoded(row).decode())
    else:
        main()
