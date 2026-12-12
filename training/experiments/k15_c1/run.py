#!/usr/bin/env python3
"""K15-C1. Always launch a fresh process from the checkout or Colab bundle."""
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

from sources import HERE, PINS, prepare, sha


def cpu_only():
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONHASHSEED="0")
    if sys.flags.optimize or not sys.platform.startswith("linux"):
        raise RuntimeError("Use Linux with assertions enabled")


def encoded(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def context(root):
    files = prepare(root)
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return dict(protocol="K15-C1/text-v2", portfolio="e87e65904358c00366556b494c687f733d8f193a",
                upstream=list(PINS), source_sha256=sha(encoded(files)), cpu=cpu, gpu=0,
                threads=1, python=platform.python_version(),
                versions={lib: version(lib) for lib in ("torch", "numpy", "scipy")})


def worker():
    from model import arm
    seed, init, shift = map(int, sys.argv[2:])
    print(encoded(arm(seed, init, bool(shift))).decode())


def pairs(seeds, calibrating, cores, *, deadline=None):
    """One serial queue per core. Store in seed order regardless of completion order."""
    from decision import ALT_INIT, WORKER_TIMEOUT_S
    results = [None] * (len(seeds)*2)
    if calibrating:
        diagnostic = [None] * len(seeds)

    def lane(slot):
        core = cores[slot]
        for i in range(slot, len(seeds), len(cores)):
            seed = seeds[i]
            for order in range(3 if calibrating else 2):
                side = (order+i) % 2
                pilot = order == 2
                init = seed + (ALT_INIT if calibrating and (side or pilot) else 0)
                shifted = int(pilot) if calibrating else side
                cmd = ["taskset", "-c", str(core), sys.executable, HERE/"run.py",
                       "_worker", str(seed), str(init), str(shifted)]
                before = time.perf_counter()
                timeout = WORKER_TIMEOUT_S
                if deadline is not None:
                    timeout = min(timeout, deadline - before)
                    if timeout <= 0:
                        raise TimeoutError("SCREEN wall budget exhausted")
                row = json.loads(subprocess.check_output(cmd, timeout=timeout))
                row.update(order=order, core=core, wall_s=time.perf_counter()-before)
                if pilot:
                    diagnostic[i] = row
                    side = "matched C1"
                else:
                    results[2*i+side] = row
                print(f"seed {seed}, arm {side}, core {core}, {row['wall_s']:.2f}s", flush=True)

    with ThreadPoolExecutor(max_workers=len(cores)) as pool:
        list(pool.map(lane, range(len(cores))))
    return (results, diagnostic) if calibrating else results


def write(dest, report):
    report["sha256"] = sha(encoded(report))
    temp = dest.with_suffix(".tmp")
    temp.write_text(json.dumps(report, sort_keys=True, indent=2, allow_nan=False)+"\n")
    temp.replace(dest)
    print(dest, report["sha256"])


def read(dest, mode, ctx):
    r = json.loads(dest.read_text())
    digest = r.pop("sha256")
    if (sha(encoded(r)) != digest or r["mode"] != mode or r["context"] != ctx
            or r["status"] != "PASS"):
        raise ValueError(f"invalid or stale {mode} receipt")
    return r, digest


PILOT_SHA = "593e399e669c800551cc6823214dc4644957c6b4bd5efee9323c87a89908b8cd"


def sizing():
    """Read raw pilot arms only. Never import the superseded joint decision."""
    import decision
    path = HERE / "pilot.json"
    if not path.exists():
        path = HERE.parents[2] / "results/k15-c1-byte-shift/calibration.json"
    raw = path.read_bytes()
    decision.check(sha(raw) == PILOT_SHA, "33acf98 pilot checksum mismatch")
    pilot = json.loads(raw)
    result = decision.calibrate(pilot["arms"], pilot["matched_arms"])
    return dict(pilot_sha256=PILOT_SHA, independent_sd=result["paired_sd"]["B_gain"],
                matched_sd=result["matched"]["paired_sd"]["B_gain"],
                held=pilot["arms"][0]["held"], panels=pilot["arms"][0]["panels"],
                lock=result["lock"])


def validate_locks(folder, ctx):
    import decision
    import preflight
    pre, p_hash = read(folder/"preflight.json", "PREFLIGHT", ctx)
    preflight.validate(pre["result"])
    if (folder/"sizing.json").exists():
        report, digest = read(folder/"sizing.json", "PLAN", ctx)
        measured = sizing()
        decision.check(report["result"] == measured, "changed sizing receipt")
        held, panels = measured["held"], measured["panels"]
    else:
        cal, digest = read(folder/"calibration.json", "CALIBRATE", ctx)
        measured = decision.calibrate(cal["arms"], cal["matched_arms"])
        decision.check(measured == cal["result"], "changed calibration")
        held, panels = cal["arms"][0]["held"], cal["arms"][0]["panels"]
    decision.check(pre["result"]["unit"]["held_sha256"] == held, "holdout changed")
    return measured["lock"], dict(preflight=p_hash, sizing=digest, held=held, panels=panels)


def check_panels(arms, inputs):
    if any(arms[0][k] != inputs[k] for k in ("held", "panels")):
        raise ValueError("new evaluation panels")


def cpu_seconds():
    return sum(r.ru_utime + r.ru_stime for r in
               (resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)))


def main():
    start, cpu_start = time.perf_counter(), cpu_seconds()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("PREFLIGHT", "CALIBRATE", "PLAN", "VERIFY", "SCREEN"))
    parser.add_argument("--out", type=Path, default=Path("runs/k15-c1"))
    parser.add_argument("--jobs", type=int, default=5, help="maximum simultaneous seed pairs")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("positive --jobs required")
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    import decision
    import preflight
    cores = sorted(os.sched_getaffinity(0))
    with TemporaryDirectory(prefix="k15-") as tmp:
        root = Path(tmp)
        ctx = context(root)
        report = dict(context=ctx, mode=args.mode, started=datetime.now(timezone.utc).isoformat())
        if args.mode == "PLAN":
            dest = out / "sizing.json"
            report["result"] = sizing()
        elif args.mode == "PREFLIGHT":
            dest = out / "preflight.json"
            report["result"] = preflight.run(root, cores[-1])
        else:
            calibrating = args.mode == "CALIBRATE"
            if calibrating:
                seeds = decision.CAL_SEEDS
                dest = out / "calibration.json"
            else:
                lock, hashes = validate_locks(out, ctx)
                print("verified", json.dumps(lock), flush=True)
                if args.mode == "VERIFY":
                    return
                seeds = lock["seeds"]
                report.update(inputs=hashes, lock=lock)
                dest = out / "screen.json"
                # Persist the exact plan before the first treatment is launched.
                with (out/"screen-plan.json").open("x") as f:
                    json.dump(dict(lock=lock, inputs=hashes), f, sort_keys=True, indent=2)
            deadline = None if calibrating else start + lock["wall_limit_s"]
            rows = pairs(seeds, calibrating, cores[:min(args.jobs, len(seeds))], deadline=deadline)
            if calibrating:
                controls, shifted = rows
                report.update(arms=controls, matched_arms=shifted,
                              worker_timeout_s=decision.WORKER_TIMEOUT_S)
                report["result"] = decision.calibrate(controls, shifted)
            else:
                report["arms"] = rows
                check_panels(rows, hashes)
                decision.check(time.perf_counter()-start <= lock["wall_limit_s"] and
                               cpu_seconds()-cpu_start <= lock["cpu_limit_s"], "SCREEN budget")
                report["result"] = decision.screen(rows, lock)
        report.update(status="PASS", wall_s=time.perf_counter()-start,
                      aggregate_cpu_s=cpu_seconds()-cpu_start)
        if args.mode == "CALIBRATE":
            report["within_5min_wall"] = report["wall_s"] <= 300
        write(dest, report)
        print(f"{args.mode} completed in {report['wall_s']:.2f}s on CPU")
        print(json.dumps(report["result"], indent=2, allow_nan=False))


if __name__ == "__main__":
    cpu_only()
    if sys.argv[1:2] == ["_worker"] and os.environ.get("K15_TEMP"):
        worker()
    else:
        main()
