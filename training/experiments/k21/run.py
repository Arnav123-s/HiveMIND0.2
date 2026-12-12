"""K21 launcher. SCREEN is separate and requires matching preflight and plan receipts."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
import time

import decision as d
import pairs
import protocol as p
from protocol import check
from sources import PINS, prepare, sha


def encoded(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def write(dest, report):
    digest = sha(encoded(report))
    with dest.open("x") as f:
        json.dump(dict(report, sha256=digest), f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(dest, digest, file=sys.stderr, flush=True)


def read(dest, mode, ctx):
    record = json.loads(dest.read_text())
    digest = record.pop("sha256")
    check(sha(encoded(record)) == digest and record["mode"] == mode and record["context"] == ctx
          and record["status"] == "PASS", f"invalid or stale {mode} receipt")
    return record["result"], digest


def context(root):
    check(not sys.flags.optimize and sys.platform.startswith("linux"), "Linux, assertions required")
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONHASHSEED="0")
    files = prepare(root)
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return dict(protocol="K21/64", upstream=list(PINS), source_sha256=sha(encoded(files)),
                files=files, core=min(os.sched_getaffinity(0)), cpu=cpu, gpu=0, threads=1,
                python=platform.python_version(), versions={lib: version(lib) for lib in ("torch", "numpy")})


def validate_locks(folder, ctx):
    import preflight
    plan, plan_hash = read(folder/"sizing.json", "PLAN", ctx)
    check(plan == p.plan(), "plan drift")
    pre, pre_hash = read(folder/"preflight.json", "PREFLIGHT", ctx)
    preflight.validate(pre, ctx["core"])
    return dict(preflight=pre_hash, sizing=plan_hash, projection=pre["projection"])


def record_screen(folder, report, start, cpu_start):
    # Exclusive launch record survives interruption. No resume or replacement.
    write(folder/"screen-plan.json", report)
    core = report["context"]["core"]
    observations = []
    for seed, order in d.schedule():
        p.reserve(pairs.cpu_seconds()-cpu_start, time.perf_counter()-start)
        pair = pairs.run(seed, order, core, pilot=False)
        write(folder/f"pair-{seed}.json", pair)
        observations.append(pair)
    report["pairs"] = observations
    report["peak_bound_bytes"] = max(pairs.peak_bound(pair["rows"]) for pair in observations)
    check(report["peak_bound_bytes"] < p.RAM, "aggregate RAM")
    return p.screen(observations, core)


def main():
    start, cpu_start = time.perf_counter(), pairs.cpu_seconds()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("PREFLIGHT", "PLAN", "VERIFY", "SCREEN"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    mode = args.mode
    with TemporaryDirectory(prefix="k21-") as tmp:
        ctx = context(Path(tmp))
        report = dict(context=ctx, mode=mode, started=datetime.now(timezone.utc).isoformat())
        if mode == "PLAN":
            dest, result = out/"sizing.json", p.plan()
        elif mode == "PREFLIGHT":
            import preflight
            dest = out/"preflight.json"
            check(not dest.exists(), "use a fresh receipt directory")
            result = preflight.run(ctx["core"])
        else:
            locks = validate_locks(out, ctx)
            print("verified", json.dumps(locks), flush=True)
            if mode == "VERIFY":
                return
            dest = out/"screen.json"
            check(not dest.exists() and not any(out.glob("pair-*.json")), "prior screen evidence")
            report.update(inputs=locks, lock=p.plan())
            result = record_screen(out, report, start, cpu_start)
        report.update(status="COMPLETE" if mode == "SCREEN" else "PASS", result=result,
                      wall_s=time.perf_counter()-start, aggregate_cpu_s=pairs.cpu_seconds()-cpu_start)
        if mode == "SCREEN":
            check(report["wall_s"] <= p.WALL and report["aggregate_cpu_s"] <= p.CPU, "screen budget")
        write(dest, report)
        print(f"{mode} completed in {report['wall_s']:.2f}s on CPU")
        if mode == "PREFLIGHT":
            print(result["passed"], "passed,", result["skipped"], "skipped", result["projection"])
        elif mode == "SCREEN":
            print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
