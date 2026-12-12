"""Guarded K19 preflight, unscored sizing and eight-seed record run."""

import argparse
import os
import sys
import traceback
from pathlib import Path

from .. import k14_contract as stream
from ..k13 import resources
from ..k13.data import require, sha
from ..k13.resources import write_json
from ..k14 import runner as base
from ..k14.audit import read
from . import audit, preflight, stats, timing


def manifest():
    info = base.manifest()
    for path in [
        *Path("training/experiments/k19").glob("*.py"),
        *Path("tests").glob("test_k19*preflight.py"),
        Path("docs/k19-forever-retention.md"),
    ]:
        info["code_sha256"][str(path)] = sha(path.read_bytes())
    return dict(
        info,
        arms=stats.ARMS,
        floors=stats.LINES,
        strict=sorted(stats.STRICT),
        t=stats.CRITICAL,
        margin=timing.MARGIN,
        job_bytes=timing.JOB_BYTES,
        limits=stream.TIME_LIMITS,
    )


def seed_run(job, args, report, seed, pilot):
    label = "pilot" if pilot else f"seed-{seed}"
    directory = args.out / label
    directory.mkdir()
    workers = {}
    for role in audit.order(seed):
        print(label, role, flush=True)
        cmd = [
            sys.executable,
            "-m",
            __package__ + ".worker",
            str(directory),
            str(seed),
            role,
            "PILOT" if pilot else "SCREEN",
        ]
        meter = job.child(f"{label}-{role}", cmd, directory / f"{role}.log")
        report["workers"].append(meter)
        base.check_worker(meter)
        workers[role] = meter
    write_json(directory / "meter.json", list(workers.items()))
    row = audit.check_seed(directory, seed, workers, args.archive, pilot)
    path = directory / "recomputed.json"
    write_json(path, row)
    require(read(path) == row, "serialization drift")
    (directory / "A400.pt").unlink()
    (directory / "rows").unlink()
    return row


def pilot_run(job, args, report):
    start = job.budget.receipt()
    row = seed_run(job, args, report, stream.SEEDS[0], True)
    # Exercise cross-seed I/O, paired statistics and serialization on disposable
    # copies of synthetic outcomes. No decision or promotion of pilot records.
    if row["acquired"]:
        fixture = [read(args.out / "pilot" / "recomputed.json") for _ in stream.SEEDS]
        scratch = args.out / "pilot" / "dry.json"
        write_json(scratch, stats.limits(fixture))
        require(len(read(scratch)) == len(stats.LINES), "reducer coverage")
        scratch.unlink()
    incurred = job.budget.receipt()
    pilot = {k: incurred[k] - start[k] for k in timing.CLOCKS}
    mem = job.memory_receipt()
    qualified = (
        mem["measurement_verified"]
        and not mem["memory_stops"]
        and mem["job_ceiling_bytes"] == timing.JOB_BYTES
        and row["acquired"] >= 128
        and row["lost"] >= 64
        and row["lost"] * 100 >= 3 * row["acquired"]
        and row["gains"][-1] >= 0.10
    )
    peak = timing.peak_bytes(job, report["workers"])
    projection = timing.project(pilot, incurred, peak, qualified, mem["swap_peak_bytes"])
    report["signal"] = {
        "acquired": row["acquired"],
        "lost": row["lost"],
        "d_gain": row["gains"][-1],
    }
    report["projection"] = projection
    write_json(args.out / "projection.json", projection)
    print("Projected", projection, flush=True)
    return projection["may_launch"]


def run(job, args, report):
    write_json(args.out / "manifest.json", manifest())
    log = args.out / "preflight.log"
    child = job.child("preflight", [sys.executable, "-m", __package__ + ".preflight"], log)
    report["workers"].append(child)
    base.check_worker(child)
    count = sum(preflight.EXPECTED.values())
    require(log.read_text().rstrip().endswith(f"PASS ALL {count}"), "preflight receipt")
    report["preflight"] = {"passed": count, "skipped": 0}
    print(f"{count}/{count} checks passed", flush=True)
    if args.mode == "PREFLIGHT":
        return "PREFLIGHT_PASS"
    if not pilot_run(job, args, report):
        return "ABORT_PROJECTION_OR_SIGNAL"
    if args.mode == "PILOT":
        return "PILOT_PASS"
    report["screen_launched"] = True
    for seed in stream.SEEDS:
        report["pairs"].append(seed_run(job, args, report, seed, False))
    saved = [read(args.out / f"seed-{s}" / "recomputed.json") for s in stream.SEEDS]
    require(saved == report["pairs"], "cross-seed record drift")
    require(timing.peak_bytes(job, report["workers"]) < timing.JOB_BYTES, "job ceiling")
    report["decision"] = stats.decide(saved)
    return "COMPLETE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("PREFLIGHT", "PILOT", "SCREEN"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior-cpu-seconds", type=float, default=0.0)
    parser.add_argument("--prior-wall-seconds", type=float, default=0.0)
    args = parser.parse_args()
    budget = timing.ScreenBudget(args.prior_cpu_seconds, args.prior_wall_seconds)
    resources.cpu_environment()
    os.environ.update(
        K13_ARCHIVE=str(args.archive.resolve()), K13_MANIFEST=str(stream.k.MANIFEST)
    )
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "mode": args.mode,
        "status": "STOPPED",
        "workers": [],
        "pairs": [],
        "screen_launched": False,
        "decision": None,
    }
    try:
        with timing.supervised(budget) as job:
            try:
                status = run(job, args, report)
            finally:
                report.update(budget=budget.receipt(), job_memory=job.memory_receipt())
        report["status"] = status
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - preserve stop receipt
        traceback.print_exc()
        report["error"] = f"{type(exc).__name__}: {exc}"
        if args.mode == "SCREEN":
            report["decision"] = stats.decide([], valid=False)
    write_json(args.out / "summary.json", report)
    print(report["status"], args.out, flush=True)
    return int(report["status"] not in ("COMPLETE", "PREFLIGHT_PASS", "PILOT_PASS"))
