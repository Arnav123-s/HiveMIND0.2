"""Supervised CPU preflight, unscored pilot, A to B diagnostic and gated screen."""

import argparse
import os
import sys
import traceback
from pathlib import Path

from .. import k14_contract as c
from ..k13 import resources
from ..k13.data import require, sha
from ..k13.resources import write_json
from ..k14 import runner as base
from ..k14.audit import read
from . import audit, distill, preflight, stats, timing
from .replay import DIAGNOSTIC_SEED


def manifest():
    info = base.manifest()
    for path in [
        *Path("training/experiments/k19b").glob("*.py"),
        *Path("tests").glob("test_k19b*.py"),
        Path("docs/k19b-soft-rehearsal.md"),
    ]:
        info["code_sha256"][str(path)] = sha(path.read_bytes())
    return dict(info, seeds=stats.SEEDS, arms=stats.ARMS, floors=stats.LINES,
                lower_t=stats.LOWER_T, upper_t=stats.UPPER_T, margin=timing.MARGIN,
                job_bytes=timing.JOB_BYTES, limits=c.TIME_LIMITS, top_k=distill.K,
                temperature=distill.TEMPERATURE, diagnostic_seed=DIAGNOSTIC_SEED)


def seed_run(job, args, report, seed, mode):
    label = f"seed-{seed}" if mode == "SCREEN" else mode.lower()
    directory = args.out / label
    directory.mkdir()
    workers = {}
    for role in audit.order(seed, mode):
        print(label, role, flush=True)
        cmd = [sys.executable, "-m", __package__ + ".worker", str(directory),
               str(seed), role, mode]
        meter = job.child(f"{label}-{role}", cmd, directory / f"{role}.log")
        report["workers"].append(meter)
        base.check_worker(meter)
        workers[role] = meter
    write_json(directory / "meter.json", list(workers.items()))
    row = audit.check_seed(directory, seed, workers, args.archive, mode)
    path = directory / "recomputed.json"
    write_json(path, row)
    require(read(path) == row, "serialization drift")
    for name in ("A400.pt", "C624.pt", "rows"):
        (directory / name).unlink(missing_ok=True)
    return row


def pilot_run(job, args, report):
    start = job.budget.receipt()
    row = seed_run(job, args, report, stats.SEEDS[0], "PILOT")
    # Exercise paired reduction without judging a single candidate result.
    if row["acquired"]:
        fixture = [read(args.out / "pilot" / "recomputed.json") for _ in stats.SEEDS]
        path = args.out / "pilot" / "dry.json"
        write_json(path, stats.limits(fixture))
        require(read(path).keys() == stats.LINES.keys(), "reducer coverage")
        path.unlink()
    incurred = job.budget.receipt()
    pilot = {k: incurred[k] - start[k] for k in timing.CLOCKS}
    mem = job.memory_receipt()
    qualified = (mem["measurement_verified"] and not mem["memory_stops"]
                 and mem["job_ceiling_bytes"] == timing.JOB_BYTES and stats.pilot_signal(row))
    peak = timing.peak_bytes(job, report["workers"])
    projection = timing.project(pilot, incurred, peak, qualified, mem["swap_peak_bytes"], row["costs"])
    report["signal"] = {k: row[k] for k in ("acquired", "lost", "f_lost", "gains")}
    report["projection"] = projection
    write_json(args.out / "projection.json", projection)
    print("Projected", projection, flush=True)
    return projection["may_launch"]


def verified_pass(root, archive, current):
    """A future launch requires intact diagnostic logs from the same code and spec."""
    require(root is not None, "SCREEN requires --diagnostic-dir")
    require(read(root / "manifest.json")["code_sha256"] == current["code_sha256"],
            "diagnostic source mismatch")
    folder = root / "diagnostic"
    workers = dict(read(folder / "meter.json"))
    for role, worker in workers.items():
        worker["log"] = str(folder / f"{role}.log")
    row = audit.check_seed(folder, DIAGNOSTIC_SEED, workers, archive, "DIAGNOSTIC")
    require(row == read(folder / "recomputed.json"), "diagnostic receipt drift")
    return row["verdict"] == "PASS"


def run(job, args, report):
    current = manifest()
    write_json(args.out / "manifest.json", current)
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
    if args.mode == "DIAGNOSTIC":
        row = seed_run(job, args, report, DIAGNOSTIC_SEED, "DIAGNOSTIC")
        report["diagnostic"] = row
        print(row, flush=True)
        return "DIAGNOSTIC_" + row["verdict"]
    if args.mode == "SCREEN" and not verified_pass(args.diagnostic_dir, args.archive, current):
        return "ABORT_DIAGNOSTIC_DROP"
    if not pilot_run(job, args, report):
        return "ABORT_PILOT"
    if args.mode == "PILOT":
        return "PILOT_PASS"
    require(args.mode == "SCREEN", "unknown mode")
    report["screen_launched"] = True
    for seed in stats.SEEDS:
        report["pairs"].append(seed_run(job, args, report, seed, "SCREEN"))
    saved = [read(args.out / f"seed-{s}" / "recomputed.json") for s in stats.SEEDS]
    require(saved == report["pairs"], "cross-seed record drift")
    require(timing.peak_bytes(job, report["workers"]) < timing.JOB_BYTES, "job ceiling")
    report["decision"] = stats.decide(saved)
    return "COMPLETE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("PREFLIGHT", "PILOT", "DIAGNOSTIC", "SCREEN"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--diagnostic-dir", type=Path)
    parser.add_argument("--prior-cpu-seconds", type=float, default=0.0)
    parser.add_argument("--prior-wall-seconds", type=float, default=0.0)
    args = parser.parse_args()
    budget = timing.ScreenBudget(args.prior_cpu_seconds, args.prior_wall_seconds)
    resources.cpu_environment()
    os.environ.update(K13_ARCHIVE=str(args.archive.resolve()), K13_MANIFEST=str(c.k.MANIFEST))
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(mode=args.mode, status="STOPPED", workers=[], pairs=[],
                  screen_launched=False, decision=None)
    try:
        with timing.supervised(budget) as job:
            try:
                status = run(job, args, report)
            finally:
                report.update(budget=budget.receipt(), job_memory=job.memory_receipt())
        report["status"] = status
    except (Exception, KeyboardInterrupt) as exc:
        traceback.print_exc()
        report["error"] = f"{type(exc).__name__}: {exc}"
        if args.mode == "SCREEN":
            report["decision"] = stats.decide([], valid=False)
    write_json(args.out / "summary.json", report)
    print(report["status"], args.out, flush=True)
    return int(report["status"] not in ("COMPLETE", "PREFLIGHT_PASS", "PILOT_PASS", "DIAGNOSTIC_PASS"))
