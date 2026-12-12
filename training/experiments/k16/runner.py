"""K16 coordinator. Both modes start with live checks and a full timing seed."""

import argparse
import math
import os
import resource
import sys
import traceback
from pathlib import Path

from .. import k14_contract as c
from .. import k16_contract as k
from ..k13 import resources
from ..k13.data import require, sha
from ..k13.resources import write_json
from ..k14 import runner as base
from ..k14.audit import read
from . import audit, preflight, timing


def manifest():
    info = base.manifest()
    for path in [
        *Path(__file__).parent.glob("*.py"),
        c.k.HERE / "k16_contract.py",
        Path("tests/test_k16_preflight.py").resolve(),
    ]:
        info["code_sha256"][str(path.relative_to(Path.cwd()))] = sha(path.read_bytes())
    return dict(
        info,
        arms=k.ARMS,
        floors=k.LINES,
        strict=sorted(k.STRICT),
        upper_t=k.UPPER_T,
        lower_t=k.stats.LOWER_T,
        limits=c.TIME_LIMITS,
    )


def delta(budget, start):
    end = budget.receipt()
    return {key: end[key] - start[key] for key in ("cpu_seconds", "wall_seconds")}


def reduce_rows(rows):
    for row in rows:
        for arm, name in (("N", "n"), ("F", "s")):
            times = row["costs"][arm]
            require(
                row[name + "_ns"] == times["bcd_ns"]
                and row[name + "_read"] == times["read_ns"],
                "cost mismatch",
            )
    overall, bounds = k.decide(rows)
    return {
        "overall": overall,
        "bounds": bounds,
        "retention": k.verdict(bounds, k.RETENTION) if bounds else "INCONCLUSIVE",
    }


def seed_run(job, args, seed, pilot, report):
    label = "pilot" if pilot else f"seed-{seed}"
    directory = args.out / label
    directory.mkdir()
    workers = {}
    start = job.budget.receipt()
    for arm in audit.order(seed):
        cmd = [
            sys.executable,
            "-m",
            __package__ + ".worker",
            str(directory),
            str(seed),
            arm,
            "PILOT" if pilot else "SCREEN",
        ]
        row = job.child(f"{label}-{arm}", cmd, directory / f"{arm}.log")
        workers[arm] = row
        report["workers"].append(row)
        base.check_worker(row)
    elapsed = delta(job.budget, start)
    start = job.budget.receipt()
    write_json(directory / "meter.json", list(workers.items()))
    row = audit.check_seed(directory, seed, workers, args.archive, pilot=pilot)
    path = directory / "recomputed.json"
    write_json(path, row)
    require(read(path) == row, "serialization drift")
    for artifact in ("bank", "D.pages", "*.pt", "*.views"):
        for temporary in directory.glob(artifact):
            temporary.unlink()
    audit_cost = delta(job.budget, start)
    if not pilot:
        # Only a successfully audited, completed seed supplies independent
        # evidence of a per-process breach. Never infer ratios from a partial job.
        report["verified_breaches"].extend(
            f"{seed} {reason}"
            for reason in k.stats.cost_breaches(
                row["s_peak"], row["n_peak"], row["a_peak"]
            )
        )
        report["pairs"].append(row)
        return
    # Exercise eight reads, comparisons, bounds and result serialization without
    # using the timing fixture as evidence or assigning it a screen verdict.
    start = job.budget.receipt()
    fixture = [dict(read(path), seed=s) for s in c.SEEDS]
    scratch = directory / "timing-only.json"
    write_json(scratch, reduce_rows(fixture))
    scratch.unlink()
    cross = delta(job.budget, start)
    memory = job.memory_receipt()
    # Workers are serial. Allow the largest child to coincide with the
    # coordinator's high-water mark even if they peaked at different times.
    peak = max(
        memory["peak_bytes"],
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        + max(w["peak_bytes"] for w in report["workers"]),
    )
    passed = (
        memory["job_ceiling_bytes"] == c.JOB_BYTES
        and memory["measurement_verified"]
        and not memory["memory_stops"]
        and row["lost"] >= 64
        and row["gains"][-1] >= 0.10
        and not k.stats.cost_breaches(row["s_peak"], row["n_peak"], row["a_peak"])
    )
    projection = timing.project(
        directory,
        workers,
        elapsed,
        audit_cost,
        cross,
        job.budget.receipt(),
        peak,
        passed,
        memory["swap_peak_bytes"],
    )
    report["projection"] = projection
    report["signal"] = {"lost": row["lost"], "d_bpb_drop": row["gains"][-1]}
    write_json(args.out / "projection.json", projection)
    print("Projected", projection, flush=True)


def run(job, args, report):
    write_json(args.out / "manifest.json", manifest())
    log = args.out / "preflight.log"
    command = [sys.executable, "-m", __package__ + ".preflight"]
    tests = job.child("preflight", command, log)
    report["workers"].append(tests)
    base.check_worker(tests)
    count = sum(preflight.EXPECTED.values())
    require(log.read_text().rstrip().endswith(f"PASS ALL {count}"), "preflight receipt")
    report["preflight"] = {"passed": count, "skipped": 0}
    print(f"{count}/{count} passed. Starting unscored pilot.", flush=True)
    seed_run(job, args, c.SEEDS[0], True, report)
    if not report["projection"]["may_launch"]:
        return "ABORT_PROJECTION_OR_SIGNAL"
    if args.mode == "PILOT":
        return "PILOT_PASS"
    for seed in c.SEEDS:
        report["screen_launched"] = True
        seed_run(job, args, seed, False, report)
        if report["verified_breaches"]:
            report["decision"] = {
                "overall": k.decide([], valid=False, verified_breach=True)[0]
            }
            return "STOP_COST"
    saved = [read(args.out / f"seed-{s}" / "recomputed.json") for s in c.SEEDS]
    require(saved == report["pairs"], "cross-seed record drift")
    report["decision"] = reduce_rows(saved)
    return "COMPLETE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("PILOT", "SCREEN"))
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prior-cpu-seconds", type=float, default=0.0)
    parser.add_argument("--prior-wall-seconds", type=float, default=0.0)
    args = parser.parse_args()
    require(
        all(
            math.isfinite(x) and x >= 0
            for x in (args.prior_cpu_seconds, args.prior_wall_seconds)
        ),
        "prior time",
    )
    budget = timing.ScreenBudget(prior_cpu_seconds=args.prior_cpu_seconds)
    budget.start_wall -= args.prior_wall_seconds
    resources.cpu_environment()
    os.environ.update(
        K13_ARCHIVE=str(args.archive.resolve()), K13_MANIFEST=str(c.k.MANIFEST)
    )
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "mode": args.mode,
        "status": "STOPPED",
        "screen_launched": False,
        "workers": [],
        "pairs": [],
        "decision": None,
        "verified_breaches": [],
    }
    try:
        with timing.supervised(budget) as job:
            try:
                report["status"] = run(job, args, report)
            finally:
                report.update(budget=budget.receipt(), job_memory=job.memory_receipt())
    except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - preserve failure receipt
        report["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        if report["screen_launched"]:
            report["decision"] = {
                "overall": k.decide(
                    [], valid=False, verified_breach=bool(report["verified_breaches"])
                )[0]
            }
    write_json(args.out / "summary.json", report)
    print(report["status"], args.out, flush=True)
    return int(report["status"] not in ("PILOT_PASS", "COMPLETE"))
