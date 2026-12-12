"""Serial, supervised K22 preflight, unscored pilot and gated CPU screen."""

import argparse
import math
import os
import sys
import traceback
from pathlib import Path

from .. import k14_contract as c
from ..k13 import resources
from ..k13.data import require, sha
from ..k13.resources import write_json
from ..k14.audit import read
from ..k14.runner import check_worker
from ..k16.runner import manifest as inherited_manifest
from . import audit, preflight, stats, timing


def manifest():
    info = inherited_manifest()
    for path in [
        *Path(__file__).resolve().parent.glob("*.py"),
        *Path("tests").glob("test_k22*preflight.py"),
        Path("docs/k22-unbounded-forever-retention.md"),
    ]:
        key = str(path.resolve().relative_to(Path.cwd()))
        info["code_sha256"][key] = sha(path.read_bytes())
    # The inherited reservoir settings apply only to F.
    replay = {k: info.pop(k) for k in ("replay_rows", "slots")}
    return dict(
        info,
        arms={"N": "bare", "F": replay, "T": "K22",
              "L": "target omitted", "H": "matched sham"},
        job_bytes=timing.JOB_BYTES,
        gpu_count=0,
        threads={**resources.THREAD_ENV, "MALLOC_ARENA_MAX": "1"},
        floors=stats.LINES,
        strict=sorted(stats.STRICT),
        upper_t=stats.UPPER_T,
        lower_t=stats.LOWER_T,
        preflight=preflight.EXPECTED,
    )


def child(job, report, label, command, log):
    meter = job.child(label, command, log)
    report["workers"].append(meter)
    check_worker(meter)
    require(
        meter["measurement_verified"] is True
        and meter["job_ceiling_bytes"] == timing.JOB_BYTES
        and meter["samples"] > 0 and meter["peak_bytes"] > 0
        and all(timing.positive(meter[k]) for k in ("cpu_seconds", "wall_seconds")),
        "missing worker measurements",
    )
    timing.check_job(job, report["workers"])
    return meter


def seed_run(job, args, seed, pilot, report):
    start = job.budget.receipt()
    label = "pilot" if pilot else f"seed-{seed}"
    directory = args.out / label
    directory.mkdir()
    workers = {}
    for arm in audit.order(seed):
        cmd = [
            sys.executable, "-m", __package__ + ".worker",
            str(directory), str(seed), arm, "PILOT" if pilot else "SCREEN",
        ]
        workers[arm] = child(job, report, f"{label}-{arm}", cmd, directory / f"{arm}.log")
    write_json(directory / "meter.json", list(workers.items()))
    row = audit.check_seed(directory, seed, workers, args.archive, pilot=pilot)
    path = directory / "recomputed.json"
    write_json(path, row)
    require(read(path) == row and row["seed"] == seed, "seed record drift")
    for spool in directory.glob("*.views"):
        spool.unlink()
    peak = timing.check_job(job, report["workers"])
    if not pilot:
        report["pairs"].append(row)
        return
    projection = timing.project(start, job.budget.receipt(), peak, row)
    report["projection"] = projection
    write_json(args.out / "projection.json", projection)
    print("Projected", projection, flush=True)


def run(job, args, report):
    write_json(args.out / "manifest.json", manifest())
    log = args.out / "preflight.log"
    cmd = [sys.executable, "-m", __package__ + ".preflight"]
    child(job, report, "preflight", cmd, log)
    count = sum(preflight.EXPECTED.values())
    require(log.read_text().strip().splitlines()[-1:] == [f"PASS ALL {count}"],
            "preflight receipt")
    report["preflight"] = {"passed": count, "skipped": 0}
    print(f"{count}/{count} passed. Zero skips.", flush=True)
    if args.mode == "PREFLIGHT":
        return "PREFLIGHT_PASS"
    seed_run(job, args, c.SEEDS[0], True, report)
    if report["projection"]["may_launch"] is not True:
        return "ABORT_PROJECTION_OR_SIGNAL"
    if args.mode == "PILOT":
        return "PILOT_PASS"
    require(args.mode == "SCREEN", "unregistered mode")
    for seed in c.SEEDS:
        report["screen_launched"] = True
        seed_run(job, args, seed, False, report)
    saved = [read(args.out / f"seed-{s}" / "recomputed.json") for s in c.SEEDS]
    require(saved == report["pairs"], "cross-seed record drift")
    report["decision"] = stats.decide(saved)
    return "COMPLETE"


def main(start=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("PREFLIGHT", "PILOT", "SCREEN"))
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prior-cpu-seconds", type=float, default=0.0)
    parser.add_argument("--prior-wall-seconds", type=float, default=0.0)
    args = parser.parse_args()
    require(all(math.isfinite(x) and x >= 0 for x in
                (args.prior_cpu_seconds, args.prior_wall_seconds)), "prior time")
    budget = timing.ScreenBudget(start_wall=start, prior_cpu_seconds=args.prior_cpu_seconds)
    budget.start_wall -= args.prior_wall_seconds
    resources.cpu_environment()
    os.environ.update(
        K13_ARCHIVE=str(args.archive.resolve()), K13_MANIFEST=str(c.k.MANIFEST),
        MALLOC_ARENA_MAX="1",
    )
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(mode=args.mode, status="STOPPED", screen_launched=False,
                  workers=[], pairs=[], decision=None)
    receipt = args.out / "summary.json"
    pending = args.out / "summary.pending"
    try:
        with timing.supervised(budget) as job:
            try:
                report["status"] = run(job, args, report)
                report["peak_bytes"] = timing.check_job(job, report["workers"])
            finally:
                report.update(budget=budget.receipt(), job_memory=job.memory_receipt())
            # Publish a verdict only after checking the final serialization cost.
            write_json(pending, report)
            timing.check_job(job, report["workers"])
        pending.replace(receipt)
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="STOPPED", error=f"{type(exc).__name__}: {exc}",
                      budget=budget.receipt(), decision={"overall": "INCONCLUSIVE"})
        write_json(pending, report)
        pending.replace(receipt)
        traceback.print_exc()
    print(report["status"], args.out, flush=True)
    return int(report["status"] not in ("PREFLIGHT_PASS", "PILOT_PASS", "COMPLETE"))
