"""K14-F coordinator. Both modes require a fresh pilot under the same watchdog."""

import argparse
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from datetime import UTC, datetime
from pathlib import Path

from .. import k14_contract as c
from ..k13 import data, resources
from ..k13.data import require
from ..k13.resources import write_json
from . import audit, meter, preflight, stats, timing


def manifest():
    files = list(Path("tests").glob("test_k1[34]*preflight.py"))
    root = Path("training/experiments")
    for directory in ("k13", "k14"):
        files.extend((root / directory).glob("*.py"))
    files.extend(root / name for name in ["k14_contract.py", *c.k.PINNED_FILES])
    return {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "code_sha256": {str(p): data.sha(p.read_bytes()) for p in sorted(files)},
        "k11_manifest": c.k.MANIFEST_SHA,
        "archive": c.k.ARCHIVE_SHA,
        "seeds": c.SEEDS,
        "arms": c.ARMS,
        "tasks": c.TASKS,
        "steps": c.STEPS,
        "offsets": c.OFFSETS,
        "panel_windows": c.PANEL,
        "predictions_per_window": c.k.CONTEXT,
        "adamw": c.ADAM_LRS,
        "post_a_eta": c.POST_A_ETA,
        "fresh_rows": 64,
        "replay_rows": 4,
        "slots": 4096,
        "floors": stats.LINES,
        "job_bytes": c.JOB_BYTES,
        "threads": resources.THREAD_ENV,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            None,
        ),
        "host": "Colab CPU" if os.environ.get("COLAB_RELEASE_TAG") else "local CPU",
    }


def check_worker(row):
    require(
        row["returncode"] == 0
        and not row["stop_reason"]
        and row["measurement_verified"]
        and not row["swap_peak_bytes"],
        f"{row['label']} stopped, see {row['log']}",
    )


def verified_breaches(worker):
    # An interrupted F can already prove an excess over a completed N.
    phases = worker["child_phases"]
    reasons = []
    for a in "AF":
        if a in phases and phases[a]["peak_bytes"] >= 10**9:
            reasons.append(f"{a} reached the absolute RAM limit")
    if (
        all(a in phases for a in "NF")
        and (Path(worker["log"]).parent / "N.complete").exists()
    ) and phases["F"]["peak_bytes"] - phases["N"]["peak_bytes"] > 50_000_000:
        reasons.append("F exceeded N child RAM by more than 50 MB")
    return reasons


def run(job, args, report):
    out = args.out
    workers = report["workers"]
    write_json(out / "manifest.json", manifest())
    log = out / "preflight.log"
    print("Running live K13 and K14-F checks", flush=True)
    tests = job.child(
        "preflight", [sys.executable, "-m", __package__ + ".preflight"], log
    )
    workers.append(tests)
    check_worker(tests)
    count = sum(preflight.EXPECTED.values())
    require(
        log.read_text().rstrip().endswith(f"PASS ALL {count}"),
        "missing pre-flight receipt",
    )
    report["preflight"] = {"passed": count, "skipped": 0, "modules": preflight.EXPECTED}
    print(
        f"{count}/{count} passed. Timing A, N and eight B steps per remaining arm.",
        flush=True,
    )

    def seed_run(seed, pilot):
        label = "pilot" if pilot else f"seed-{seed}"
        directory = out / label
        directory.mkdir()
        command = [
            sys.executable,
            "-m",
            __package__ + ".worker",
            str(directory),
            str(seed),
            "PILOT" if pilot else "SCREEN",
        ]
        start = time.process_time()
        row = job.seed_child(label, command, directory)
        row["monitor_cpu_seconds"] = time.process_time() - start
        workers.append(row)
        write_json(directory / "meter.json", row)
        if not pilot:
            report["cost_breaches"].extend(verified_breaches(row))
        check_worker(row)
        result = audit.check_seed(directory, seed, row, args.archive, pilot=pilot)
        write_json(directory / "recomputed.json", result)
        return result

    signal = seed_run(c.SEEDS[0], True)
    report["signal"] = signal
    report["pilot_environment"] = audit.read(out / "pilot/seed.json")
    projection = timing.project(
        audit.read(out / "pilot/samples.json"),
        workers[-1],
        job.budget.receipt(),
        job.memory_receipt(),
        signal,
    )
    ram_issues = verified_breaches(workers[-1])
    if ram_issues:
        projection.update(may_launch=False, ram_issues=ram_issues)
    report["projection"] = projection
    write_json(out / "projection.json", projection)
    print(
        "Projected seconds",
        {k: round(projection[k]["projected_s"], 2) for k in ("cpu", "wall")},
        "N signal",
        signal,
        flush=True,
    )
    if not projection["may_launch"]:
        report["status"] = (
            "ABORT_TIMING"
            if any(
                projection[k]["projected_s"] > c.TIME_LIMITS[k] for k in ("cpu", "wall")
            )
            else "ABORT_SIGNAL_OR_RESOURCES"
        )
        return
    if args.mode == "PILOT":
        report["status"] = "PILOT_PASS"
        return

    require(job.budget.remaining() > 0, "no time remaining")
    report["screen_launched"] = True
    for seed in c.SEEDS:
        print("Screen seed", seed, flush=True)
        pair = seed_run(seed, False)
        report["pairs"].append(pair)
        if report["cost_breaches"]:
            report["status"] = "STOP_COST"
            return
    report["status"] = "COMPLETE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["PILOT", "SCREEN"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--prior-cpu-seconds", type=float, default=0.0)
    parser.add_argument("--prior-wall-seconds", type=float, default=0.0)
    args = parser.parse_args()
    require(
        all(
            math.isfinite(v) and v >= 0
            for v in (args.prior_cpu_seconds, args.prior_wall_seconds)
        ),
        "invalid prior time",
    )
    resources.cpu_environment()
    os.environ["K13_ARCHIVE"] = str(args.archive.resolve())
    os.environ["K13_MANIFEST"] = str(c.k.MANIFEST)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {
        "mode": args.mode,
        "started_utc": datetime.now(UTC).isoformat(),
        "status": "STOPPED",
        "screen_launched": False,
        "workers": [],
        "pairs": [],
        "cost_breaches": [],
        "decision": None,
    }
    try:
        with c.supervised_job(job_class=meter.SeedJob) as job:
            job.budget.start_wall -= args.prior_wall_seconds
            job.budget.prior_cpu_seconds = args.prior_cpu_seconds
            try:
                run(job, args, report)
            finally:
                report.update(
                    budget=job.budget.receipt(), job_memory=job.memory_receipt()
                )
    except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001 - keep a failed-job receipt
        report["error"] = f"{type(error).__name__}: {error}"
        traceback.print_exc()
    finally:
        if report["screen_launched"]:
            report["decision"] = stats.decide(
                report["pairs"],
                valid=report["status"] == "COMPLETE",
                over_budget=bool(report["cost_breaches"]),
            )
        write_json(args.out / "summary.json", report)
        print(report["status"], args.out / "summary.json", flush=True)
    return 1 if report["status"] == "STOPPED" else 0
