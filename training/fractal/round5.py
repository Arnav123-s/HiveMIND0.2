"""Round 5: reference verification and a policy-only routed-store comparison.

From the repository root, run
    python -m training.fractal.round5 --record-tests
The reference pass lines are fixed; a reference miss produces reports but a
nonzero exit status. The policy comparison has no performance pass line.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

from . import round5_forgetting, round5_tower, round5_planner
from .round5_report import render_report

BASE = "02b58186e5c7203874395822b81402c07e8355b7"
BRANCH = "codex/fractal-round5"
ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "training" / "reports"


def measure() -> dict:
    """No timers or environment metadata: all returned fields must repeat."""
    return {
        "a1": round5_forgetting.run(),
        "a2": round5_tower.run(),
        "b": round5_planner.run(),
    }


def digest(data: dict) -> str:
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def fresh_measurement() -> tuple[dict, float]:
    """Use a fresh interpreter on each run, rather than reusing any caches."""
    start = perf_counter()
    output = subprocess.run(
        [sys.executable, "-m", "training.fractal.round5", "--measure-only"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    return json.loads(output.stdout), perf_counter() - start


def verify() -> list[dict]:
    test_dir = ROOT / "tests"
    groups = [
        ("round5", sorted(test_dir.glob("test_fractal_round5*.py"))),
        ("all_fractal", sorted(test_dir.glob("test_fractal*.py"))),
        ("full_suite", [test_dir]),
    ]
    records = []
    # Make the recorded commands portable within the checkout (including venv).
    try:
        executable = str(Path(sys.executable).absolute().relative_to(ROOT))
    except ValueError:
        executable = sys.executable
    for label, files in groups:
        if not files:
            raise RuntimeError(f"No tests for {label}")
        command = [executable, "-m", "pytest", "-q",
                   *(str(p.relative_to(ROOT)) for p in files)]
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        records.append({
            "scope": label,
            "command": command,
            "exit_code": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        })
        print(f"{label}: exit {completed.returncode}", flush=True)
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--record-tests", action="store_true",
                        help="record new, all-fractal, and full-suite pytest output")
    parser.add_argument("--measure-only", action="store_true",
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.measure_only:
        print(json.dumps(measure(), allow_nan=False))
        return 0

    first, time1 = fresh_measurement()
    print(f"Measurement 1: {time1:.3f}s; sha256 {digest(first)}", flush=True)
    second, time2 = fresh_measurement()
    print(f"Measurement 2: {time2:.3f}s; sha256 {digest(second)}", flush=True)
    same = first == second and digest(first) == digest(second)
    a_pass = first["a1"]["passed"] and first["a2"]["passed"]
    result = {
        "round4_base": BASE, "branch": BRANCH, "python": sys.version,
        "platform": platform.platform(),
        **first,
        "part_a_passed": a_pass,
        "runtime_seconds": time1,
        "reproducibility": {
            "comparison": "Two fresh interpreter processes; deep equality and canonical JSON SHA-256 of every non-runtime measurement field.",
            "non_runtime_equal": same,
            "first_non_runtime_sha256": digest(first),
            "second_non_runtime_sha256": digest(second),
            "second_run": second,
            "second_runtime_seconds": time2,
        },
        "verification": verify() if args.record_tests else [],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fractal_round5.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "FRACTAL_ROUND5.md").write_text(
        render_report(result), encoding="utf-8"
    )
    tests_pass = all(record["exit_code"] == 0 for record in result["verification"])
    print(f"Part A: {'PASS' if a_pass else 'MISS'}; deterministic: {same}; "
          f"Part B: measured (no pass line); recorded tests exit zero: {tests_pass}")
    return 0 if a_pass and same and tests_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
