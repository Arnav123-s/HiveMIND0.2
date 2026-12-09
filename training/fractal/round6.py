"""Round 6: allocation audit, plaquette representation, and literal fixtures.

Run from the repository root::

    python -m training.fractal.round6 --record-tests

The report labels the scientific outcomes using the fixed measurement lines,
not the process exit code. Two fresh processes must agree on every non-runtime
measurement field. Tests are recorded separately from the measurement digest.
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

from .round6_part_a import run_part_a
from .round6_part_b import run_part_b
from .round6_part_c import run_part_c
from .round6_report import render_report

BASE = "df99559a9bf1185195e9da12c23497f81bb38afc"
BRANCH = "codex/fractal-round6"
ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "training" / "reports"


def measure() -> dict:
    """Return only deterministic measurements (no timestamps or timers)."""
    return {"part_a": run_part_a(), "part_b": run_part_b(), "part_c": run_part_c()}


def digest(data: dict) -> str:
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def fresh_measurement() -> tuple[dict, float]:
    start = perf_counter()
    completed = subprocess.run(
        [sys.executable, "-m", "training.fractal.round6", "--measure-only"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    return json.loads(completed.stdout), perf_counter() - start


def verify() -> list[dict]:
    """Keep commands, exit codes and unedited stdout/stderr for each scope."""
    test_dir = ROOT / "tests"
    groups = [
        ("round6", sorted(test_dir.glob("test_fractal_round6*.py"))),
        ("all_fractal", sorted(test_dir.glob("test_fractal*.py"))),
        ("full_suite", [test_dir]),
    ]
    try:
        executable = str(Path(sys.executable).absolute().relative_to(ROOT))
    except ValueError:
        executable = sys.executable
    records = []
    for scope, files in groups:
        if not files:
            raise RuntimeError(f"No tests for {scope}")
        command = [executable, "-m", "pytest", "-q",
                   *(str(p.relative_to(ROOT)) for p in files)]
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        records.append({"scope": scope, "command": command,
                        "exit_code": completed.returncode,
                        "stdout": completed.stdout, "stderr": completed.stderr})
        print(f"{scope}: exit {completed.returncode}", flush=True)
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--record-tests", action="store_true",
                        help="record round-6, all-fractal, and full-suite pytest output")
    parser.add_argument("--measure-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.measure_only:
        print(json.dumps(measure(), allow_nan=False))
        return 0

    first, first_time = fresh_measurement()
    print(f"Measurement 1: {first_time:.3f}s; sha256 {digest(first)}", flush=True)
    second, second_time = fresh_measurement()
    print(f"Measurement 2: {second_time:.3f}s; sha256 {digest(second)}", flush=True)
    same = first == second and digest(first) == digest(second)
    result = {
        "round5_base": BASE, "branch": BRANCH, "python": sys.version,
        "platform": platform.platform(), **first,
        "runtime_seconds": first_time,
        "reproducibility": {
            "comparison": "Two fresh Python processes; deep equality and canonical JSON SHA-256 of every non-runtime measurement field.",
            "non_runtime_equal": same,
            "first_non_runtime_sha256": digest(first),
            "second_non_runtime_sha256": digest(second),
            "second_runtime_seconds": second_time,
            "second_run": second,
        },
        "verification": verify() if args.record_tests else [],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fractal_round6.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output_dir / "FRACTAL_ROUND6.md").write_text(
        render_report(result), encoding="utf-8")
    experiment_tests_pass = all(t["exit_code"] == 0 for t in result["verification"]
                                if t["scope"] in {"round6", "all_fractal"})
    print(f"Non-runtime results equal: {same}; fractal test scopes passed: {experiment_tests_pass}")
    return 0 if same and experiment_tests_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
