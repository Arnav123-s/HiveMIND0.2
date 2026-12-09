"""Reproduce round 2 without changing the training/generation path.

Measurement misses are data, not execution errors. By default the command
writes both reports and exits zero after completing the measurements; use
--strict to request a nonzero status if any Part A line or Part C check/bit
claim misses. Part B has diagnostic readings rather than acceptance gates.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from . import round2_depth, round2_learner, round2_sieve
from .round2_report import render_report

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "training" / "reports"
ROUND1_BASE = "2419393626e134cd8ed9f18cfcb9fc6fe872b25f"


def measure() -> dict:
    """All three parts always run, even when a prior part misses a line."""
    result = {
        "round1_base": ROUND1_BASE,
        "python": sys.version,
        "platform": platform.platform(),
    }
    start = perf_counter()
    for key, module in (
        ("part_a", round2_sieve),
        ("part_b", round2_depth),
        ("part_c", round2_learner),
    ):
        t = perf_counter()
        result[key] = module.run()
        result[key]["runtime_seconds"] = perf_counter() - t
        print(f"{key} measured in {result[key]['runtime_seconds']:.3f}s", flush=True)
    result["runtime_seconds"] = perf_counter() - start
    return result


def verify() -> list[dict]:
    """Record verbatim output and statuses; pytest is only an optional runner.

    The experiments and their new tests themselves use only the stdlib.
    When the project virtualenv exists, use its existing pytest installation
    for the repository's normal suite; never install dependencies here.
    """
    pytest_python = ROOT / ".venv" / "bin" / "python"
    if not pytest_python.is_file():
        pytest_python = Path(sys.executable)
    fractal_tests = [
        str(p.relative_to(ROOT)) for p in sorted((ROOT / "tests").glob("test_fractal*.py"))
    ]
    commands = [
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p",
         "test_fractal*.py", "-v"],
        [str(pytest_python), "-m", "pytest", "-q", *fractal_tests],
        [str(pytest_python), "-m", "pytest", "-q", "tests"],
    ]
    runs = []
    for command in commands:
        start = perf_counter()
        proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        display = [
            "python" if arg == sys.executable else
            ".venv/bin/python" if arg == str(ROOT / ".venv" / "bin" / "python") else arg
            for arg in command
        ]
        runs.append({
            "command": display,
            "exit_code": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "runtime_seconds": perf_counter() - start,
        })
        print(f"{' '.join(display)}: exit {proc.returncode}", flush=True)
    return runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-tests", action="store_true",
                        help="run the fractal tests and full repository suite, retaining logs")
    parser.add_argument("--strict", action="store_true",
                        help="exit 1 if a fixed Part A or C line misses")
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR,
                        help="where to write fractal_round2.json and FRACTAL_ROUND2.md")
    args = parser.parse_args(argv)
    result = measure()
    if args.record_tests:
        result["verification"] = verify()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fractal_round2.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "FRACTAL_ROUND2.md").write_text(
        render_report(result), encoding="utf-8"
    )
    print(f"Reports written to {args.output_dir}", flush=True)
    if args.strict:
        return int(not (all(result["part_a"]["pass_lines"].values())
                        and result["part_c"]["checks_passed"]
                        and result["part_c"]["claim_met"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
