"""Round 7 — measure the scale and geometry edges of the round-6 store.

From the repository root::

    python -m training.fractal.round7 --record-tests

Every plaquette candidate (even one the allocator does not select) must decode
exactly. Two fresh processes must agree on all measurement fields before reports
are written. Runtime/test execution metadata is kept outside that comparison.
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

from .round7_part_a import run_part_a
from .round7_part_b import run_part_b
from .round7_part_c import run_part_c
from .round7_report import render_report

BASE = "ddfee5ebd812edb3042eeab075f7eeb198f058d1"
BASE_BRANCH = "codex/fractal-round6"
BRANCH = "codex/fractal-round7"
ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "training" / "reports"


def measure() -> dict:
    """No timers, platform metadata, or other non-measurement fields."""
    return {"part_a": run_part_a(), "part_b": run_part_b(), "part_c": run_part_c()}


def digest(data: dict) -> str:
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def fresh_measurement() -> tuple[dict, float]:
    start = perf_counter()
    completed = subprocess.run(
        [sys.executable, "-m", "training.fractal.round7", "--measure-only"],
        cwd=ROOT, text=True, capture_output=True,
    )
    if completed.returncode:
        raise RuntimeError(
            f"Measurement failed (exit {completed.returncode}):\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    return json.loads(completed.stdout), perf_counter() - start


def verify() -> list[dict]:
    """Record commands and verbatim output without hiding an unrelated failure."""
    test_dir = ROOT / "tests"
    groups = [
        ("round7", sorted(test_dir.glob("test_fractal_round7*.py"))),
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
        records.append({
            "scope": scope,
            "command": command,
            "exit_code": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        })
        print(f"{scope}: exit {completed.returncode}", flush=True)
    return records


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--record-tests", action="store_true",
                        help="run and record round-7, all-fractal and full-suite pytest")
    parser.add_argument("--measure-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.measure_only:
        print(json.dumps(measure(), allow_nan=False))
        return 0

    first, first_time = fresh_measurement()
    first_hash = digest(first)
    print(f"Measurement 1: {first_time:.3f}s; sha256 {first_hash}", flush=True)
    second, second_time = fresh_measurement()
    second_hash = digest(second)
    print(f"Measurement 2: {second_time:.3f}s; sha256 {second_hash}", flush=True)
    if first != second or first_hash != second_hash:
        raise RuntimeError("Non-runtime measurements differ; refusing to publish reports")

    verification = verify() if args.record_tests else []
    if any(t["exit_code"] != 0 for t in verification
           if t["scope"] in {"round7", "all_fractal"}):
        raise RuntimeError("Fractal tests failed; refusing to publish reports")
    result = {
        "round6_base": BASE,
        "base_branch": BASE_BRANCH,
        "branch": BRANCH,
        "python": sys.version,
        "platform": platform.platform(),
        **first,
        "runtime_seconds": first_time,
        "reproducibility": {
            "comparison": "Two fresh Python processes; deep equality and canonical JSON SHA-256 of every non-runtime measurement field.",
            "non_runtime_equal": True,
            "first_non_runtime_sha256": first_hash,
            "second_non_runtime_sha256": second_hash,
            "second_runtime_seconds": second_time,
            "second_run": second,
        },
        "verification": verification,
    }
    # Render both before writing either; don't publish incomplete reports if
    # rendering uncovers missing measurement fields.
    json_report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    markdown = render_report(result)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fractal_round7.json").write_text(json_report, encoding="utf-8")
    (args.output_dir / "FRACTAL_ROUND7.md").write_text(markdown, encoding="utf-8")
    print("Non-runtime measurements identical; reports generated.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
