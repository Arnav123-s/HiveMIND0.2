"""Independent, exact arithmetic audit of the five plaquette-field claims.

Run from the repository root:
    python -m training.fractal.claims_verify --record-tests

False mathematical claims are results, not harness failures. A failed new
regression test or unequal cold-process measurements is a harness failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

BASE = "51e865867e298e5abb88cff2ec5a156ebee6df8c"
BASE_BRANCH = "codex/fractal-round9"
FOLLOWUP_BASE = "e6f13b395d060785689d5c625c7cac334c2b8807"
BRANCH = "codex/fractal-claims-verify"
ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "training" / "reports"


def measure():
    """All numerical results and witnesses, without runtime/test metadata."""
    from .claims_verify_transform import check_order, check_squared
    from .claims_verify_completability import check_completability
    from .claims_verify_rank import check_rank
    from .claims_verify_touch import check_touch

    return {
        "schema_version": 2,
        "base_commit": BASE,
        "base_branch": BASE_BRANCH,
        "fixed_d_followup_base_commit": FOLLOWUP_BASE,
        "branch": BRANCH,
        "checks": {
            "1_order": check_order(),
            "2_squared": check_squared(),
            "3_completability": check_completability(),
            "4_rank_bound": check_rank(),
            "5_touch_count": check_touch(),
        },
    }


def canonical_json(result):
    return json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(result):
    return hashlib.sha256(canonical_json(result).encode("utf-8")).hexdigest()


def fresh_measurement():
    """No cache, random-generator state, or Python objects shared across runs."""
    command = [sys.executable, "-m", "training.fractal.claims_verify", "--measure-only"]
    completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    if completed.returncode:
        raise RuntimeError(f"Measurement failed (exit {completed.returncode}):\n"
                           f"{completed.stdout}\n{completed.stderr}")
    return json.loads(completed.stdout)


def compare_measurements(first, second):
    first_hash, second_hash = digest(first), digest(second)
    if first != second or first_hash != second_hash:
        raise RuntimeError("Cold-process measurements differ; refusing to publish")
    return {
        "comparison": "Two independent Python processes; deep equality and SHA-256 of canonical JSON of every measurement field, including all mismatch records. Test logs are separate and not part of measurement equality.",
        "measurement_runs": 2,
        "all_measurement_fields_equal": True,
        "first_sha256": first_hash,
        "second_sha256": second_hash,
    }


def verify():
    """Record exact commands, exit statuses, and verbatim pytest output."""
    groups = [("new_tests_run_1", sorted((ROOT / "tests").glob("test_fractal_claims_verify*.py"))),
              ("new_tests_run_2", sorted((ROOT / "tests").glob("test_fractal_claims_verify*.py"))),
              ("all_fractal", sorted((ROOT / "tests").glob("test_fractal*.py"))),
              ("full_suite", [ROOT / "tests"])]
    records = []
    try:
        executable = str(Path(sys.executable).absolute().relative_to(ROOT))
    except ValueError:
        executable = sys.executable
    for scope, paths in groups:
        if not paths:
            raise RuntimeError(f"No tests found for {scope}")
        command = [executable, "-m", "pytest", "-q", *(str(p.relative_to(ROOT)) for p in paths)]
        completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        records.append({"scope": scope, "command": command, "exit_code": completed.returncode,
                        "stdout": completed.stdout, "stderr": completed.stderr})
        print(f"{scope}: exit {completed.returncode}", flush=True)
        if completed.returncode and scope != "full_suite":
            raise RuntimeError(f"{scope} failed:\n{completed.stdout}\n{completed.stderr}")
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--record-tests", action="store_true")
    parser.add_argument("--measure-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.measure_only:
        print(canonical_json(measure()))
        return 0

    from .claims_verify_report import render_report

    first = fresh_measurement()
    print(f"Measurement 1 SHA-256: {digest(first)}", flush=True)
    second = fresh_measurement()
    reproduction = compare_measurements(first, second)
    print(f"Measurement 2 SHA-256: {digest(second)} (equal)", flush=True)
    tests = verify() if args.record_tests else []
    result = {**first, "reproducibility": reproduction, "verification": tests}
    markdown = render_report(result)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fractal_claims_verify.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (args.output_dir / "FRACTAL_CLAIMS_VERIFY.md").write_text(markdown, encoding="utf-8")
    print(f"Wrote reports to {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
