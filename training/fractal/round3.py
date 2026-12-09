"""Run and independently repeat all round-3 measurements; write JSON and Markdown."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from . import round2_learner, round2_sieve, round3_learner, round3_oracle, round3_replay
from .counting import compatible_family_count, complete_learner_bits
from .round2_pyramid import FactoredParityPyramid, factored_bits
from .round3_report import render_report

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "training" / "reports"
BASE = "0655e6728d246865e1b67f56b2789e02fad075b4"


def serializer_inspection() -> dict:
    sizes = round2_learner.state_sizes()
    factored = FactoredParityPyramid.from_generators((0,) * 16, (0,) * 16)
    widths = sizes["root_field_widths"]
    # Actual cumulative width function, differenced for each added finer level.
    levels = [factored_bits(16, level) for level in range(4, -1, -1)]
    return {
        "root_rule": "root(v) = least zero-based vertex in its component, 0 <= root(v) <= v",
        "vertex_order": "rows 0..15, columns 16..31",
        "width_rule": "ROOT_WIDTHS = tuple(v.bit_length() for v in range(VERTICES))",
        "one_based_equivalent": "vertex i stores least vertex minus 1 in ceil(log2(i)) bits",
        "widths": widths,
        "offsets": list(round2_learner.ROOT_OFFSETS),
        "width_histogram": {str(w): widths.count(w) for w in sorted(set(widths))},
        "commitment_structure_bits": sum(widths),
        "flat_learner_fields": sizes["flat"],
        "factored_learner_fields": sizes["factored"],
        "factored_root_and_split_level_bits": [levels[0]] + [b-a for a, b in zip(levels, levels[1:])],
        "factored_generator_payload_bits": factored.bits,
        "routed_mode_tag_bits": round2_sieve.TAG_BITS,
        "routed_parity_pattern_bits": round2_sieve.charge(factored),
        "unsigned_partition_count": sizes["distinct_connectivity_partitions"],
        "joint_signed_family_count": compatible_family_count(16, 16),
        "joint_information_floor_bits": complete_learner_bits(16),
        "fixed_rule_confirmed": sum(widths) == 129 and factored.bits == 57
        and round2_sieve.charge(factored) == 58,
    }


def measure() -> dict:
    result = {}
    for key, fn in (
        ("uniform_allocation", round3_oracle.run),
        ("paired_fallback", round3_replay.run),
        ("serializer", serializer_inspection),
        ("ranked_learner", round3_learner.run),
    ):
        start = perf_counter()
        result[key] = fn()
        result[key]["runtime_seconds"] = perf_counter() - start
        print(f"{key}: {result[key]['runtime_seconds']:.3f}s", flush=True)
    return result


def non_runtime(value):
    """Remove only fields explicitly named as runtime measurements."""
    if isinstance(value, dict):
        return {k: non_runtime(v) for k, v in value.items() if not k.startswith("runtime_")}
    if isinstance(value, (list, tuple)):
        return [non_runtime(v) for v in value]
    return value


def digest(result: dict) -> str:
    data = json.dumps(non_runtime(result), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def verify() -> list[dict]:
    pytest_python = ROOT / ".venv" / "bin" / "python"
    if not pytest_python.is_file():
        pytest_python = Path(sys.executable)
    fractal_tests = [str(p.relative_to(ROOT)) for p in sorted((ROOT / "tests").glob("test_fractal*.py"))]
    commands = [
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_fractal*.py", "-v"],
        [str(pytest_python), "-m", "pytest", "-q", *fractal_tests],
        [str(pytest_python), "-m", "pytest", "-q", "tests"],
    ]
    runs = []
    for command in commands:
        start = perf_counter()
        proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        display = [
            ".venv/bin/python" if arg == str(ROOT / ".venv" / "bin" / "python") else
            "python" if arg == sys.executable else arg
            for arg in command
        ]
        runs.append({
            "command": display, "exit_code": proc.returncode,
            "stdout": proc.stdout, "stderr": proc.stderr,
            "runtime_seconds": perf_counter() - start,
        })
        print(f"{' '.join(display)}: exit {proc.returncode}", flush=True)
    return runs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-tests", action="store_true",
                        help="record fractal and full-suite test outputs and statuses")
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args(argv)
    print("Measurement 1", flush=True)
    first = measure()
    print("Measurement 2 (independent fresh learners and streams)", flush=True)
    second = measure()
    same = non_runtime(first) == non_runtime(second)
    result = {
        "round2_base": BASE, "branch": "codex/fractal-round3",
        "python": sys.version, "platform": platform.platform(),
        **first,
        "reproducibility": {
            "non_runtime_equal": same,
            "first_non_runtime_sha256": digest(first),
            "second_non_runtime_sha256": digest(second),
            "comparison": "Deep equality of all measurement fields except keys beginning runtime_; canonical JSON SHA-256 is an additional check.",
            "second_run": second,
        },
    }
    if args.record_tests:
        result["verification"] = verify()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fractal_round3.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output_dir / "FRACTAL_ROUND3.md").write_text(render_report(result), encoding="utf-8")
    passed = (
        same and first["uniform_allocation"]["fixed_audit_line_met"]
        and first["paired_fallback"]["pyramid"]["scores"]["exact_pattern_scales"] == 129
        and first["paired_fallback"]["pyramid"]["scores"]["clumped_exact_pattern_scales"] == 49
        and first["serializer"]["fixed_rule_confirmed"]
        and all(first["ranked_learner"]["pass_lines"].values())
        and all(run["exit_code"] == 0 for run in result.get("verification", [])[:2])
    )
    print(f"Reports written to {args.output_dir}; fixed checks passed: {passed}; repeat identical: {same}",
          flush=True)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
