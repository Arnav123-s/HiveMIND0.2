"""Reproduce the exact-switch measurements, gating discovery on Part 1."""
from __future__ import annotations

import json
import platform
import sys
from pathlib import Path
from time import perf_counter

from .counting import counting_results, majority_anchor_results
from .exhaustive import verify_exhaustive
from .report import render_report

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
EXPECTED_EXHAUSTIVE = {2: (41, 328), 3: (1035, 18630), 4: (42785, 1369120)}
EXPECTED_BITS = {2: 6, 3: 11, 4: 16, 5: 22, 8: 42, 16: 105}
EXPECTED_ANCHOR_SAMPLES = {3: 8, 9: 512, 25: 200_000}


def run_part1() -> dict:
    """Stop immediately at the first audited discrepancy, retaining measurements."""
    result = {
        "exhaustive": [],
        "counting": [],
        "majority_anchor": [],
        "passed": False,
        "discrepancies": [],
    }
    for L, (expected_states, expected_transitions) in EXPECTED_EXHAUSTIVE.items():
        record = verify_exhaustive(L)
        result["exhaustive"].append(record)
        expected = (expected_states, expected_transitions, 0)
        actual = (record["states"], record["transitions"], record["errors"])
        print(f"Part 1 L={L}: {record}", flush=True)
        if actual != expected or record["encode_decode_checks"] != record["states"]:
            result["discrepancies"].append(
                {"L": L, "check": "exhaustive", "expected": expected, "actual": actual,
                 "encode_decode_checks": record["encode_decode_checks"]}
            )
            return result

    enumerated = {r["L"]: r["states"] for r in result["exhaustive"]}
    for record in counting_results():
        L = record["L"]
        result["counting"].append(record)
        if L in enumerated:
            record["enumerated_states"] = enumerated[L]
            record["matches_enumeration"] = record["family_count"] == enumerated[L]
        print(f"Part 1 counting: {record}", flush=True)
        if record["minimum_bits"] != EXPECTED_BITS[L] or not record.get(
            "matches_enumeration", True
        ):
            result["discrepancies"].append(
                {"L": L, "check": "counting", "actual": record,
                 "expected_minimum_bits": EXPECTED_BITS[L]}
            )
            return result

    for record in majority_anchor_results():
        b = record["b"]
        result["majority_anchor"].append(record)
        print(f"Part 1 majority anchor: {record}", flush=True)
        count_ok = (
            record["samples"] == EXPECTED_ANCHOR_SAMPLES[b] if b != 25
            else record["samples"] >= EXPECTED_ANCHOR_SAMPLES[b]
        )
        if record["errors"] or not count_ok:
            result["discrepancies"].append(
                {"b": b, "check": "majority_anchor", "actual": record,
                 "expected_errors": 0, "expected_samples": EXPECTED_ANCHOR_SAMPLES[b]}
            )
            return result
    result["passed"] = True
    return result


def save_json(result: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> int:
    start = perf_counter()
    result = {"python": sys.version, "platform": platform.platform(), "part1": run_part1()}
    # Import and run the discovery and spot checks only after all Part 1
    # measurements match exactly. A later failure does not suppress Part 3.
    if result["part1"]["passed"]:
        from .discovery import run_suites
        from .spotchecks import spotcheck_results

        result["part2"] = run_suites()
        print("Part 2 pass lines:", result["part2"]["pass_lines"], flush=True)
        result["part3"] = spotcheck_results()
        print("Part 3:", result["part3"], flush=True)
    result["runtime_seconds"] = perf_counter() - start
    result["passed"] = all(result.get(part, {}).get("passed", False)
                           for part in ("part1", "part2", "part3"))
    save_json(result, REPORT_DIR / "fractal_discovery.json")
    (REPORT_DIR / "FRACTAL_DISCOVERY.md").write_text(render_report(result), encoding="utf-8")
    print("Overall:", "PASS" if result["passed"] else "FAIL", flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
