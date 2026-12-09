"""Measure exact deviation storage on the existing parity-rule machinery."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from random import Random
from time import perf_counter

from . import round4_recursion
from .round2_sieve import TAG_BITS, parity_grid
from .round3 import verify
from .round4_codec import (
    GAP_CODE, Grid, encode_addressed, encode_rule,
    encode_streamed, reconstruct,
)
from .round4_report import render_report

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "training" / "reports"
BASE = "3dcd81ec3db5b8e15bfab3e4c1448482d86070a0"
SIZES = (16, 32, 64)
K_VALUES = (0, 1, 2, 4, 8, 16, 32, 64, 128)
TRIALS = 20
SEED_BASE = 202612090400


@dataclass(frozen=True)
class Trial:
    seed: int
    base: Grid
    rule: str
    order: tuple[int, ...]


def make_trials(L: int, trial_count: int = TRIALS) -> tuple[Trial, ...]:
    """Each seeded random grid and permutation is fresh; prefixes are uniform k-subsets."""
    result = []
    for t in range(trial_count):
        seed = SEED_BASE + L * 10000 + t
        rng = Random(seed)
        grid = parity_grid(rng, L)
        order = list(range(L * L))
        rng.shuffle(order)
        result.append(Trial(seed, grid, encode_rule(grid), tuple(order)))
    return tuple(result)


def measure_point(L: int, k: int, trials: tuple[Trial, ...]) -> dict:
    """Encode actual bitstrings; verify against an independently constructed target."""
    if not 0 <= k <= L * L or not trials:
        raise ValueError("invalid k or empty trials")
    N = L * L
    # Independent fixed-line predictions, not the encoder's declared widths.
    per_exception = (N - 1).bit_length() + 1
    expected_rule = 2 * L
    records = []
    for trial in trials:
        flips = set(trial.order[:k])
        target = tuple(
            tuple(bit ^ (i * L + j in flips) for j, bit in enumerate(row))
            for i, row in enumerate(trial.base)
        )
        entries = tuple((p, target[p // L][p % L]) for p in sorted(flips))
        addressed = encode_addressed(L, entries)
        streamed = encode_streamed(L, entries)
        rule = len(trial.rule)
        a, s = len(addressed), len(streamed)
        records.append({
            "seed": trial.seed,
            "distinct_flips": len(flips),
            "rule_bits": rule,
            "addressed_exception_bits": a,
            "streamed_exception_bits": s,
            "addressed_total_bits": rule + a,
            "streamed_total_bits": rule + s,
            "rule_only_line_met": rule == expected_rule and (k != 0 or a == s == 0),
            "addressed_line_met": (
                len(flips) == k and a == k * per_exception
                and rule + a == expected_rule + k * per_exception
            ),
            "addressed_exact": reconstruct(L, trial.rule, addressed, "addressed") == target,
            "streamed_exact": reconstruct(L, trial.rule, streamed, "streamed") == target,
        })
    count = len(records)
    addressed_bits = [r["addressed_exception_bits"] for r in records]
    streamed_bits = [r["streamed_exception_bits"] for r in records]
    addressed_totals = [r["addressed_total_bits"] for r in records]
    streamed_totals = [r["streamed_total_bits"] for r in records]
    exact = sum(r["addressed_exact"] and r["streamed_exact"] for r in records)
    return {
        "k": k,
        "trial_count": count,
        "trials": records,
        "addressed_exception_bits_sum": sum(addressed_bits),
        "streamed_exception_bits_sum": sum(streamed_bits),
        "addressed_bits_per_exception": sum(addressed_bits) / (count * k) if k else None,
        "streamed_bits_per_exception": sum(streamed_bits) / (count * k) if k else None,
        "mean_addressed_total_bits": sum(addressed_totals) / count,
        "mean_streamed_total_bits": sum(streamed_totals) / count,
        "min_streamed_total_bits": min(streamed_totals),
        "max_streamed_total_bits": max(streamed_totals),
        "exact_trials": exact,
        "exact_reconstructions": sum(r["addressed_exact"] + r["streamed_exact"] for r in records),
        "raw_bits": N + 1,
    }


def crossover(point, encoding: str, raw_bits: int, cap: int, criterion: str = "mean") -> dict:
    """Binary-search the first crossing in the nested, monotone sampled curves.

    Gamma+value costs 2(floor(log2(g))+1). Splitting a positive gap g=a+b
    cannot decrease that cost: floor(log2(g)) <= max(floor(log2(a)),
    floor(log2(b)))+1 <= floor(log2(a))+floor(log2(b))+1.
    Appending adds a positive cost. Thus every nested trial, and its mean,
    min and max across trials, is nondecreasing. No interpolation is used.
    """
    def statistic(k):
        totals = [r[f"{encoding}_total_bits"] for r in point(k)["trials"]]
        if criterion == "mean":
            return sum(totals) / len(totals)
        if criterion == "any":
            return max(totals)
        if criterion == "all":
            return min(totals)
        raise ValueError("unknown crossover criterion")

    if statistic(cap) < raw_bits:
        return {"k_star": None, "cap": cap, "at_cap_total_bits": statistic(cap),
                "preceding_total_bits": None, "at_total_bits": None}
    lo, hi = 0, cap
    while lo < hi:
        middle = (lo + hi) // 2
        if statistic(middle) >= raw_bits:
            hi = middle
        else:
            lo = middle + 1
    return {
        "k_star": lo,
        "cap": cap,
        "preceding_total_bits": statistic(lo - 1) if lo else None,
        "at_total_bits": statistic(lo),
    }


def measure_size(L: int, trial_count: int = TRIALS) -> dict:
    N = L * L
    cap = N // 4
    trials = make_trials(L, trial_count)
    cache = {}

    def point(k):
        if k not in cache:
            cache[k] = measure_point(L, k, trials)
        return cache[k]

    curve = [point(k) for k in K_VALUES if k <= cap]
    raw = N + 1
    rule = 2 * L
    addressed = crossover(point, "addressed", raw, cap)
    streamed = crossover(point, "streamed", raw, cap)
    # Also report the earliest and latest first crossing among these 20
    # trajectories; the mean threshold is the primary price-curve crossover.
    streamed["earliest_trial_crossing"] = crossover(point, "streamed", raw, cap, "any")
    streamed["latest_trial_crossing"] = crossover(point, "streamed", raw, cap, "all")
    # Addressed crossing has no random variation; compare measured search with
    # the integer formula rather than just using the formula as a measurement.
    width = (N - 1).bit_length() + 1
    addressed["predicted_k_star"] = (raw - rule + width - 1) // width
    curve_ks = {row["k"] for row in curve}
    probes = [cache[k] for k in sorted(cache) if k not in curve_ks]
    return {
        "L": L, "N": N, "rule_bits": rule, "raw_bits": raw,
        "trial_count_per_point": trial_count,
        "addressed_predicted_bits_per_exception": width,
        "seeds": [trial.seed for trial in trials],
        "curve": curve,
        "crossovers": {"addressed": addressed, "streamed": streamed},
        "crossover_probes": probes,
    }


def measure() -> dict:
    sizes = [measure_size(L) for L in SIZES]
    main_rows = [r for size in sizes for r in size["curve"]]
    extra_rows = [r for size in sizes for r in size["crossover_probes"]]
    all_rows = main_rows + extra_rows
    records = [record for row in all_rows for record in row["trials"]]
    rule_only = [record for row in main_rows if row["k"] == 0 for record in row["trials"]]
    return {
        "setup": {
            "sizes": list(SIZES), "requested_k_values": list(K_VALUES),
            "cap": "N/4", "trial_count_per_point": TRIALS, "seed_base": SEED_BASE,
            "seed_formula": "seed_base + L*10000 + trial_index (zero-based)",
            "sampling": "gauge-fixed random parity generators; prefix of a uniformly shuffled row-major cell permutation per seed",
            "tag_bits": TAG_BITS,
            "gap_code": GAP_CODE,
            "gap_convention": "positive gap, previous index -1 initially; prefix-free gamma code then one replacement value bit",
            "framing": "L, encoding arm, and exact payload boundary supplied externally; no count, terminator or additional mode bits",
            "crossover_definition": "smallest integer k <= N/4 where the mean measured total across seeded trajectories reaches N+1; also first and last streamed trajectory crossings",
        },
        "sizes": sizes,
        "main_trial_count": sum(row["trial_count"] for row in main_rows),
        "crossover_probe_trial_count": sum(row["trial_count"] for row in extra_rows),
        "exact_trials": sum(row["exact_trials"] for row in all_rows),
        "total_trials": len(records),
        "exact_reconstructions": sum(row["exact_reconstructions"] for row in all_rows),
        "total_reconstructions": 2 * len(records),
        "pass_lines": {
            "rule_only": all(r["rule_only_line_met"] for r in rule_only),
            "addressed_cost": all(r["addressed_line_met"] for r in records),
            "reconstruction_exact": all(r["addressed_exact"] and r["streamed_exact"] for r in records),
        },
        "recursion": round4_recursion.run(),
    }


def digest(result: dict) -> str:
    data = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-tests", action="store_true",
                        help="record fractal regression and full-suite test outputs")
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    args = parser.parse_args(argv)
    runs = []
    for i in range(2):
        start = perf_counter()
        result = measure()
        elapsed = perf_counter() - start
        runs.append((result, elapsed))
        print(f"Measurement {i + 1}: {elapsed:.3f}s; {result['exact_reconstructions']}/"
              f"{result['total_reconstructions']} exact reconstructions; {result['pass_lines']}", flush=True)
    (first, time1), (second, time2) = runs
    same = first == second  # measure() has no runtime fields
    result = {
        "round3_base": BASE, "branch": "codex/fractal-round4",
        "python": sys.version, "platform": platform.platform(),
        **first,
        "runtime_seconds": time1,
        "reproducibility": {
            "non_runtime_equal": same,
            "first_non_runtime_sha256": digest(first),
            "second_non_runtime_sha256": digest(second),
            "comparison": "Deep equality of all measurement fields (no runtime fields in measure()); canonical JSON SHA-256 also checked.",
            "second_run": second,
            "second_runtime_seconds": time2,
        },
    }
    if args.record_tests:
        result["verification"] = verify()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fractal_round4.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output_dir / "FRACTAL_ROUND4.md").write_text(render_report(result), encoding="utf-8")
    passed = same and all(first["pass_lines"].values())
    if args.record_tests:
        # The full-suite exit is reported verbatim, but may fail from unrelated
        # missing files already documented at the pinned round-3 base.
        passed = passed and all(run["exit_code"] == 0 for run in result["verification"][:2])
    print(f"Fixed lines and reproducibility: {'PASS' if passed else 'MISS'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
