"""Round 8: exact hybrid plaquette records and a fixed four-way allocator.

Run from the repo root: python -m training.fractal.round8 --record-tests
The pass lines are observations, not parameters of the encoder or allocator.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import platform
from random import Random
from statistics import mean
import subprocess
import sys
from time import perf_counter

from . import round2_sieve as repo
from . import round7_codec as previous
from . import round7_part_b as b7
from . import round8_codec as codec
from .round8_bounds import stream_certificate
from .round6_part_b import Option, allocate

BASE = "85bb7cee1bcf6d54d8cc646429f1c903dcc8eb13"
BASE_BRANCH = "codex/fractal-round7"
BRANCH = "codex/fractal-round8"
SIDE = 16
BUDGET = 2560
MODES = ("plaquette", "hybrid", "fallback", "raw")
ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "training" / "reports"


def parity_samples(standard):
    """Round 7B2, including its exact per-pattern permutation draw order."""
    rng = Random(b7.FLIP_SEED)
    return {
        index: (grid, tuple(rng.sample(range(SIDE * SIDE), SIDE * SIDE)))
        for index, (label, grid) in enumerate(standard) if label == "parity"
    }


def streams() -> dict:
    """Original slots, generators and seeds; no filtering or reseeding."""
    standard = tuple(repo.generate_stream())
    paths = iter(b7.walk_paths())
    sponge = tuple(
        (label, grid) if label == "parity"
        else ("jagged", b7.walk_blob(next(paths), 5))
        for label, grid in standard
    )
    parity = parity_samples(standard)
    noisy = tuple(
        ("noisy_parity", b7._flip_grid(grid, parity[i][1][:b7._flip_count(5)]))
        if label == "parity" else (label, grid)
        for i, (label, grid) in enumerate(standard)
    )
    return {"S1": sponge, "S2": noisy, "S3": standard}


def _counts(grid):
    """Independent direct count signature, coarse-first, across all scales."""
    size = len(grid)
    return tuple(
        tuple(repo.direct_count(grid, i, j, side)
              for i in range(0, size, side) for j in range(0, size, side))
        for side in (size >> s for s in range(size.bit_length()))
    )


@lru_cache(maxsize=512)
def _candidate_data(grid):
    size = len(grid)
    scales = tuple(range(size.bit_length()))
    flips = codec.select_flips(grid)
    plaquette = codec.encode_plaquette(grid)
    hybrid = codec.encode_hybrid(grid, flips)
    raw = codec.encode_raw(grid)
    # Verify *every* candidate, not just the allocation's winning record.
    expected = _counts(grid)
    for record in (plaquette, hybrid, raw):
        decoded = codec.decode_lossless(record, size)
        if decoded != grid or _counts(decoded) != expected:
            raise AssertionError("lossless candidate failed exact reconstruction")
    fallback = codec.encode_fallback(grid)
    nominal, extra = codec.verify_fallback(grid, fallback)
    if tuple(nominal) != (0, 1, 2):
        raise AssertionError("Scale-2 fallback must score exactly three levels")
    if len(fallback) != codec.fallback_bits(size):
        raise AssertionError("fallback charged length differs from actual length")
    if size == SIDE and len(fallback) != 81:
        raise AssertionError("fixed 81-bit fallback charge changed")
    options = (
        Option("plaquette", plaquette, scales),
        Option("hybrid", hybrid, scales),
        Option("fallback", fallback, tuple(nominal), tuple(extra)),
        Option("raw", raw, scales),
    )
    boundary, defects = previous.transform(grid)
    flipset = set(flips)
    base_grid = tuple(tuple(bit ^ (i * size + j in flipset)
                            for j, bit in enumerate(row)) for i, row in enumerate(grid))
    base_boundary, base_defects = previous.transform(base_grid)
    base_bits = len(previous.encode_plaquette(base_grid))
    count_bits = 2 * (len(flips) + 1).bit_length() - 1
    if len(hybrid) != 2 + count_bits + base_bits + len(flips) * codec.address_bits(size):
        raise AssertionError("hybrid charged length differs from specified ledger")
    if len(plaquette) != 2 + len(previous.encode_plaquette(grid)):
        raise AssertionError("pure record is not the tagged round-6 encoding")
    if len(raw) != size * size + 2:
        raise AssertionError("raw charged length differs from specified ledger")
    metadata = {
        "D_ones": len(defects),
        "boundary_nonzero": any(boundary),
        "plaquette_bits": len(plaquette),
        "hybrid_bits": len(hybrid),
        "fallback_bits": len(fallback),
        "raw_bits": len(raw),
        "hybrid_base_D_ones": len(base_defects),
        "hybrid_base_boundary_nonzero": any(base_boundary),
        "hybrid_base_bits": base_bits,
        "hybrid_flip_count": len(flips),
        "hybrid_flip_indices": list(flips),
        "hybrid_count_bits": count_bits,
        "hybrid_address_bits": codec.address_bits(size),
    }
    return options, metadata


def candidate_options(grid) -> tuple[Option, ...]:
    """Make the four genuine bit strings and verify them before allocation."""
    return _candidate_data(previous._binary_grid(grid))[0]


def measure_stream(stream, size: int = SIDE, budget: int = BUDGET) -> dict:
    """One whole-budget multiple-choice knapsack, using existing exact DP."""
    previous._check_size(size)
    stream = tuple(stream)
    options_by_pattern, metadata = [], []
    for index, (label, grid) in enumerate(stream):
        if len(grid) != size:
            raise ValueError("stream grid size mismatch")
        options, details = _candidate_data(previous._binary_grid(grid))
        options_by_pattern.append(options)
        metadata.append({"index": index, "family": label, **details,
                         "candidates": {
                             o.name: {"bits": o.bits, "score": o.score, "record": o.record,
                                      "exact_scales": list(o.exact_scales),
                                      "fallback_extra_complete_scales":
                                          list(o.fallback_repo_extra_complete_scales)}
                             for o in options}})
    allocation = allocate(options_by_pattern, budget)
    rows = [
        {**row, "option": option.name, "bits": option.bits, "score": option.score,
         "exact_scales": list(option.exact_scales)}
        for row, option in zip(metadata, allocation)
    ]
    used = sum(o.bits for o in allocation)
    score = sum(o.score for o in allocation)
    if used > budget or len(rows) != len(stream):
        raise AssertionError("invalid whole-budget allocation")
    counts = Counter(o.name for o in allocation)
    by_type = {
        name: {"patterns": counts[name],
               "bits": sum(o.bits for o in allocation if o.name == name),
               "score": sum(o.score for o in allocation if o.name == name)}
        for name in MODES
    }
    noisy = [r for r in rows if r["family"] == "noisy_parity"]
    return {
        "size": size,
        "scale_count": size.bit_length(),
        "patterns": len(rows),
        "budget_bits": budget,
        "total_bits": used,
        "unused_bits": budget - used,
        "exact_pattern_scales": score,
        "total_pattern_scales": size.bit_length() * len(rows),
        "choices_by_type": {name: counts[name] for name in MODES},
        "totals_by_type": by_type,
        "all_plaquette_bits": sum(r["plaquette_bits"] for r in rows),
        "all_exact_min_candidate_bits": sum(
            min(r["plaquette_bits"], r["hybrid_bits"], r["raw_bits"]) for r in rows),
        "noisy_patterns": len(noisy),
        "noisy_plaquette_or_hybrid_all_scales": sum(
            r["option"] in ("plaquette", "hybrid") and r["score"] == size.bit_length()
            for r in noisy),
        "noisy_choices_by_type": {name: sum(r["option"] == name for r in noisy) for name in MODES},
        "exactness": {"lossless_candidate_records": 3 * len(rows),
                      "lossless_exact": 3 * len(rows),
                      "fallback_candidates": len(rows),
                      "fallback_exact_retained_counts": len(rows)},
        "allocation": rows,
    }


def _s2_minimum_pass_bits(result):
    """Candidate-only cost certificate, not a second allocation policy.

    All full modes have identical 5-point credit; fallback has 3. For each
    possible pair of subgroup upgrade counts, choose the cheapest upgrades
    relative to fallback. This gives the minimum cost for BOTH fixed lines
    among these already-generated candidate records, not over all flip sets.
    """
    noisy, clumped = [], []
    total_fallback = 0
    for row in result["allocation"]:
        base = row["fallback_bits"]
        total_fallback += base
        if row["family"] == "noisy_parity":
            # Raw cannot qualify as a noisy P/H retention. May be cheaper for
            # other full choices, so handle qualifying and raw separately.
            noisy.append((min(row["plaquette_bits"], row["hybrid_bits"]) - base,
                          row["raw_bits"] - base))
        else:
            clumped.append(min(row["plaquette_bits"], row["hybrid_bits"], row["raw_bits"]) - base)
    # Since only 0..2 noisy patterns may be nonqualifying, enumerate their
    # identities; all others must be P/H. For those 0..2, optimally choose
    # raw or fallback and then choose the cheapest clumped upgrades needed.
    from itertools import combinations, product
    best = None
    clumped.sort()
    for n_nonqual in range(3):
        for exceptions in combinations(range(len(noisy)), n_nonqual):
            nonqual = set(exceptions)
            qualifying = len(noisy) - n_nonqual
            qualifying_delta = sum(p for i, (p, _) in enumerate(noisy) if i not in nonqual)
            for raw_flags in product((False, True), repeat=n_nonqual):
                noisy_full = qualifying + sum(raw_flags)
                delta = qualifying_delta + sum(
                    noisy[i][1] for i, flag in zip(exceptions, raw_flags) if flag)
                for clumped_full in range(len(clumped) + 1):
                    if noisy_full + clumped_full < 28:
                        continue
                    cost = total_fallback + delta + sum(clumped[:clumped_full])
                    best = cost if best is None else min(best, cost)
    if best is None:
        raise AssertionError("no unconstrained S2 qualifying allocation exists")
    return best


def crossover(standard) -> dict:
    """Same unfiltered B3 observation pool as round 7: six roughness levels
    (16 jagged each), and B2's six noise counts (16 parity each).
    """
    observations = []
    for roughness in b7.ROUGHNESS_LEVELS:
        paths = iter(b7.walk_paths())
        for index, (label, _) in enumerate(standard):
            if label == "clumped":
                grid = b7.walk_blob(next(paths), roughness)
                _, details = _candidate_data(grid)
                observations.append({"source": "B1", "roughness": roughness,
                                     "index": index, **details})
    parity = parity_samples(standard)
    levels = sorted(set(b7.AUXILIARY_FLIP_COUNTS) |
                    {b7._flip_count(p) for p in b7.FLIP_PERCENTS})
    for flips in levels:
        for index, (grid, permutation) in parity.items():
            positions = sorted(permutation[:flips])
            _, details = _candidate_data(b7._flip_grid(grid, positions))
            observations.append({"source": "B2", "flip_count": flips,
                                 "index": index, "injected_flip_indices": positions, **details})
    by_d = defaultdict(list)
    for row in observations:
        by_d[row["D_ones"]].append(row)
    pairs = (("plaquette", "hybrid"), ("plaquette", "fallback"), ("hybrid", "fallback"))

    def pair_counts(rows, left, right):
        deltas = [r[f"{left}_bits"] - r[f"{right}_bits"] for r in rows]
        return {"left_cheaper": sum(d < 0 for d in deltas), "tie": sum(d == 0 for d in deltas),
                "right_cheaper": sum(d > 0 for d in deltas)}

    curve = []
    for d, rows in sorted(by_d.items()):
        entry = {"D_ones": d, "patterns": len(rows)}
        for record_type in ("plaquette", "hybrid", "fallback"):
            costs = [r[f"{record_type}_bits"] for r in rows]
            entry[record_type] = {"min": min(costs), "mean": mean(costs), "max": max(costs)}
        for left, right in pairs:
            entry[f"{left}_vs_{right}"] = pair_counts(rows, left, right)
        curve.append(entry)
    brackets = {}
    for left, right in pairs:
        key = f"{left}_vs_{right}"
        right_cheaper = [r["D_ones"] for r in curve if r[key]["right_cheaper"]]
        left_cheaper = [r["D_ones"] for r in curve if r[key]["left_cheaper"]]
        last_nonexpensive = max((r["D_ones"] for r in curve
                                 if r[key]["left_cheaper"] or r[key]["tie"]), default=-1)
        mean_cross = next((r["D_ones"] for r in curve
                           if r[left]["mean"] > r[right]["mean"]), None)
        brackets[key] = {
            "first_D_right_strictly_cheaper": min(right_cheaper, default=None),
            "last_D_left_strictly_cheaper": max(left_cheaper, default=None),
            "D_values_with_both_strict_outcomes": sorted(set(right_cheaper) & set(left_cheaper)),
            "D_values_with_ties": [r["D_ones"] for r in curve if r[key]["tie"]],
            "first_observed_D_always_right_strictly_cheaper_at_or_above": next(
                (r["D_ones"] for r in curve if r["D_ones"] > last_nonexpensive), None),
            "first_D_right_mean_strictly_cheaper": mean_cross,
            "later_D_with_left_mean_at_or_below_right": [
                r["D_ones"] for r in curve if mean_cross is not None and r["D_ones"] > mean_cross
                and r[left]["mean"] <= r[right]["mean"]],
            **pair_counts(observations, left, right),
        }
    return {"observations": observations, "observations_by_D": curve,
            "pairwise_crossovers": brackets,
            "observation_count": len(observations),
            "B1_count": sum(r["source"] == "B1" for r in observations),
            "B2_count": sum(r["source"] == "B2" for r in observations),
            "fallback_bits": 81,
            "lossless_candidate_records_verified": 3 * len(observations),
            "fallback_candidate_records_verified": len(observations)}


def measure() -> dict:
    """Every deterministic measurement field, including failure of fixed lines."""
    stream_map = streams()
    results = {name: measure_stream(data) for name, data in stream_map.items()}
    cross = crossover(stream_map["S3"])
    # Pin round-7 baselines by rerunning on the identical fixtures.
    baseline = previous.measure_stream(stream_map["S1"], SIDE, BUDGET)
    standard_baseline = previous.measure_stream(stream_map["S3"], SIDE, BUDGET)
    if (baseline["exact_pattern_scales"], baseline["total_bits"]) != (146, 2542):
        raise AssertionError("S1 generator or previous baseline drift")
    if (standard_baseline["exact_pattern_scales"], standard_baseline["total_bits"]) != (160, 1484):
        raise AssertionError("S3 generator or previous baseline drift")
    s2 = results["S2"]
    s2["minimum_bits_for_both_pass_lines_with_these_candidates"] = _s2_minimum_pass_bits(s2)
    injected = parity_samples(stream_map["S3"])
    for row in s2["allocation"]:
        if row["family"] == "noisy_parity":
            row["injected_flip_indices"] = sorted(injected[row["index"]][1][:b7._flip_count(5)])
    for name, result in results.items():
        threshold = {"S1": 156, "S2": 152, "S3": 160}[name]
        result["pass_lines"] = {"score_at_least": threshold, "budget_at_most": BUDGET}
        if name == "S2":
            result["pass_lines"]["noisy_plaquette_or_hybrid_all_scales_at_least"] = 14
        result["pass_checks"] = {
            "score": result["exact_pattern_scales"] >= threshold,
            "budget": result["total_bits"] <= BUDGET,
        }
        if name == "S2":
            result["pass_checks"]["noisy_plaquette_or_hybrid_all_scales"] = (
                result["noisy_plaquette_or_hybrid_all_scales"] >= 14)
        result["pass"] = all(result["pass_checks"].values())
    # Proof-only optimistic costs do not enter the deployed four-way DP.
    # They bound *all* F, not just the selector's visited sets.
    certificates = {
        "S1": stream_certificate(stream_map["S1"], 156, budget=BUDGET),
        "S2": stream_certificate(stream_map["S2"], 152, 14, BUDGET),
    }
    for name, certificate in certificates.items():
        for row, bound in zip(results[name]["allocation"], certificate["patterns"]):
            if bound["hybrid_bits_lower_bound"] > row["hybrid_bits"]:
                raise AssertionError("optimistic lower bound exceeds a real hybrid cost")
    return {
        "base_commit": BASE, "base_branch": BASE_BRANCH, "branch": BRANCH,
        "side": SIDE, "budget_bits": BUDGET,
        "seeds": {"standard": repo.STREAM_SEED, "walk": b7.WALK_SEED, "noise": b7.FLIP_SEED},
        "streams": results,
        "all_fixed_lines_pass": all(r["pass"] for r in results.values()),
        "round7_baselines": {
            "S1": {"score": baseline["exact_pattern_scales"], "bits": baseline["total_bits"],
                   "fallback_patterns": sum(r["option"].startswith("fallback")
                                            for r in baseline["allocation"])},
            "S3": {"score": standard_baseline["exact_pattern_scales"],
                   "bits": standard_baseline["total_bits"]},
            "B2_5pct_mean_pure_bits": mean(r["plaquette_bits"] - 2 for r in cross["observations"]
                                          if r["source"] == "B2" and r["flip_count"] == 13),
        },
        "crossover": cross,
        "all_flip_set_cost_certificates": certificates,
    }


def digest(data: dict) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def fresh_measurement() -> tuple[dict, float]:
    start = perf_counter()
    completed = subprocess.run([sys.executable, "-m", "training.fractal.round8", "--measure-only"],
                               cwd=ROOT, text=True, capture_output=True)
    if completed.returncode:
        raise RuntimeError(f"Measurement failed (exit {completed.returncode}):\n"
                           f"{completed.stdout}\n{completed.stderr}")
    return json.loads(completed.stdout), perf_counter() - start


def verify() -> list[dict]:
    groups = [
        ("round8", sorted((ROOT / "tests").glob("test_fractal_round8*.py"))),
        ("all_fractal", sorted((ROOT / "tests").glob("test_fractal*.py"))),
        ("full_suite", [ROOT / "tests"]),
    ]
    try:
        executable = str(Path(sys.executable).absolute().relative_to(ROOT))
    except ValueError:
        executable = sys.executable
    records = []
    for scope, files in groups:
        if not files:
            raise RuntimeError(f"No tests for {scope}")
        command = [executable, "-m", "pytest", "-q", *(str(p.relative_to(ROOT)) for p in files)]
        completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
        records.append({"scope": scope, "command": command, "exit_code": completed.returncode,
                        "stdout": completed.stdout, "stderr": completed.stderr})
        print(f"{scope}: exit {completed.returncode}", flush=True)
    return records


def main(argv=None) -> int:
    from .round8_report import render_report
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPORT_DIR)
    parser.add_argument("--record-tests", action="store_true")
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
        raise RuntimeError("Non-runtime results differ; refusing to publish")
    verification = verify() if args.record_tests else []
    failures = [t for t in verification if t["exit_code"] != 0 and t["scope"] != "full_suite"]
    if failures:
        raise RuntimeError("Fractal tests failed; refusing to publish:\n" + "\n".join(
            f"{t['scope']} (exit {t['exit_code']}):\n{t['stdout']}\n{t['stderr']}"
            for t in failures))
    result = {
        **first, "python": sys.version, "platform": platform.platform(),
        "runtime_seconds": first_time,
        "reproducibility": {
            "comparison": "Two fresh processes; deep equality and canonical JSON SHA-256 of every measurement field (no runtime or test metadata).",
            "non_runtime_equal": True,
            "first_non_runtime_sha256": first_hash,
            "second_non_runtime_sha256": second_hash,
            "second_runtime_seconds": second_time,
            "second_run": second,
        },
        "verification": verification,
    }
    markdown = render_report(result)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fractal_round8.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "FRACTAL_ROUND8.md").write_text(markdown)
    for name, r in first["streams"].items():
        print(f"{name}: {r['exact_pattern_scales']}/160, {r['total_bits']}/2560, "
              f"{'PASS' if r['pass'] else 'FAIL'}; {r['choices_by_type']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
