"""Round 9 — exact framed records and whole-budget retention feasibility.

Run from the repository root: python -m training.fractal.round9 --record-tests
The fixture generators, nominal scoring and externally framed slots are unchanged.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
import platform
from statistics import mean
import sys

from . import round2_sieve as repo
from . import round7_codec as previous
from . import round7_part_b as b7
from . import round8
from . import round9_codec as codec
from .round9_search import select_flips
from .round9_bounds import candidate_certificate, all_flip_set_certificate
from .round6_part_b import Option

BASE = "fb15fd62919b235e02c8f37164b8cb848afa9ae8"
BASE_BRANCH = "codex/fractal-round8"
BRANCH = "codex/fractal-round9"
SIDE = 16
BUDGET = 2560
MODES = ("plaquette", "hybrid", "fallback0", "fallback1", "fallback2", "fallback3", "raw")
LOSSLESS = ("plaquette", "hybrid", "raw")
ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "training" / "reports"
streams = round8.streams


def allocate(options_by_pattern, labels, budget=BUDGET, full_score=5):
    """Whole-budget multiple-choice DP; no local budget slices or pass-line tuning.

    State is indexed by exact bits. Maximize total nominal score, then number
    of noisy-parity full retentions, then minimize bits and use lexicographic
    option indices. The secondary objective cannot lower the primary score.
    """
    rows = tuple(tuple(row) for row in options_by_pattern)
    labels = tuple(labels)
    if len(rows) != len(labels) or budget < 0:
        raise ValueError("inconsistent labels or negative budget")
    dp = {0: (0, 0, ())}
    for options, label in zip(rows, labels):
        nxt = {}
        for used, (score, noisy, choices) in dp.items():
            for index, option in enumerate(options):
                bits = used + option.bits
                if bits > budget:
                    continue
                candidate = (score + option.score,
                             noisy + int(label == "noisy_parity" and option.score == full_score),
                             choices + (index,))
                old = nxt.get(bits)
                if old is None or (-candidate[0], -candidate[1], candidate[2]) < (-old[0], -old[1], old[2]):
                    nxt[bits] = candidate
        dp = nxt
    if not dp:
        raise ValueError("budget cannot retain every pattern")
    final_bits = min(dp, key=lambda bits: (-dp[bits][0], -dp[bits][1], bits, dp[bits][2]))
    return tuple(row[i] for row, i in zip(rows, dp[final_bits][2]))


@lru_cache(maxsize=512)
def _candidate_data(grid):
    if len(grid) != SIDE:
        raise ValueError("round-9 experiment uses 16x16 grids")
    flips = select_flips(grid)
    full_scales = tuple(range(5))
    records = {"plaquette": codec.encode_plaquette(grid),
               "hybrid": codec.encode_hybrid(grid, flips),
               "raw": codec.encode_raw(grid)}
    counts = round8._counts(grid)
    options = {}
    # Verify every candidate even if it will never be selected by allocation.
    for name, record in records.items():
        decoded = codec.decode_lossless(record, SIDE)
        if decoded != grid or round8._counts(decoded) != counts:
            raise AssertionError(f"{name} candidate failed exact reconstruction")
        options[name] = Option(name, record, full_scales)
    for scale in range(4):
        name = f"fallback{scale}"
        record = codec.encode_fallback(grid, scale)
        nominal, extra = codec.verify_fallback(grid, record)
        if tuple(nominal) != tuple(range(scale + 1)):
            raise AssertionError("incorrect nominal retained scales")
        if len(record) != codec.fallback_bits(SIDE, scale) or len(record) != (10, 29, 81, 151)[scale]:
            raise AssertionError("incorrect fallback charge")
        options[name] = Option(name, record, tuple(nominal), tuple(extra))
    if records["plaquette"] != "00" + previous.encode_plaquette(grid):
        raise AssertionError("pure plaquette encoding changed")
    if len(records["raw"]) != 258:
        raise AssertionError("raw charge changed")
    boundary, defects = previous.transform(grid)
    flipset = set(flips)
    base = tuple(tuple(bit ^ int(i * SIDE + j in flipset) for j, bit in enumerate(row))
                 for i, row in enumerate(grid))
    base_boundary, base_defects = previous.transform(base)
    ledger = codec.hybrid_cost_ledger(grid, flips)
    details = {"D_ones": len(defects), "boundary_nonzero": any(boundary),
               **{f"{name}_bits": option.bits for name, option in options.items()},
               "hybrid_base_D_ones": len(base_defects),
               "hybrid_base_boundary_nonzero": any(base_boundary),
               "hybrid_flip_count": len(flips), "hybrid_flip_indices": list(flips),
               "hybrid_ledger": ledger}
    return tuple(options[name] for name in MODES), details


def candidate_options(grid):
    return _candidate_data(previous._binary_grid(grid))[0]


def measure_stream(stream, budget=BUDGET, minimum_score=0, minimum_noisy_full=0):
    """Compute Stage-1 costs and exact outcome certificate independently of allocation."""
    stream = tuple(stream)
    if not stream:
        raise ValueError("empty stream")
    rows, labels, metadata = [], [], []
    for i, (label, grid) in enumerate(stream):
        options, details = _candidate_data(previous._binary_grid(grid))
        rows.append(options)
        labels.append(label)
        metadata.append({"index": i, "family": label, **details,
                         "candidates": {o.name: {"bits": o.bits, "record": o.record,
                                                 "score": o.score, "exact_scales": list(o.exact_scales),
                                                 "fallback_extra_complete_scales": list(o.fallback_repo_extra_complete_scales)}
                                        for o in options}})
    certificate = candidate_certificate(rows, labels, budget=budget, minimum_score=minimum_score,
                                        minimum_noisy_full=minimum_noisy_full)
    allocation = allocate(rows, labels, budget)
    used = sum(o.bits for o in allocation)
    score = sum(o.score for o in allocation)
    selected = [{**m, "option": o.name, "bits": o.bits, "score": o.score,
                 "exact_scales": list(o.exact_scales)} for m, o in zip(metadata, allocation)]
    noisy_full = sum(label == "noisy_parity" and o.score == 5 for label, o in zip(labels, allocation))
    all_exact = sum(min(o.bits for o in row if o.score == 5) for row in rows)
    if used > budget or score != certificate["optimum_score"] or all_exact != certificate["minimum_full_bits"]:
        raise AssertionError("allocator or full-retention sum disagrees with outcome certificate")
    if (noisy_full != certificate["max_noisy_full_at_optimum"]
            or used != certificate["minimum_bits_at_score_and_noisy_optimum"]):
        raise AssertionError("allocator missed secondary noisy retention optimum")
    counts = Counter(o.name for o in allocation)
    return {"size": SIDE, "scale_count": 5, "patterns": len(rows), "budget_bits": budget,
            "total_bits": used, "unused_bits": budget - used,
            "exact_pattern_scales": score, "total_pattern_scales": 5 * len(rows),
            "all_exact_min_candidate_bits": all_exact,
            "all_plaquette_bits": sum(r["plaquette_bits"] for r in selected),
            "choices_by_type": {name: counts[name] for name in MODES},
            "totals_by_type": {name: {"patterns": counts[name],
                                      "bits": sum(o.bits for o in allocation if o.name == name),
                                      "score": sum(o.score for o in allocation if o.name == name)} for name in MODES},
            "noisy_patterns": labels.count("noisy_parity"), "noisy_full": noisy_full,
            "noisy_choices_by_type": {name: sum(label == "noisy_parity" and o.name == name
                                                for label, o in zip(labels, allocation)) for name in MODES},
            "certificate": certificate,
            "exactness": {"lossless_candidate_records": 3 * len(rows), "lossless_exact": 3 * len(rows),
                          "fallback_candidates": 4 * len(rows), "fallback_exact_retained_counts": 4 * len(rows)},
            "allocation": selected}


def crossover(standard):
    """Same unfiltered round-8 B1/B2 observation pool, all seven charged records."""
    observations = []
    for roughness in b7.ROUGHNESS_LEVELS:
        paths = iter(b7.walk_paths())
        for index, (label, _) in enumerate(standard):
            if label == "clumped":
                _, details = _candidate_data(b7.walk_blob(next(paths), roughness))
                observations.append({"source": "B1", "roughness": roughness, "index": index, **details})
    levels = sorted(set(b7.AUXILIARY_FLIP_COUNTS) | {b7._flip_count(p) for p in b7.FLIP_PERCENTS})
    for flips in levels:
        for index, (grid, permutation) in round8.parity_samples(standard).items():
            positions = sorted(permutation[:flips])
            _, details = _candidate_data(b7._flip_grid(grid, positions))
            observations.append({"source": "B2", "flip_count": flips, "index": index,
                                 "injected_flip_indices": positions, **details})
    by_d = defaultdict(list)
    for row in observations:
        by_d[row["D_ones"]].append(row)
    pairs = tuple(combinations(MODES, 2))

    def pair_counts(rows, left, right):
        deltas = [r[f"{left}_bits"] - r[f"{right}_bits"] for r in rows]
        return {"left_cheaper": sum(d < 0 for d in deltas), "tie": sum(d == 0 for d in deltas),
                "right_cheaper": sum(d > 0 for d in deltas)}

    curve = []
    for d, rows in sorted(by_d.items()):
        entry = {"D_ones": d, "patterns": len(rows)}
        for name in MODES:
            costs = [r[f"{name}_bits"] for r in rows]
            entry[name] = {"min": min(costs), "mean": mean(costs), "max": max(costs)}
        for left, right in pairs:
            entry[f"{left}_vs_{right}"] = pair_counts(rows, left, right)
        curve.append(entry)
    brackets = {}
    for left, right in pairs:
        key = f"{left}_vs_{right}"
        right_cheaper = [r["D_ones"] for r in curve if r[key]["right_cheaper"]]
        left_cheaper = [r["D_ones"] for r in curve if r[key]["left_cheaper"]]
        last_nonexpensive = max((r["D_ones"] for r in curve if r[key]["left_cheaper"] or r[key]["tie"]), default=-1)
        mean_cross = next((r["D_ones"] for r in curve if r[left]["mean"] > r[right]["mean"]), None)
        brackets[key] = {"first_D_right_strictly_cheaper": min(right_cheaper, default=None),
                         "last_D_left_strictly_cheaper": max(left_cheaper, default=None),
                         "D_values_with_both_strict_outcomes": sorted(set(right_cheaper) & set(left_cheaper)),
                         "D_values_with_ties": [r["D_ones"] for r in curve if r[key]["tie"]],
                         "first_observed_D_always_right_strictly_cheaper_at_or_above": next(
                             (r["D_ones"] for r in curve if r["D_ones"] > last_nonexpensive), None),
                         "first_D_right_mean_strictly_cheaper": mean_cross,
                         "later_D_with_left_mean_at_or_below_right": [r["D_ones"] for r in curve if mean_cross is not None
                                                                     and r["D_ones"] > mean_cross and r[left]["mean"] <= r[right]["mean"]],
                         **pair_counts(observations, left, right)}
    return {"observations": observations, "observations_by_D": curve, "pairwise_crossovers": brackets,
            "observation_count": len(observations), "B1_count": sum(r["source"] == "B1" for r in observations),
            "B2_count": sum(r["source"] == "B2" for r in observations),
            "lossless_candidate_records_verified": 3 * len(observations),
            "fallback_candidate_records_verified": 4 * len(observations)}


def measure():
    stream_map = streams()
    results = {name: measure_stream(stream, minimum_score={"S1": 150, "S2": None, "S3": 160}[name],
                                    minimum_noisy_full=12 if name == "S2" else 0)
               for name, stream in stream_map.items()}
    # Supplemental bounds cover even unvisited F; they can be inconclusive
    # and never enter the real-record allocation or its exact menu certificate.
    all_flip_set_bounds = {
        "S1": all_flip_set_certificate(stream_map["S1"], minimum_score=150),
        "S2": all_flip_set_certificate(stream_map["S2"],
                                       minimum_score=results["S2"]["certificate"]["optimum_score"],
                                       minimum_noisy_full=12),
    }
    for name, bound in all_flip_set_bounds.items():
        for row, relaxed in zip(results[name]["allocation"], bound["patterns"]):
            if (relaxed["hybrid_bits_lower_bound"] > row["hybrid_bits"]
                    or relaxed["minimum_full_bits_lower_bound"] >
                    min(row[f"{mode}_bits"] for mode in LOSSLESS)):
                raise AssertionError("optimistic bound exceeds a real full-retention cost")
    stage1 = {name: {"minimum_full_bits": r["certificate"]["minimum_full_bits"],
                     "optimum_score": r["certificate"]["optimum_score"],
                     "max_noisy_full_at_optimum": r["certificate"]["max_noisy_full_at_optimum"]}
              for name, r in results.items()}
    # The complete Stage-1 certificate for every stream precedes verdicts.
    for name, result in results.items():
        cert = result["certificate"]
        optimum = cert["optimum_score"]
        target_met = (optimum >= 150 if name == "S1" else
                      cert["max_noisy_full_at_optimum"] >= 12 if name == "S2" else optimum == 160)
        result["pass_lines"] = {"budget_at_most": BUDGET, "score_equals_optimum": True}
        if name == "S2":
            result["pass_lines"]["noisy_full_at_least"] = 12
        else:
            result["pass_lines"]["score_at_least"] = 150 if name == "S1" else 160
        result["pass_checks"] = {"budget": result["total_bits"] <= BUDGET,
                                 "optimum": result["exact_pattern_scales"] == optimum,
                                 "target": target_met}
        result["pass"] = all(result["pass_checks"].values())
        result["verdict"] = "PASS" if result["pass"] else ("FORMAT-BOUND" if not target_met and name != "S3" else "FAIL")
        if result["verdict"] == "FORMAT-BOUND":
            bound = all_flip_set_bounds[name]
            globally_bound = bound["pass_line_impossible_under_format"]
            result["format_bound_scope"] = "all_flip_sets" if globally_bound else "generated_record_menu"
            result["format_bound_certificate_bits"] = (bound["minimum_pass_bits_lower_bound"]
                                                       if globally_bound else cert["minimum_pass_bits"])
    return {"base_commit": BASE, "base_branch": BASE_BRANCH, "branch": BRANCH,
            "side": SIDE, "budget_bits": BUDGET,
            "seeds": {"standard": repo.STREAM_SEED, "walk": b7.WALK_SEED, "noise": b7.FLIP_SEED},
            "format": {"frame_length_external": True, "side_known": True,
                       "pure_tag": "00", "hybrid_tag": "01", "raw_tag": "11",
                       "hybrid_exception_rank_width": "(C(256,f)-1).bit_length()",
                       "hybrid_exception_count": "Elias gamma(f+1)",
                       "hybrid_defect_rank_width": "(C(225,d)-1).bit_length()",
                       "hybrid_nonflat_selector_bits": 1,
                       "hybrid_enumerative_defect_count_bits": 8,
                       "hybrid_rice_parameter_bits": 3,
                       "fallback_total_bits": [10, 29, 81, 151],
                       "fallback_tag_bits": [1, 2, 2, 2], "raw_total_bits": 258,
                       "score": "Nominal complete aligned count scales; forced extra counts verified but unscored"},
            "stage1_feasibility": stage1,
            "streams": results, "all_fixed_lines_pass": all(r["pass"] for r in results.values()),
            "all_flip_set_cost_certificates": all_flip_set_bounds,
            "crossover": crossover(stream_map["S3"])}


digest = round8.digest


def fresh_measurement():
    """Cold process; includes no inherited selector cache or runtime metadata."""
    from subprocess import run
    from time import perf_counter
    start = perf_counter()
    completed = run([sys.executable, "-m", "training.fractal.round9", "--measure-only"], cwd=ROOT,
                    text=True, capture_output=True)
    if completed.returncode:
        raise RuntimeError(f"Measurement failed (exit {completed.returncode}):\n{completed.stdout}\n{completed.stderr}")
    return json.loads(completed.stdout), perf_counter() - start


def verify():
    from subprocess import run
    groups = [("round9", sorted((ROOT / "tests").glob("test_fractal_round9*.py"))),
              ("all_fractal", sorted((ROOT / "tests").glob("test_fractal*.py"))),
              ("full_suite", [ROOT / "tests"])]
    records = []
    for scope, files in groups:
        try:
            executable = str(Path(sys.executable).absolute().relative_to(ROOT))
        except ValueError:
            executable = sys.executable
        command = [executable, "-m", "pytest", "-q", *(str(p.relative_to(ROOT)) for p in files)]
        completed = run(command, cwd=ROOT, text=True, capture_output=True)
        records.append({"scope": scope, "command": command, "exit_code": completed.returncode,
                        "stdout": completed.stdout, "stderr": completed.stderr})
        print(f"{scope}: exit {completed.returncode}", flush=True)
    return records


def main(argv=None):
    from .round9_report import render_report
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
    failures = [t for t in verification if t["exit_code"] and t["scope"] != "full_suite"]
    if failures:
        raise RuntimeError("Fractal tests failed; refusing to publish:\n" + "\n".join(
            f"{t['scope']} (exit {t['exit_code']}):\n{t['stdout']}\n{t['stderr']}" for t in failures))
    result = {**first, "python": sys.version, "platform": platform.platform(), "runtime_seconds": first_time,
              "reproducibility": {"comparison": "Two fresh processes; deep equality and canonical JSON SHA-256 of every measurement field (excluding runtime and test metadata).",
                                  "non_runtime_equal": True, "first_non_runtime_sha256": first_hash,
                                  "second_non_runtime_sha256": second_hash, "second_runtime_seconds": second_time,
                                  "second_run": second}, "verification": verification}
    markdown = render_report(result)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "fractal_round9.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (args.output_dir / "FRACTAL_ROUND9.md").write_text(markdown)
    for name, r in first["streams"].items():
        print(f"Stage 1 {name}: full retention {r['all_exact_min_candidate_bits']} bits; "
              f"optimum {r['certificate']['optimum_score']}/160", flush=True)
    for name, r in first["streams"].items():
        print(f"Stage 2 {name}: {r['exact_pattern_scales']}/160, {r['total_bits']}/2560, "
              f"{r['verdict']}; {r['choices_by_type']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
