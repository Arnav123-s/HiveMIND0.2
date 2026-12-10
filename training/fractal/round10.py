"""Round 10: exact causal plaquette records, fixed fixtures and menu frontiers.

Run twice in fresh processes with --measurement; use --report to compare the
measurements and publish the Markdown/JSON reports. No generation-path change.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import itertools
import json
import math
from pathlib import Path
from time import perf_counter

from . import round9, round10_codec as codec, round10_stats as stats
from .round10_allocate import solve
from .round10_stream import encode_stream, decode_stream, evaluate
from .round6_part_b import Option
from .round7_codec import transform

BASE = "51e865867e298e5abb88cff2ec5a156ebee6df8c"
BRANCH = "codex/fractal-round10"
BUDGET = 2560
SIDE = 16
SCORES = tuple(range(147, 161))
FROZEN = ("Frozen3", "Frozen24")
MODES = (*round9.MODES, "KT3", *FROZEN)
REPORT_DIR = Path(__file__).resolve().parents[1] / "reports"


def canonical(value):
    return json.dumps(json.loads(json.dumps(value, allow_nan=False)), sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def context_counts(grid, count, force_single=False):
    """Fit only from the source's causal contexts; no assumed likely direction."""
    rows = [[0, 0] for _ in range(count)]
    for i in range(1, SIDE):
        for j in range(1, SIDE):
            nw, n, w, x = grid[i-1][j-1], grid[i-1][j], grid[i][j-1], grid[i][j]
            h, v = n ^ nw, w ^ nw
            d = x ^ n ^ w ^ nw
            ctx = h + v
            if count == 24:
                upper = n ^ grid[i-1][j+1] if j+1 < SIDE else 0
                corner = w ^ grid[i-1][j-1] ^ grid[i][j-2] ^ grid[i-1][j-2] if j > 1 else 0
                ctx = 8*ctx + 4*upper + 2*nw + corner
            rows[0 if force_single else ctx][d] += 1
    if tuple(map(tuple, rows)) != codec.context_counts(grid, count, force_single=force_single):
        raise AssertionError("independent fitting contexts disagree with arithmetic encoder")
    if not force_single and tuple(map(tuple, rows)) != stats.context_counts(grid, count):
        raise AssertionError("independent diagnostic context counts disagree")
    return rows


@lru_cache(maxsize=32768)
def fit_entry(n0, n1):
    if n0+n1 == 0:
        return 15  # midpoint tie: lower q; entry is unobserved in fitting population
    return min(range(32), key=lambda q: (-(n0*math.log2((63-2*q)/64) + n1*math.log2((2*q+1)/64)), q))


def fit_tables(grids, populations, force_single=False):
    result = {}
    for mode, n in zip(FROZEN, (3, 24)):
        counts = [context_counts(grid, n, force_single) for grid in grids]
        variants = []
        for label, indices in populations.items():
            pooled = tuple(tuple(sum(counts[i][j][b] for i in indices) for b in (0, 1)) for j in range(n))
            table = tuple(fit_entry(*pair) for pair in pooled)
            variants.append({"population": label, "indices": list(indices), "counts": pooled, "table": table})
        result[mode] = variants
    return result


def record_ledger(option, grid):
    """Partition every record bit into disjoint wire fields, including legacy tags."""
    name, record = option.name, option.record
    if name in ("KT3", *FROZEN):
        ledger = {k: v for k, v in codec.ledger(record).items() if k != "total_bits"}
    elif name == "plaquette":
        ledger = {"mode_tag_bits": 2, "base_prefix_bits": 2}
        if record[2:4] == "10":
            ledger["boundary_bits"] = 31
        else:
            ledger.update(boundary_flag_bits=1, boundary_bits=31 if record[4] == "1" else 0,
                          rice_parameter_bits=3)
            ledger["rice_gap_payload_bits"] = len(record) - sum(ledger.values())
    elif name == "hybrid":
        prior = round9._candidate_data(grid)[1]["hybrid_ledger"]
        keys = ("mode_tag_bits", "base_prefix_bits", "boundary_flag_bits", "boundary_bits",
                "flip_count_bits", "exception_payload_bits", "defect_selector_bits",
                "defect_count_bits", "rice_parameter_bits", "defect_payload_bits")
        ledger = {k: prior[k] for k in keys}
    else:
        tag = 1 if name == "fallback0" else 2
        ledger = {"mode_tag_bits": tag,
                  "raw_cell_bits" if name == "raw" else "fallback_payload_bits": len(record)-tag}
    assert sum(ledger.values()) == len(record), (name, ledger, len(record))
    return ledger


def contextual_option(grid, name, table=None, force_single=False):
    record = codec.encode(grid, name, table=table, force_single=force_single)
    if codec.decode(record, table=table, force_single=force_single) != grid:
        raise AssertionError(f"{name} failed candidate decoding")
    return Option(name, record, tuple(range(5)))


def menu_best(results, group, physical=False):
    """Take the pointwise minimum over feasible, concrete transmitted tables."""
    allowed = {"round9": {"legacy"}, "KT3": {"kt"}, "Frozen3": {"f3"},
               "Frozen24": {"f24"}, "KT3+Frozen3": {"kt_f3", "kt"},
               "KT3+Frozen24": {"kt_f24", "kt"},
               "augmented": {"kt", "kt_f3", "kt_f24", "kt_both"}}[group]
    pool = [r for r in results if r["family"] in allowed]
    key = "physical" if physical else "indexed"
    eligible = [r for r in pool if r[key]["allocation"] is not None]
    if not eligible:
        raise AssertionError("no feasible allocation")
    winner = min(eligible, key=lambda r: (-r[key]["score"], -r[key]["noisy_full"],
                  r[key]["used"], tuple(MODES.index(o.name) for o in r[key]["allocation"]), r["id"]))
    frontier, source = {}, {}
    frame = winner["frame_bits"] if physical else 0
    for s in range(5*len(winner[key]["allocation"])+1):
        value, r_id = min((r[key]["frontier"][s], r["id"]) for r in pool if s in r[key]["frontier"])
        frontier[str(s)] = ((value + frame + 7)//8)*8 if physical else value
        source[str(s)] = r_id
    return winner, frontier, source


def verify_solution(row, stream, physical=False, force_single=False):
    solution = row["physical" if physical else "indexed"]
    choices = solution["allocation"]
    tables = {k: row["tables"][k] for k in solution["tables_used"]}
    payload = encode_stream(choices, tables)
    decoded = decode_stream(payload, count=len(stream), force_single=force_single)
    measured = evaluate(decoded, stream)
    accounting = decoded.accounting
    assert measured["exact_pattern_scales"] == solution["score"]
    assert measured["noisy_full"] == solution["noisy_full"]
    assert accounting["indexed_bits"] == solution["used"]
    assert accounting["table_bits"] == solution["table_bits"]
    assert accounting["record_bits"] == sum(o.bits for o in choices)
    assert accounting["physical_bits" if physical else "indexed_bits"] <= BUDGET
    assert decoded.tables == tables
    # Full itemized charges (legacy tags/boundary/parameters/ranks are already
    # embodied in the actual round-9 bitstrings, whose lengths never change).
    by_type = {}
    contextual_ledgers = []
    all_ledgers = []
    total_fields = Counter()
    for i, o in enumerate(choices):
        item = by_type.setdefault(o.name, {"patterns": 0, "record_bits": 0, "score": 0})
        item["patterns"] += 1
        item["record_bits"] += o.bits
        item["score"] += o.score
        ledger = record_ledger(o, stream[i][1])
        total_fields.update(ledger)
        all_ledgers.append({"index": i, "mode": o.name, **ledger, "total_bits": o.bits})
        if o.name in ("KT3", *FROZEN):
            contextual_ledgers.append({"index": i, "mode": o.name, **codec.ledger(o.record)})
    assert sum(total_fields.values()) == accounting["record_bits"]
    measured.update({"scenario": row["id"], "fit_populations": row["populations"],
                     "tables": tables, "accounting": accounting, "record_types": by_type,
                     "contextual_ledgers": contextual_ledgers, "record_ledgers": all_ledgers,
                     "record_field_totals": dict(total_fields),
                     "choices": [{"index": i, "mode": o.name, "bits": o.bits, "record": o.record,
                                  "nominal_score": o.score} for i, o in enumerate(choices)],
                     "bits_per_exact_scale": accounting["physical_bits" if physical else "indexed_bits"] / solution["score"],
                     "unused_budget_bits": BUDGET-accounting["physical_bits" if physical else "indexed_bits"]})
    return measured


def experiment(stream, base_rows, force_single=False):
    labels, grids = zip(*stream)
    frame_bits = 8*len(stream)
    physical_budget = BUDGET - frame_bits  # budget is byte-aligned
    baseline = round9.allocate(base_rows, labels, BUDGET)
    survivors = tuple(i for i, choice in enumerate(baseline) if choice.score == 5)
    nonflat = tuple(i for i, grid in enumerate(grids) if transform(grid)[1])
    populations = {"all": tuple(range(len(stream))), "round9_survivors": survivors,
                   "nonzero_D_population": nonflat}
    fitted = fit_tables(grids, populations, force_single)
    kt = tuple(contextual_option(grid, "KT3", force_single=force_single) for grid in grids)
    frozen_options = {}
    for mode in FROZEN:
        for variant in fitted[mode]:
            table = variant["table"]
            key = (mode, table)
            if key not in frozen_options:
                frozen_options[key] = tuple(contextual_option(grid, mode, table, force_single) for grid in grids)
    results = []

    def add(family, with_kt, variants):
        tables = {mode: v["table"] for mode, v in variants.items()}
        pops = {mode: v["population"] for mode, v in variants.items()}
        scenario = family + "".join(f"/{mode}:{pops[mode]}" for mode in FROZEN if mode in pops)
        rows = tuple(tuple(row) + ((kt[i],) if with_kt else ()) + tuple(
            frozen_options[(mode, tables[mode])][i] for mode in FROZEN if mode in tables)
                     for i, row in enumerate(base_rows))
        indexed = solve(rows, labels, tables, BUDGET)
        physical = solve(rows, labels, tables, physical_budget)
        results.append({"family": family, "id": scenario, "tables": tables, "populations": pops,
                        "indexed": indexed, "physical": physical, "frame_bits": frame_bits})

    add("legacy", False, {})
    add("kt", True, {})
    for mode, fam in zip(FROZEN, ("f3", "f24")):
        for v in fitted[mode]:
            add(fam, False, {mode: v})
            add("kt_"+fam, True, {mode: v})
    for v3, v24 in itertools.product(fitted["Frozen3"], fitted["Frozen24"]):
        add("kt_both", True, {"Frozen3": v3, "Frozen24": v24})
    # Legacy cross-check against unmodified allocation code, including tie-break.
    if results[0]["indexed"]["allocation"] != baseline:
        raise AssertionError("new outcome DP did not reproduce round-9 allocation")
    groups = ("round9", "KT3", "Frozen3", "Frozen24", "KT3+Frozen3", "KT3+Frozen24", "augmented")
    winners = {}
    for group in groups:
        out = {}
        for physical in (False, True):
            winner, frontier, sources = menu_best(results, group, physical)
            out["physical" if physical else "indexed"] = {"frontier": frontier, "frontier_scenario": sources,
                "best": verify_solution(winner, stream, physical, force_single)}
        winners[group] = out
    # Record exact candidate lengths for every table, including non-survivors.
    candidate_prices = []
    for i, row in enumerate(base_rows):
        d = {o.name: o.bits for o in row}
        d["KT3"] = kt[i].bits
        for mode in FROZEN:
            d[mode] = {v["population"]: frozen_options[(mode, v["table"])][i].bits for v in fitted[mode]}
        candidate_prices.append(d)
    scenario_summary = [{"id": r["id"], "family": r["family"], "populations": r["populations"],
                         "tables": r["tables"], **{key: {k: v for k, v in r[key].items() if k not in ("allocation",)}
                                                     for key in ("indexed", "physical")}} for r in results]
    output = {"mode": "single_state_control" if force_single else "causal", "labels": list(labels),
              "populations": populations, "table_candidates": fitted, "scenario_results": scenario_summary,
              "menus": winners, "candidate_record_bits": candidate_prices}
    if force_single:
        # Reprice the historical valid variable-width tag, 0000 rather than
        # 00000. Its arithmetic and boundary bits are identical; this derived
        # diagnostic is not offered in the final menu. Repeat every run.
        shorter = tuple(Option("KT3", o.record[1:], o.exact_scales) for o in kt)
        pilot_rows = tuple(tuple(row) + (o,) for row, o in zip(base_rows, shorter))
        pilot = solve(pilot_rows, labels, {}, BUDGET)
        output["alternate_short_tag"] = {"KT3_tag": "0000", "control_score": pilot["score"],
            "forced_single_frontier_147_to_160": [pilot["frontier"][s] for s in SCORES],
            "cheaper_slots": [{"index": i, "saving_bits": min(o.bits for o in row if o.score == 5)-short.bits}
                              for i, (row, short) in enumerate(zip(base_rows, shorter))
                              if short.bits < min(o.bits for o in row if o.score == 5)],
            "note": "Historical variable-width selector, reproduced analytically from real forced-single arithmetic records by removing one tag bit; final selector charges the same five bits to all new modes."}
    return output


def measure():
    fixtures = round9.streams()
    # Stage 1: exact diagnostic data on the frozen sponge fixture; no reseeding.
    diagnostic = stats.measure(fixtures["S1"])
    results = {}
    for key in ("S1", "S3", "S2"):
        stream = fixtures[key]
        rows = tuple(round9.candidate_options(grid) for _, grid in stream)
        results[key] = experiment(stream, rows)
        if key == "S1":
            results["S1_single_state_control"] = experiment(stream, rows, True)
    sponge = results["S1"]["menus"]
    control = results["S1_single_state_control"]["menus"]
    legacy = sponge["round9"]["indexed"]
    assert legacy["best"]["exact_pattern_scales"] == 147
    assert [legacy["frontier"][str(s)] for s in SCORES] == [2555,2607,2663,2715,2775,2827,2892,2944,3012,3064,3134,3199,3269,3340]
    assert results["S3"]["menus"]["augmented"]["indexed"]["best"]["exact_pattern_scales"] == 160
    assert results["S2"]["menus"]["round9"]["indexed"]["best"]["exact_pattern_scales"] == 153
    cf = control["augmented"]["indexed"]["frontier"]
    return {"base_commit": BASE, "branch": BRANCH, "budget_bits": BUDGET,
            "fixture_seeds": {"standard": 20261212, "walk": 20261215, "noise": 20261216},
            "fixture_sha256": {k: digest(v) for k, v in fixtures.items()},
            "stage1_diagnostic": diagnostic, "streams": results,
            "context_removed": {"matches_round9_frontier": cf == legacy["frontier"],
                "frontier_diff": {s: cf[s]-legacy["frontier"][s] for s in legacy["frontier"]},
                "round9_score": 147, "control_score": control["augmented"]["indexed"]["best"]["exact_pattern_scales"],
                "alternative_short_tag_pilot": results["S1_single_state_control"]["alternate_short_tag"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurement", type=Path, help="write one fresh deterministic result")
    parser.add_argument("--report", nargs=2, type=Path, metavar=("FIRST", "SECOND"), help="compare two results and publish reports")
    parser.add_argument("--test-log", action="append", type=Path, default=[])
    args = parser.parse_args()
    if args.report:
        from .round10_report import publish
        publish(*args.report, test_logs=args.test_log)
    else:
        start = perf_counter()
        result = measure()
        elapsed = perf_counter()-start
        target = args.measurement or REPORT_DIR / "fractal_round10_measurement.json"
        target.write_text(json.dumps({"measurement": result, "sha256": digest(result), "runtime_seconds": elapsed}, indent=2, sort_keys=True)+"\n")
        print(f"{target}: {digest(result)} ({elapsed:.3f}s)")


if __name__ == "__main__":
    main()
