"""Audit round 11's pinned boundary claim, then remeasure one extra candidate.

The original persisted measurement is read-only. The indexed allocator,
fixture, scoring, table fits and all old choices are retained. This entry
point additionally emits the full-retention winner as a sequential log.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from . import round9, round10, round11
from . import round11_codec as codec, round11_stream as wire
from . import round11_sequential as sequential
from .round7_codec import transform


def _kt(bits):
    """Ideal negative log likelihood under a symmetric KT prior."""
    n, k = len(bits), sum(bits)
    return (math.lgamma(n+1) + 2*math.lgamma(.5)
            - math.lgamma(k+.5) - math.lgamma(n-k+.5)) / math.log(2)


def _prices(patterns, *, origin=False):
    # With origins: top includes origin. Otherwise both lines have 15 bits.
    lines = [line for b in patterns for line in (b[0 if origin else 1:16], b[16:])]
    chunks = [b if origin else b[1:] for b in patterns]
    pooled = tuple(bit for b in chunks for bit in b)
    return {"symbols": len(pooled), "ones": sum(pooled),
            "persistent": _kt(pooled),
            "restart_per_pattern": sum(map(_kt, chunks)),
            "restart_per_line": sum(map(_kt, lines))}


def audit(stream):
    """Decode the committed winner and reconcile its ledger against S1."""
    original = json.loads((round11.REPORT_DIR / "fractal_round11.json").read_text())
    full = original["results"]["combined"]["full"]
    acc = full["accounting"]
    decoded = wire.decode_stream(bytes.fromhex(acc["hex"]), count=len(stream))
    assert decoded.accounting == acc
    assert round10.digest(stream) == original["fixture_sha256"] == round11.FIXTURE_SHA256
    assert wire.evaluate(decoded, stream)["exact_pattern_scales"] == round11.FULL
    assert acc["indexed_bits"] == 2528
    weights, bw = codec.fresh_weights(), codec.fresh_boundary_weights()
    all_boundaries, coded_boundaries, rows, trial_records = [], [], [], []
    for i, ((family, _), rec) in enumerate(zip(stream, decoded.records)):
        if family != "jagged":
            trial_records.append(rec.record)
            continue
        assert rec.mode == "StreamKT24"
        boundary = transform(rec.grid)[0]
        all_boundaries.append(boundary)
        fields = codec.ledger(rec.record, rec.grid, weights=weights)
        assert fields == {**full["record_fields"][i]["fields"], "total_bits": rec.bits}
        cost = width = 0
        choice = codec.boundary_mode(rec.record)
        if choice == "coded":
            coded_boundaries.append(boundary)
            lo, hi, d = codec.boundary_interval(boundary)
            cost = math.log2(d) - math.log2(hi-lo)
            width = len(codec.boundary_cell(boundary))
            assert fields["boundary_bits"] == width
            trial = codec.encode_persistent(rec.grid, weights, bw)
        else:
            assert choice == "zero" and not any(boundary)
            trial = codec.encode(rec.grid, rec.mode, weights=weights, boundary_mode=choice)
            codec.advance_boundary(bw, boundary)
        trial_records.append(trial)
        rows.append({"slot": i, "origin": boundary[0], "top_ones": sum(boundary[1:16]),
                     "left_ones": sum(boundary[16:]), "choice": choice,
                     "chain_cell_bits": width, "chain_ideal_bits": cost,
                     "old_record_bits": rec.bits, "trial_record_bits": len(trial)})
    ideal = sum(row["chain_ideal_bits"] for row in rows)
    width = sum(row["chain_cell_bits"] for row in rows)
    assert width == full["fields_by_family"]["jagged"]["boundary_bits"] == 309
    assert len(coded_boundaries) == 15 and len(all_boundaries) == 16
    trial = wire.decode_stream(wire.encode_stream(trial_records), count=len(stream))
    assert wire.evaluate(trial, stream)["exact_pattern_scales"] == round11.FULL
    return {"baseline_indexed_bits": acc["indexed_bits"],
            "baseline_sha256": acc["sha256"], "coded_patterns": len(coded_boundaries),
            "coded_origins_bits": len(coded_boundaries),
            "coded_first_left_ideal_bits": len(coded_boundaries),
            "coded_remaining_transition_ideal_bits": ideal-2*len(coded_boundaries),
            "chain_ideal_bits": ideal, "cell_containment_bits": width-ideal,
            "chain_cell_bits": width,
            "baseline_fields_by_family": full["fields_by_family"],
            "prices": {"all_differences": _prices(all_boundaries),
                       "coded_differences": _prices(coded_boundaries),
                       "all_with_origins": _prices(all_boundaries, origin=True),
                       "coded_with_origins": _prices(coded_boundaries, origin=True)},
            "same_history_trial_bits": trial.accounting["indexed_bits"],
            "same_history_trial_boundary_counts": trial.accounting["counting"]["boundary_counts_zero_one"],
            "rows": rows}


def measure():
    fixture = round9.streams()["S1"]
    check = audit(fixture)
    # Compare actual record prices for fixed prior history, not ideal bits
    # from a differently sized population. Only add the candidate on a win.
    assert check["same_history_trial_bits"] < check["baseline_indexed_bits"]
    measured = round11.measure(persistent_boundary=True)
    full = measured["results"]["combined"]["full"]
    budget = measured["results"]["combined"]["budget"]
    acc = full["accounting"]
    decoded = wire.decode_stream(bytes.fromhex(acc["hex"]), count=len(fixture))
    records = [r.record for r in decoded.records]
    data = sequential.encode_stream(records)
    log = sequential.decode_stream(data)
    assert tuple(r.record for r in log.records) == tuple(records)
    assert tuple(r.grid for r in log.records) == tuple(r.grid for r in decoded.records)
    assert sequential.encode_stream([r.record for r in log.records]) == data
    score = wire.evaluate(log, fixture)
    assert score["exact_pattern_scales"] == round11.FULL
    return {"base_commit": "2027e3d38a1ec8bd418ab8f772c6a2eb6e56c091",
            "branch": measured["branch"], "fixture_sha256": measured["fixture_sha256"],
            "budget_bits": measured["budget_bits"], "audit": check,
            "full": full, "budget": budget, "scenario_summary": measured["scenario_summary"],
            "full_retention_bits": acc["indexed_bits"], "score_at_budget": budget["exact_pattern_scales"],
            "sequential": log.accounting, "sequential_score": score["exact_pattern_scales"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurement", type=Path, required=True)
    args = p.parse_args()
    data = measure()
    args.measurement.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(f"{args.measurement}: {data['full_retention_bits']} indexed bits, "
          f"{data['score_at_budget']}/160 at {round11.BUDGET}, "
          f"{data['sequential']['physical_bits']} sequential bits, SHA256 {round10.digest(data)}")


if __name__ == "__main__":
    main()
