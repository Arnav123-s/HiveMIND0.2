"""Independently replay the ensemble's serialized winning records.

Run from the repository root:
    python -m training.fractal.round11_ensemble_verify
Or supply --report PATH to verify a different report or --input-dir DIR
to verify the 100 individual measurements before aggregation.

This does not import the audit runner or report aggregator and does not
re-solve the exponential allocator. It checks the reported frontier for
consistency and re-derives costs, scores, selected modes, drops and aggregate metrics
from bytes, independently regenerated grids, and the original wire evaluator.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean, median, pstdev, stdev

from . import round2_sieve as gen, round7_part_b as walks
from . import round9, round10 as r10, round11 as r11, round11_stream as wire

N = 100
FAMILIES = ("parity", "jagged")
GROUPS = ("persistent_counting_records", "fitted_table_records",
          "local_adaptive_counting_records", "other_records")
FITTED = ("Frozen3", "Frozen24", "CodedFrozen3", "CodedFrozen24")


def verify_record(row, arm, stream):
    result = row[arm]
    data = bytes.fromhex(result["serialized_hex"])
    assert data.hex() == result["serialized_hex"]
    assert hashlib.sha256(data).hexdigest() == result["sha256"]
    decoded = wire.decode_stream(data, count=32)
    # Original evaluator checks every known block count and nominal retained
    # level against source; it never counts a guessed or wrong count.
    evaluated = wire.evaluate(decoded, stream)
    assert wire.encode_stream(tuple(r.record for r in decoded.records), decoded.tables) == data
    scenarios = result["scenario"].split("/")
    assert [s.split(":")[0] for s in scenarios] == ["Frozen3", "Frozen24"]
    assert all(s.split(":")[1] in ("all", "round9_survivors", "nonzero_D_population") for s in scenarios)
    if decoded.tables:
        # Independently verify the selected tables are exactly those produced
        # by the original fitter for the named populations, not extra fits.
        selected = dict(s.split(":") for s in scenarios)
        needed = {selected[m] for m in decoded.tables}
        labels, grids = zip(*stream)
        populations = {}
        if "all" in needed:
            populations["all"] = tuple(range(32))
        if "nonzero_D_population" in needed:
            populations["nonzero_D_population"] = tuple(
                k for k, g in enumerate(grids) if any(
                    g[i][j] ^ g[i-1][j] ^ g[i][j-1] ^ g[i-1][j-1]
                    for i in range(1, 16) for j in range(1, 16)))
        if "round9_survivors" in needed:
            legacy = tuple(round9.candidate_options(g) for g in grids)
            a = round9.allocate(legacy, labels, 2560)
            populations["round9_survivors"] = tuple(i for i, o in enumerate(a) if o.score == 5)
        fits = r10.fit_tables(grids, populations)
        for m, table in decoded.tables.items():
            expected = next(v["table"] for v in fits[m] if v["population"] == selected[m])
            assert table == expected

    indexed = sum(len(rec.record) for rec in decoded.records) + sum(5*len(t) for t in decoded.tables.values())
    expected = {
        "scales_retained": evaluated["exact_pattern_scales"],
        "actual_complete_scales": evaluated["actual_complete_scales"],
        "indexed_bits": indexed, "standalone_bits": 8*len(data),
        "record_bits": sum(len(rec.record) for rec in decoded.records),
        "table_bits": sum(5*len(t) for t in decoded.tables.values()),
        "directory_bits": 8*len(decoded.records), "padding_bits": (-indexed) % 8,
        "slot_modes": [rec.mode for rec in decoded.records],
    }
    for key, value in expected.items():
        assert result[key] == value, (row["stream"], arm, key, result[key], value)
    assert expected["standalone_bits"] == indexed + expected["directory_bits"] + expected["padding_bits"]
    assert indexed == decoded.accounting["indexed_bits"]
    modes = Counter(rec.mode for rec in decoded.records)
    assert result["mode_counts"] == dict(modes)
    assert result["mode_counts_by_family"] == {
        f: dict(Counter(rec.mode for rec, (label, _) in zip(decoded.records, stream) if label == f))
        for f in FAMILIES
    }
    group_counts = (modes["StreamKT24"], sum(modes[m] for m in FITTED),
                    modes["KT3"] + modes["CodedKT3"])
    assert [result[k] for k in GROUPS] == [*group_counts, 32-sum(group_counts)]
    assert len(decoded.records) == 32
    assert len(decoded.accounting["counting"]["slots"]) == group_counts[0]
    assert decoded.accounting["counting"]["total_visits"] == 225*group_counts[0]

    # Recover omitted levels from wire nominal_scales, and independently
    # derive truly incomplete levels by counting known blocks (4**scale).
    drops, ranks = [], Counter()
    for i, ((family, source), rec, ev) in enumerate(zip(stream, decoded.records, evaluated["patterns"])):
        if rec.grid is not None:
            assert rec.grid == source
        rank = ranks[family]
        ranks[family] += 1
        lost = [s for s in range(5) if s not in rec.nominal_scales]
        if lost:
            drops.append({"slot": i, "family": family, "family_index": rank, "mode": rec.mode,
                          "nominal_dropped_scales": lost,
                          "actually_incomplete_scales": [s for s in range(5) if ev["known_counts_by_scale"][s] < 4**s]})
    assert result["drops"] == drops
    assert sum(len(d["nominal_dropped_scales"]) for d in drops) == 160-result["scales_retained"]
    if arm == "full":
        assert not drops and result["scales_retained"] == result["actual_complete_scales"] == 160
    else:
        assert indexed <= 2560


def verify_stream(row, i):
    assert row["stream"] == i
    assert row["standard_seed"] == 3100000000+2*i
    assert row["walk_seed"] == 3100000001+2*i
    paths = iter(walks.walk_paths(row["walk_seed"]))
    stream = []
    for label, grid in gen.generate_stream(row["standard_seed"]):
        if label == "parity":
            stream.append((label, grid))
        else:
            stream.append(("jagged", walks.walk_blob(next(paths), 5)))
    assert next(paths, None) is None
    stream = tuple(stream)
    assert Counter(f for f, _ in stream) == {"parity": 16, "jagged": 16}
    assert row["slot_families"] == [f for f, _ in stream]
    assert r10.digest(stream) == row["source_sha256"] != r11.FIXTURE_SHA256
    for arm in ("full", "budget"):
        verify_record(row, arm, stream)

    full, budget = row["full"], row["budget"]
    bounds = row["search_min_score_attempts"]
    assert bounds[0] == 156 and len(bounds) in (1, 2)
    if len(bounds) == 2:
        assert 0 <= bounds[1] < 156
    frontier = sorted((int(k), c) for k, c in row["frontier"].items())
    assert [s for s, _ in frontier] == list(range(bounds[-1], 161))
    assert all(type(c) is int and c > 0 for _, c in frontier)
    assert [c for _, c in frontier] == sorted(c for _, c in frontier)
    assert frontier[-1] == (160, full["indexed_bits"])
    assert max(s for s, c in frontier if c <= 2560) == budget["scales_retained"]
    assert dict(frontier)[budget["scales_retained"]] == budget["indexed_bits"]
    if budget["scales_retained"] == 160:
        assert budget["indexed_bits"] == full["indexed_bits"]
        assert budget["serialized_hex"] == full["serialized_hex"]
    else:
        assert full["indexed_bits"] > 2560


def summarize(rows):
    # Recompute reported aggregate statistics independently of report code.
    def stats(values):
        return {"mean": mean(values), "median": median(values), "minimum": min(values),
                "maximum": max(values), "population_sd": pstdev(values), "sample_sd": stdev(values)}

    observed = {}
    for arm in ("full", "budget"):
        selections = [r[arm] for r in rows]
        for cost in ("indexed_bits", "standalone_bits"):
            observed[f"{arm}_{cost}"] = stats([s[cost] for s in selections])
        modes = Counter(m for s in selections for m in s["slot_modes"])
        families = {f: Counter(m for r in rows for m, label in zip(r[arm]["slot_modes"], r["slot_families"]) if label == f)
                    for f in FAMILIES}
        observed.setdefault("record_selection", {})[arm] = {
            "total_records": sum(modes.values()), "mode_counts": dict(modes),
            "mode_counts_by_family": {f: dict(v) for f, v in families.items()},
            "record_groups": {k: sum(s[k] for s in selections) for k in GROUPS},
            "streams_with_any": {k: sum(s[k] > 0 for s in selections) for k in GROUPS},
        }
    scores = [r["budget"]["scales_retained"] for r in rows]
    drops = [d for r in rows for d in r["budget"]["drops"]]
    observed.update(scales_retained=stats(scores),
                    retention_histogram={str(s): n for s, n in Counter(scores).items()},
                    full_retention_streams=scores.count(160),
                    full_retention_share=scores.count(160)/N,
                    expanded_search_streams=[r["stream"] for r in rows if len(r["search_min_score_attempts"]) == 2],
                    lost_scales={
                        "total": sum(160-s for s in scores),
                        "by_family_and_scale": {
                            f: [sum(d["family"] == f and s in d["nominal_dropped_scales"] for d in drops)
                                for s in range(5)] for f in FAMILIES},
                        "by_family_pattern_index": {
                            f: [sum(len(d["nominal_dropped_scales"]) for d in drops if d["family"] == f and d["family_index"] == i)
                                for i in range(16)] for f in FAMILIES},
                        "patterns_with_loss_by_family": dict(Counter(d["family"] for d in drops)),
                        "streams_with_loss": sum(s < 160 for s in scores),
                    })
    return observed


def verify_report(report=None, input_dir=None):
    if input_dir is not None:
        rows = [json.loads((input_dir / f"stream_{i:03d}.json").read_text()) for i in range(N)]
    else:
        data = json.loads(report.read_text())
        rows = data["streams"]
        assert data["base_commit"] == "2027e3d38a1ec8bd418ab8f772c6a2eb6e56c091"
        assert data["base_branch"] == "codex/fractal-round11-boundary-counting"
        assert data["audit_branch"] == "codex/fractal-round11-ensemble-audit"
        assert data["budget_bits"] == 2560 and data["stream_count"] == N
    assert len(rows) == N
    for i, row in enumerate(rows):
        verify_stream(row, i)
    digests = [r["source_sha256"] for r in rows]
    assert len(set(digests)) == N
    assert len({r[k] for r in rows for k in ("standard_seed", "walk_seed")}) == 2*N
    digest = r10.digest(digests)
    assert digest == "a1bcf160efa2441456cde9cc8f3f688cd5d0b28441b2eba38caf9c8bd9b97612"
    summary = summarize(rows)
    average = summary["scales_retained"]["mean"]
    verdict = "pass" if average >= 158 else "kill" if average < 154 else "intermediate"
    if input_dir is None:
        assert data["source_digest_list_sha256"] == digest
        assert data["summary"] == summary
        assert data["verdict"] == verdict
    print(f"PASS: {N} distinct independently regenerated sources, {2*N} byte envelopes decoded, evaluated, "
          f"and reframed; frontier consistency and aggregate metrics verified (verdict {verdict}, mean {average:.2f}/160).")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--report", type=Path, default=r11.REPORT_DIR / "fractal_round11_ensemble_audit.json")
    source.add_argument("--input-dir", type=Path)
    args = p.parse_args(argv)
    verify_report(args.report, args.input_dir)


if __name__ == "__main__":
    main()
