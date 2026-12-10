"""Independent wire and history checks for the single-context round-11 control."""
from fractions import Fraction
from math import log2
from random import Random

import pytest

from training.fractal import round7_codec, round9, round10, round10_codec
from training.fractal import round11, round11_allocate as alloc
from training.fractal import round11_codec as codec, round11_stream as stream


def _boundary(grid):
    n = len(grid)
    return (grid[0][0],) + tuple(grid[0][j-1] ^ grid[0][j] for j in range(1, n)) + tuple(
        grid[i-1][0] ^ grid[i][0] for i in range(1, n)
    )


def _defects(grid):
    n = len(grid)
    return tuple(grid[i][j] ^ grid[i-1][j] ^ grid[i][j-1] ^ grid[i-1][j-1]
                 for i in range(1, n) for j in range(1, n))


def _cell(low, high):
    """Earliest shortest contained dyadic cell, independent Fraction search."""
    length = 0
    while True:
        scale = 1 << length
        k = -(-low.numerator * scale // low.denominator)
        if Fraction(k+1, scale) <= high:
            return format(k, f"0{length}b") if length else ""
        length += 1


def _reference(grid, mode, choice, pair=None, table=None):
    """Build a reference joint interval without calling the codec's symbol/interval code."""
    low, high = Fraction(0), Fraction(1)

    def append(bit, probability_zero):
        nonlocal low, high
        split = low + (high-low)*probability_zero
        if bit:
            low = split
        else:
            high = split

    prefix = codec.TAGS[mode]
    if mode == "StreamKT24":
        prefix += codec.ESCAPES[choice]
    boundary = _boundary(grid)
    if choice == "coded":
        for line in (boundary[:len(grid)], boundary[len(grid):]):
            previous = None
            visits = [[0, 0], [0, 0]]
            for bit in line:
                if previous is None:
                    append(bit, Fraction(1, 2))
                else:
                    vz, vo = visits[previous]
                    append(bit, Fraction(2*vz+1, 2*(vz+vo)+2))
                    visits[previous][bit] += 1
                previous = bit
        boundary_bits = len(_cell(low, high))
    elif choice == "raw":
        prefix += "".join(map(str, boundary))
        boundary_bits = len(boundary)
    else:
        assert not any(boundary)
        boundary_bits = 0

    if table is None:
        pair = [1, 1] if pair is None else pair[:]
    for bit in _defects(grid):
        if table is None:
            append(bit, Fraction(pair[0], sum(pair)))
            pair[bit] += 2
        else:
            append(bit, Fraction(63-2*table[0], 64))
    return prefix+_cell(low, high), boundary_bits, pair


@pytest.mark.parametrize("zero_boundary", (False, True))
def test_single_rate_shortest_cell_matches_independent_fraction_reference(zero_boundary):
    rng = Random(99)
    if zero_boundary:
        grid = round7_codec.reconstruct((0,)*15, (1, 8, 12, 35, 44), 8)
    else:
        grid = tuple(tuple(rng.randrange(2) for _ in range(8)) for _ in range(8))
    for mode in codec.MODES:
        counting = mode == "StreamKT24"
        table = tuple(range(codec.CONTEXTS[mode])) if mode in codec.TABLE_MODE else None
        choices = ("coded", "zero" if zero_boundary else "raw") if counting else ("coded",)
        for choice in choices:
            prior = [[3, 7]] + [[3+2*i, 5+2*i] for i in range(23)] if counting else None
            encoder = None if prior is None else [p[:] for p in prior]
            decoder = None if prior is None else [p[:] for p in prior]
            expected, boundary_bits, pair = _reference(
                grid, mode, choice, None if prior is None else prior[0], table
            )
            actual = codec.encode(grid, mode, table, encoder, choice, force_single=True)
            assert actual == expected
            assert codec.decode(actual, table, decoder, size=8, force_single=True) == grid
            ledger = codec.ledger(actual, grid, table, prior, force_single=True)
            assert ledger["boundary_bits"] == boundary_bits
            assert ledger["mode_tag_bits"] == len(codec.TAGS[mode])
            assert ledger["boundary_flag_bits"] == (len(codec.ESCAPES[choice]) if counting else 0)
            assert ledger["total_bits"] == len(actual) == sum(v for k, v in ledger.items() if k != "total_bits")
            # Both experimental codecs leave the actual boundary payload/flags intact.
            contextual = codec.encode(grid, mode, table, None if prior is None else [p[:] for p in prior], choice)
            contextual_ledger = codec.ledger(contextual, grid, table, prior)
            for field in ("mode_tag_bits", "boundary_flag_bits", "boundary_bits"):
                assert contextual_ledger[field] == ledger[field]
            if counting:
                assert encoder == decoder == [pair]+prior[1:]
                # Unvisited contexts have no influence even when their odds change.
                unrelated = [prior[0][:]] + [[99, 1] for _ in range(23)]
                assert codec.encode(grid, mode, table, unrelated, choice, force_single=True) == actual
            if table is not None:
                # Same first rate, arbitrary other fitted entries => same wire.
                changed = (table[0],) + (31,)*(len(table)-1)
                assert codec.encode(grid, mode, changed, force_single=True) == actual


def test_single_rate_stream_persists_only_on_selected_counting_records():
    fixture = round9.streams()["S1"]
    jagged = [g for family, g in fixture if family == "jagged"]
    parity = next(g for family, g in fixture if family == "parity")
    # Interpose a parity record, old contextual record, and boundary-coded fit.
    g0, g1, g2, g3 = jagged[:4]
    weights = codec.fresh_weights()
    first = codec.best_counting_record(g0, weights, force_single=True)
    state_after_first = [p[:] for p in weights]
    flat = round9_codec_option(parity, "plaquette")
    local = round10_codec.encode(g1, "KT3", force_single=True)
    table = (5,) + (15,)*23
    frozen = codec.encode(g2, "CodedFrozen24", table, force_single=True)
    assert weights == state_after_first
    second = codec.best_counting_record(g3, weights, force_single=True)
    assert second != codec.best_counting_record(g3, codec.fresh_weights(), force_single=True)
    records = [first, flat, local, frozen, second]
    data = stream.encode_stream(records, {"Frozen24": table, "Frozen3": (0,)*3})
    decoded = stream.decode_stream(data, count=len(records), force_single=True)
    assert tuple(r.grid for r in decoded.records) == (g0, parity, g1, g2, g3)
    assert decoded.tables == {"Frozen24": table}
    counts = decoded.accounting["counting"]
    assert counts["slots"] == [0, 4]
    defects = _defects(g0) + _defects(g3)
    zeros_ones = [defects.count(0), defects.count(1)]
    assert counts["counts_zero_one"] == [zeros_ones] + [[0, 0]]*23
    assert counts["visited_contexts"] == 1
    assert counts["total_visits"] == 450
    assert weights == [[2*n+1 for n in zeros_ones]] + [[1, 1]]*23
    acc = decoded.accounting
    assert acc["indexed_bits"] == sum(map(len, records)) + 120
    assert acc["table_bits"] == 120
    assert acc["physical_bits"] == acc["indexed_bits"] + 8*len(records) + acc["byte_padding_bits"] == 8*len(data)
    assert stream.encode_stream([r.record for r in decoded.records], decoded.tables) == data
    with pytest.raises(ValueError):
        stream.decode_stream(data+b"\0", count=len(records), force_single=True)


def round9_codec_option(grid, name):
    return next(o.record for o in round9.candidate_options(grid) if o.name == name)


def test_every_single_rate_history_candidate_is_cheapest_actual_escape():
    fixture = round9.streams()["S1"][:6]
    counting = alloc.counting_candidates(fixture, force_single=True)
    prior_pairs = [[1, 1]]
    for i, (label, grid) in enumerate(fixture):
        if label != "jagged":
            assert not counting[i]
            continue
        advanced = []
        for history, pair in enumerate(prior_pairs):
            choices = ("coded", "raw" if any(_boundary(grid)) else "zero")
            reference = [_reference(grid, "StreamKT24", choice, pair) for choice in choices]
            expected, _, final = min(reference, key=lambda part: (len(part[0]), part[0]))
            if stream.MIN_RECORD_BITS <= len(expected) <= stream.MAX_RECORD_BITS:
                actual = counting[i][history]
                assert actual.name == "StreamKT24" and actual.score == 5
                assert actual.record == expected
                decoder = [pair[:]] + [[1, 1] for _ in range(23)]
                assert codec.decode(actual.record, weights=decoder, force_single=True) == grid
                assert decoder == [final] + [[1, 1]]*23
            else:
                assert history not in counting[i]
            # Even an unreachable history can be enumerated by the candidate generator.
            advanced.append(final)
        prior_pairs += advanced


def test_single_rate_fitted_tables_keep_width_and_refit_rate():
    # Independent single-rate likelihood fit over known pooled plaquette D.
    fixture = round9.streams()["S1"][:6]
    grids = tuple(grid for _, grid in fixture)
    populations = {"all": tuple(range(len(grids))),
                   "jagged": tuple(i for i, (family, _) in enumerate(fixture) if family == "jagged")}
    actual = round10.fit_tables(grids, populations, force_single=True)
    for mode, width in (("Frozen3", 3), ("Frozen24", 24)):
        for variant in actual[mode]:
            defects = tuple(d for i in variant["indices"] for d in _defects(grids[i]))
            n0, n1 = defects.count(0), defects.count(1)
            q = min(range(32), key=lambda x: (-n0*log2((63-2*x)/64)-n1*log2((2*x+1)/64), x))
            assert variant["counts"] == ((n0, n1),) + ((0, 0),)*(width-1)
            assert variant["table"] == (q,) + (15,)*(width-1)
            assert len(variant["table"])*5 == 5*width


def test_single_rate_menu_preserves_legacy_and_reprices_all_contextual_candidates():
    fixture = round9.streams()["S1"]
    scenarios = list(round11.menus(fixture, force_single=True))
    assert len(scenarios) == 9
    for _, tables, original, augmented in scenarios:
        assert len(tables["Frozen3"]) == 3 and len(tables["Frozen24"]) == 24
        for i, (family, grid) in enumerate(fixture):
            legacy = tuple(round9.candidate_options(grid))
            assert original[i][:len(legacy)] == augmented[i][:len(legacy)] == legacy
            assert [o.name for o in original[i][len(legacy):]] == ["KT3", "Frozen3", "Frozen24"]
            for option in original[i][len(legacy):]:
                expected = round10_codec.encode(grid, option.name, tables.get(option.name), force_single=True)
                assert option.record == expected
            variants = []
            if family == "jagged":
                for mode in ("CodedKT3", "CodedFrozen3", "CodedFrozen24"):
                    expected, _, _ = _reference(grid, mode, "coded", table=tables.get(codec.TABLE_MODE.get(mode)))
                    if len(expected) <= stream.MAX_RECORD_BITS:
                        variants.append((mode, expected))
            assert [(o.name, o.record) for o in augmented[i][len(original[i]):]] == variants


def test_committed_charged_interior_gain_replays_both_configurations():
    import hashlib
    import json
    from collections import Counter
    from pathlib import Path

    from training.fractal import round11_interior_gain as experiment
    from training.fractal.round6_part_b import Option

    path = Path(__file__).resolve().parents[1] / "training/reports/fractal_round11_interior_gain.json"
    measured = json.loads(path.read_text())
    fixture = round9.streams()["S1"]
    assert round10.digest(fixture) == round11.FIXTURE_SHA256 == measured["fixture_sha256"]
    assert measured["A_measurement_sha256"] == experiment.PINNED_MEASUREMENT_SHA256
    assert measured["budget_bits"] == round11.BUDGET
    for arm, selections in measured["configurations"].items():
        for selection, result in selections.items():
            control = arm == "B"
            acc = result["accounting"]
            data = bytes.fromhex(acc["hex"])
            assert hashlib.sha256(data).hexdigest() == acc["sha256"]
            decoded = stream.decode_stream(data, force_single=control)
            assert decoded.accounting == acc
            assert {name: list(q) for name, q in decoded.tables.items()} == result["tables"]
            assert stream.encode_stream([r.record for r in decoded.records], decoded.tables) == data
            actual = stream.evaluate(decoded, fixture)
            assert all(actual[key] == result[key] for key in actual)
            assert result["reconstruction_errors"] == 0
            assert sum(r.grid is not None for r in decoded.records) == result["exact_grids"]
            if selection == "full":
                assert actual["exact_pattern_scales"] == round11.FULL
                assert result["exact_grids"] == len(fixture)
                assert all(p["known_counts_by_scale"] == [1, 4, 16, 64, 256] for p in actual["patterns"])
            else:
                assert acc["indexed_bits"] <= round11.BUDGET

            # Independently assemble the per-record fields from decoded data
            # (not the selected menu, fitter inputs, or source grid).
            weights = codec.fresh_weights()
            selected = []
            visits = [[0, 0] for _ in weights]
            field_totals = Counter()
            for i, (record, row) in enumerate(zip(decoded.records, result["record_fields"])):
                if record.mode == "StreamKT24":
                    selected.append(i)
                    for context, d in round10_codec.context_symbols(record.grid, 24, force_single=control):
                        visits[context][d] += 1
                if record.record.startswith("00001"):
                    params = {"table": decoded.tables.get(stream.table_mode(record.mode))}
                    persistent = record.mode == "StreamKT24"
                    ledger = codec.ledger(record.record, record.grid, weights=weights if persistent else None,
                                          force_single=control, **params)
                    ledger.pop("total_bits")
                    choice = codec.boundary_mode(record.record)
                    if control:
                        expected, _, pair = _reference(
                            record.grid, record.mode, choice,
                            pair=weights[0] if persistent else None, **params
                        )
                        assert expected == record.record
                        if persistent:
                            assert pair is not None
                    if persistent:
                        assert codec.encode(record.grid, record.mode, weights=weights,
                                            boundary_mode=choice, force_single=control) == record.record
                        if control:
                            assert pair == weights[0]
                else:
                    option = Option(record.mode, record.record, record.nominal_scales)
                    ledger = round10.record_ledger(option, record.grid)
                assert row["slot"] == i
                assert row["record_bits"] == record.bits
                assert row["mode"] == record.mode
                assert row["fields"] == ledger and sum(ledger.values()) == record.bits
                field_totals.update(ledger)
            assert visits == [[(w-1)//2 for w in pair] for pair in weights]
            assert visits == acc["counting"]["counts_zero_one"]
            assert selected == acc["counting"]["slots"]
            assert sum(map(sum, visits)) == 225*len(selected)
            if control:
                assert not any(map(sum, visits[1:]))
            split = result["charged_split"]
            assert experiment.charged_split(result) == split
            assert field_totals["boundary_bits"] == split["boundary_bits"]
            assert field_totals["arithmetic_bits"] == split["interior_arithmetic_bits"]
            assert sum(field_totals[k] for k in ("mode_tag_bits", "base_prefix_bits", "boundary_flag_bits", "defect_selector_bits")) == split["flags_tags_bits"]
            assert sum(field_totals.values()) == acc["record_bits"]
            assert sum(split[k] for k in (
                "boundary_bits", "interior_arithmetic_bits", "tables_bits", "flags_tags_bits",
                "other_legacy_bits"
            )) == acc["indexed_bits"]
            assert acc["indexed_bits"] + split["directory_bits"] + split["padding_bits"] == 8*len(data)

    a, b = measured["configurations"]["A"], measured["configurations"]["B"]
    assert a["full"]["accounting"]["sha256"] == experiment.PINNED_WIRE_SHA256
    assert a["full"]["accounting"] == a["budget"]["accounting"]
    assert a["full"]["accounting"]["indexed_bits"] == 2528
    assert b["full"]["accounting"]["indexed_bits"] == 3307
    assert a["budget"]["exact_pattern_scales"] == 160
    assert b["budget"]["exact_pattern_scales"] == 147
    assert b["budget"]["accounting"]["indexed_bits"] == 2548
    assert b["budget"]["exact_pattern_scales"] == max(
        row["budget_score"] for row in measured["B_scenarios"] if row["budget_score"] is not None
    )
    assert b["full"]["accounting"]["indexed_bits"] == min(row["full_bits"] for row in measured["B_scenarios"])
    assert measured["A_minus_B_full_retention_bits"] == -779
    assert measured["bits_saved_by_context"] == 779
    for field, delta in measured["A_minus_B_full_retention_split"].items():
        assert a["full"]["charged_split"][field] - b["full"]["charged_split"][field] == delta
