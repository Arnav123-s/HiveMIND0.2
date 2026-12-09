"""Round 8 records, exact recovery, and fixed-fixture allocation."""
from itertools import product
from random import Random

import pytest

from training.fractal import round2_sieve as repo
from training.fractal import round6_part_b as round6
from training.fractal import round7_codec as round7
from training.fractal import round7_part_b as b7
from training.fractal import round8
from training.fractal import round8_codec as codec


def _toggle(grid, positions):
    side = len(grid)
    selected = set(positions)
    return tuple(
        tuple(bit ^ int(i * side + j in selected) for j, bit in enumerate(row))
        for i, row in enumerate(grid)
    )


@pytest.mark.parametrize("side", [4, 8, 16, 32])
def test_real_bitstrings_charge_tags_and_address_only_exceptions(side):
    grid = repo.parity_grid(Random(13), side)
    assert codec.address_bits(side) == (side * side - 1).bit_length()
    width = codec.address_bits(side)
    pure = codec.encode_plaquette(grid)
    assert pure == "00" + round7.encode_plaquette(grid)
    assert codec.mode(pure) == "plaquette"
    assert codec.decode_plaquette(pure, side) == grid
    assert codec.decode_lossless(pure, side) == grid

    raw = codec.encode_raw(grid)
    assert raw == "11" + "".join(str(bit) for row in grid for bit in row)
    assert len(raw) == 2 + side * side
    assert codec.mode(raw) == "raw"
    assert codec.decode_raw(raw, side) == grid
    assert codec.decode_lossless(raw, side) == grid

    for positions in ((), (0,), (1, side * side - 1), tuple(range(side * side))):
        original = _toggle(grid, positions)
        # Independently construct gamma(count + 1), including count 0 and full grid.
        value = format(len(positions) + 1, "b")
        gamma = "0" * (len(value) - 1) + value
        addresses = "".join(format(p, f"0{width}b") for p in positions)
        expected = "01" + gamma + round7.encode_plaquette(grid) + addresses
        record = codec.encode_hybrid(original, positions)
        assert record == expected
        assert len(record) == 2 + len(gamma) + len(round7.encode_plaquette(grid)) + len(positions) * width
        assert codec.mode(record) == "hybrid"
        assert codec.decode_hybrid(record, side) == original
        assert codec.decode_lossless(record, side) == original


@pytest.mark.parametrize("side", [4, 8, 16])
def test_selection_deterministic_exact_and_no_worse_than_empty_flip_set(side):
    rng = Random(24)
    parity = repo.parity_grid(rng, side)
    # Interior point defect, opposite corners, adjacent defects, and arbitrary dense data.
    grids = (
        parity,
        _toggle(parity, (side + 1,)),
        _toggle(parity, (0, side * side - 1)),
        _toggle(parity, (side + 1, side + 2)),
        repo.random_grid(rng, side),
    )
    for grid in grids:
        flips = codec.select_flips(grid)
        assert flips == tuple(sorted(set(flips)))
        assert all(0 <= index < side * side for index in flips)
        assert codec.select_flips(grid) == flips
        chosen = codec.encode_hybrid(grid)
        assert chosen == codec.encode_hybrid(grid, flips)
        assert len(chosen) <= len(codec.encode_hybrid(grid, ()))
        assert codec.decode_hybrid(chosen, side) == grid
        assert codec.decode_lossless(codec.encode_plaquette(grid), side) == grid
        assert codec.decode_lossless(codec.encode_raw(grid), side) == grid


def test_selected_hybrid_improves_real_speckle():
    grid = repo.parity_grid(Random(15), 16)
    noisy = _toggle(grid, (17, 51, 102, 153, 204, 238))
    hybrid = codec.encode_hybrid(noisy)
    assert len(hybrid) < len(codec.encode_plaquette(noisy))
    assert codec.decode_hybrid(hybrid, 16) == noisy


@pytest.mark.parametrize("side,bits", [(4, 18), (8, 49), (16, 81), (32, 113)])
def test_fallback_count_record_has_exact_three_nominal_scales(side, bits):
    grid = tuple(tuple((i + j) % 2 for j in range(side)) for i in range(side))
    record = codec.encode_fallback(grid)
    assert record[:2] == "10"
    assert codec.mode(record) == "fallback"
    assert len(record) == codec.fallback_bits(side) == bits
    packed = codec.decode_fallback(record, side)
    assert packed == repo.FlatCountArray.from_grid(grid, side.bit_length() - 1 - 2)
    assert codec.verify_fallback(grid, record) == ((0, 1, 2), ())
    for scale in range(3):
        block = side >> scale
        for i in range(0, side, block):
            for j in range(0, side, block):
                assert repo.recover_query(packed, i, j, block)[0] == repo.direct_count(grid, i, j, block)
    if side > 4:
        assert repo.recover_query(packed, 0, 0, 1)[0] is None
    with pytest.raises(ValueError):
        codec.decode_lossless(record, side)
    if side >= 8:
        with pytest.raises(ValueError):
            codec.decode_fallback("10" + "1" * (bits - 2), side)
    # Extra levels can be proven from saturated counts but are not nominal points.
    empty = ((0,) * side,) * side
    assert codec.verify_fallback(empty, codec.encode_fallback(empty)) == (
        (0, 1, 2), tuple(range(3, side.bit_length()))
    )


def test_reject_malformed_and_wrong_mode_records():
    side = 16
    grid = ((0,) * side,) * side
    noisy = _toggle(grid, (3, 7))
    hybrid = codec.encode_hybrid(noisy, (3, 7))
    width = codec.address_bits(side)
    prefix, addresses = hybrid[:-2 * width], hybrid[-2 * width:]
    # Keep a valid header/base but change the address list to duplicate or reverse order.
    bad_records = (
        "",
        "01",
        "0100000000",  # unterminated gamma
        hybrid[:-1],  # fixed-length boundary payload now too short
        prefix + addresses[:width] * 2,
        prefix + addresses[width:] + addresses[:width],
        "0100000000100000001",  # count > 256 without a base
        hybrid + "notbinary",
        codec.encode_raw(grid),
    )
    for record in bad_records:
        with pytest.raises(ValueError):
            codec.decode_hybrid(record, side)
    for flips in ((2, 2), (-1,), (side * side,)):
        with pytest.raises(ValueError):
            codec.encode_hybrid(grid, flips)
    for record in ("00", "00" + "10" + "0" * 32, hybrid):
        with pytest.raises(ValueError):
            codec.decode_plaquette(record, side)
    for record in ("11", codec.encode_raw(grid) + "0", hybrid):
        with pytest.raises(ValueError):
            codec.decode_raw(record, side)
    with pytest.raises(ValueError):
        codec.decode_fallback(codec.encode_fallback(grid)[:-1], side)


def test_four_record_candidates_and_whole_budget_optimum():
    side = 8
    rng = Random(51)
    stream = (
        ("parity", repo.parity_grid(rng, side)),
        ("noisy_parity", _toggle(repo.parity_grid(rng, side), (9, 18, 45, 54))),
        ("dense", repo.random_grid(rng, side)),
    )
    choices = tuple(round8.candidate_options(grid) for _, grid in stream)
    names = ("plaquette", "hybrid", "fallback", "raw")
    for row, (_, grid) in zip(choices, stream):
        assert tuple(option.name for option in row) == names
        assert tuple(option.score for option in row) == (4, 4, 3, 4)
        for option in (row[0], row[1], row[3]):
            assert codec.decode_lossless(option.record, side) == grid
        assert codec.verify_fallback(grid, row[2].record)[0] == (0, 1, 2)

    feasible_minimum = sum(min(option.bits for option in row) for row in choices)
    with pytest.raises(ValueError):
        round6.allocate(choices, feasible_minimum - 1)
    for budget in range(feasible_minimum, feasible_minimum + 50, 5):
        feasible = []
        for ids in product(range(4), repeat=len(choices)):
            selected = [row[i] for row, i in zip(choices, ids)]
            bits = sum(option.bits for option in selected)
            score = sum(option.score for option in selected)
            if bits <= budget:
                feasible.append((-score, bits, ids))
        neg_score, bits, ids = min(feasible)
        assert round6.allocate(choices, budget) == tuple(
            row[i] for row, i in zip(choices, ids)
        )
        # Test the actual four-way measurement wrapper as well as inherited DP.
        result = round8.measure_stream(stream, size=side, budget=budget)
        assert result["total_bits"] == bits
        assert result["exact_pattern_scales"] == -neg_score
        assert tuple(row["option"] for row in result["allocation"]) == tuple(names[i] for i in ids)
        assert sum(row["bits"] for row in result["allocation"]) == bits


def test_seeded_streams_match_round7_generators_and_round2_regression():
    streams = round8.streams()
    standard = tuple(repo.generate_stream())
    assert tuple(streams["S3"]) == standard
    paths = iter(b7.walk_paths(b7.WALK_SEED))
    rng = Random(b7.FLIP_SEED)
    saw_noisy = saw_jagged = 0
    assert all(len(stream) == 32 for stream in streams.values())
    for (original_label, original), (s1_label, s1), (s2_label, s2) in zip(
        standard, streams["S1"], streams["S2"]
    ):
        if original_label == "parity":
            assert (s1_label, s1) == ("parity", original)
            permutation = rng.sample(range(256), 256)
            assert (s2_label, s2) == ("noisy_parity", _toggle(original, permutation[:13]))
            saw_noisy += 1
        else:
            assert (s2_label, s2) == ("clumped", original)
            assert s1 == b7.walk_blob(next(paths), 5)
            saw_jagged += 1
    assert (saw_noisy, saw_jagged) == (16, 16)

    result = round8.measure_stream(streams["S3"])
    assert result["total_pattern_scales"] == result["exact_pattern_scales"] == 160
    assert result["total_bits"] <= 2560
    assert len(result["allocation"]) == 32
    assert all(row["option"] != "fallback" for row in result["allocation"])
    assert sum(result["choices_by_type"].values()) == 32


def test_fixed_pass_lines_and_unfiltered_crossovers():
    result = round8.measure()
    assert result["round7_baselines"]["S1"] == {"score": 146, "bits": 2542, "fallback_patterns": 7}
    thresholds = {"S1": 156, "S2": 152, "S3": 160}
    for stream, measured in result["streams"].items():
        rows = measured["allocation"]
        assert len(rows) == measured["patterns"] == 32
        assert measured["pass_lines"]["score_at_least"] == thresholds[stream]
        assert measured["pass_lines"]["budget_at_most"] == 2560
        assert sum(r["bits"] for r in rows) == measured["total_bits"] <= 2560
        assert sum(r["score"] for r in rows) == measured["exact_pattern_scales"]
        assert measured["pass_checks"]["score"] == (measured["exact_pattern_scales"] >= thresholds[stream])
        assert measured["pass_checks"]["budget"]
        for row in rows:
            selected = row["candidates"][row["option"]]
            assert row["score"] == selected["score"]
            assert row["bits"] == selected["bits"]
            for name, candidate in row["candidates"].items():
                record = candidate["record"]
                assert candidate["bits"] == len(record)
                assert codec.mode(record) == name
                assert candidate["score"] == (3 if name == "fallback" else 5)
        assert measured["exactness"] == {
            "lossless_candidate_records": 96,
            "lossless_exact": 96,
            "fallback_candidates": 32,
            "fallback_exact_retained_counts": 32,
        }
        assert measured["pass"] == all(measured["pass_checks"].values())
        assert sum(measured["choices_by_type"].values()) == 32
        assert sum(row["score"] for row in measured["totals_by_type"].values()) == measured["exact_pattern_scales"]
        assert sum(row["bits"] for row in measured["totals_by_type"].values()) == measured["total_bits"]

    s2 = result["streams"]["S2"]
    qualifying = sum(
        row["family"] == "noisy_parity" and row["option"] in ("plaquette", "hybrid") and row["score"] == 5
        for row in s2["allocation"]
    )
    assert s2["noisy_patterns"] == 16
    assert qualifying == s2["noisy_plaquette_or_hybrid_all_scales"]
    assert s2["pass_lines"]["noisy_plaquette_or_hybrid_all_scales_at_least"] == 14
    assert s2["pass_checks"]["noisy_plaquette_or_hybrid_all_scales"] == (qualifying >= 14)
    assert result["all_fixed_lines_pass"] == all(stream["pass"] for stream in result["streams"].values())

    cross = result["crossover"]
    assert cross["B1_count"] == cross["B2_count"] == 96
    assert cross["observation_count"] == len(cross["observations"]) == 192
    groups = cross["observations_by_D"]
    assert sum(r["patterns"] for r in groups) == 192
    assert [r["D_ones"] for r in groups] == sorted({r["D_ones"] for r in groups})
    for group in groups:
        observations = [r for r in cross["observations"] if r["D_ones"] == group["D_ones"]]
        assert len(observations) == group["patterns"]
        for mode in ("plaquette", "hybrid", "fallback"):
            bits = [r[f"{mode}_bits"] for r in observations]
            assert group[mode]["min"] == min(bits)
            assert group[mode]["max"] == max(bits)
        for left, right in (("plaquette", "hybrid"), ("plaquette", "fallback"), ("hybrid", "fallback")):
            pairs = [(r[f"{left}_bits"], r[f"{right}_bits"]) for r in observations]
            assert group[f"{left}_vs_{right}"] == {
                "left_cheaper": sum(a < b for a, b in pairs),
                "tie": sum(a == b for a, b in pairs),
                "right_cheaper": sum(a > b for a, b in pairs),
            }


def test_mismatch_in_any_lossless_candidate_raises_even_if_fallback_wins(monkeypatch):
    grid = repo.random_grid(Random(989), 16)
    round8._candidate_data.cache_clear()
    assert round8.measure_stream([("dense", grid)], budget=81)["allocation"][0]["option"] == "fallback"
    round8._candidate_data.cache_clear()
    original = codec.decode_lossless

    def wrong_hybrid_only(record, size):
        decoded = original(record, size)
        if codec.mode(record) == "hybrid":
            return _toggle(decoded, (0,))
        return decoded

    with monkeypatch.context() as mp:
        mp.setattr(codec, "decode_lossless", wrong_hybrid_only)
        with pytest.raises(AssertionError, match="failed exact reconstruction"):
            round8.measure_stream([("dense", grid)], budget=81)
    round8._candidate_data.cache_clear()


def test_reproducibility_mismatch_stops_report_generation(monkeypatch, tmp_path):
    runs = iter([({"x": 1}, 0.1), ({"x": 2}, 0.2)])
    monkeypatch.setattr(round8, "fresh_measurement", lambda: next(runs))
    with pytest.raises(RuntimeError, match="Non-runtime results differ"):
        round8.main(["--output-dir", str(tmp_path)])
    assert not list(tmp_path.iterdir())
