"""Size-generalized codec correctness and unchanged round-6 charging."""
from itertools import product
from random import Random

import pytest

from training.fractal import round2_sieve as repo
from training.fractal import round6_part_b as round6
from training.fractal import round7_codec as codec


@pytest.mark.parametrize("size", [16, 32, 64])
def test_transform_boundary_order_and_index_extent(size):
    for i0, j0, expected_boundary, expected_ones in (
        (0, 0, (0, 1, size), (0,)),
        (size - 1, size - 1, (), ((size - 1) ** 2 - 1,)),
    ):
        grid = tuple(
            tuple(int((i, j) == (i0, j0)) for j in range(size))
            for i in range(size)
        )
        record, boundary, ones = codec.verified_plaquette(grid)
        assert len(boundary) == 2 * size - 1
        assert tuple(i for i, b in enumerate(boundary) if b) == expected_boundary
        assert ones == expected_ones
        assert codec.reconstruct(boundary, ones, size) == grid
        assert codec.decode_plaquette(record, size) == grid


@pytest.mark.parametrize("size", [16, 32, 64])
def test_parity_and_dense_random_grid_round_trip(size):
    rng = Random(42)
    for _ in range(4):
        parity = repo.parity_grid(rng, size)
        record, boundary, ones = codec.verified_plaquette(parity)
        assert not ones
        assert record == "10" + "".join(map(str, boundary))
        assert len(record) == 2 * size + 1
        dense = repo.random_grid(rng, size)
        record, boundary, ones = codec.verified_plaquette(dense)
        # Independent direct calculation, with row indices crossing D rows.
        expected = tuple(
            (i - 1) * (size - 1) + j - 1
            for i in range(1, size)
            for j in range(1, size)
            if sum(dense[a][b] for a in (i - 1, i) for b in (j - 1, j)) % 2
        )
        assert ones == expected
        assert codec.decode_plaquette(record, size) == dense


@pytest.mark.parametrize("size", [16, 32, 64])
def test_rice_cost_uses_same_three_bit_parameter_and_external_frame(size):
    last = (size - 1) ** 2 - 1
    positions = (0, 1, size - 1, size + 1, last)
    for k in range(8):
        payload = codec.rice_encode(codec.gaps(positions), k)
        assert codec.rice_decode_positions(payload, k, size) == positions
        assert len(payload) == codec.rice_cost(codec.gaps(positions), k)
    costs = [codec.rice_cost(codec.gaps(positions), k) for k in range(8)]
    for flag in (0, 1):
        boundary = (flag,) + (0,) * (2 * size - 2)
        grid = codec.reconstruct(boundary, positions, size)
        assert codec.transform(grid) == (boundary, positions)
        record = codec.encode_plaquette(grid)
        offset = 3 + flag * (2 * size - 1)
        assert record[:3] == "11" + str(flag)
        assert int(record[offset:offset + 3], 2) == costs.index(min(costs))
        assert len(record) == 6 + flag * (2 * size - 1) + min(costs)


@pytest.mark.parametrize("size", [16, 32, 64])
def test_bad_plaquette_records_are_rejected(size):
    boundary_bits = 2 * size - 1
    for invalid in (
        "", "0", "10", "10" + "0" * (boundary_bits + 1), "110000",
        "1100001",         # unary quotient without zero terminator
        "1101110",         # missing 7-bit remainder
        "111" + "0" * boundary_bits + "0000",  # noncanonical boundary flag
        "110000" + "1" * ((size - 1) ** 2) + "0",  # beyond D interior
    ):
        with pytest.raises(ValueError):
            codec.decode_plaquette(invalid, size)
    for bad_positions in ((0, 0), ((size - 1) ** 2,), (1, 0), (-1,)):
        with pytest.raises(ValueError):
            codec.reconstruct((0,) * boundary_bits, bad_positions, size)


@pytest.mark.parametrize("size,costs", [
    (16, [10, 29, 81]),
    (32, [12, 37, 113]),
    (64, [14, 45, 145]),
])
def test_complete_fallback_charges_and_exactness(size, costs):
    grid = repo.random_grid(Random(19), size)
    zeros = ((0,) * size,) * size
    scales = tuple(range(size.bit_length()))
    for scale, expected_bits in enumerate(costs):
        assert codec.fallback_bits(size, scale) == expected_bits
        record = codec.encode_fallback(grid, scale)
        assert record.startswith("0")
        assert len(record) == expected_bits
        decoded_scale, state = codec.decode_fallback(record, size)
        assert decoded_scale == scale
        assert state == repo.FlatCountArray.from_grid(grid, size.bit_length() - 1 - scale)
        assert codec.verify_fallback(grid, record) == (scales[:scale + 1], ())
        assert codec.verify_fallback(zeros, codec.encode_fallback(zeros, scale)) == (
            scales[:scale + 1], scales[scale + 1:]
        )
        # Do not fabricate a fine value from an unsaturated parent sum.
        assert repo.recover_query(state, 0, 0, 1)[0] is None
        with pytest.raises(ValueError):
            codec.decode_fallback("0" + "1" * (expected_bits - 1), size)


def test_round6_records_and_allocation_match_at_16():
    standard = repo.generate_stream()
    overlays, _ = round6.overlay_stream(standard)
    for stream in (standard, overlays):
        for _, grid in stream:
            assert codec.transform(grid) == round6.transform(grid)
            record = codec.encode_plaquette(grid)
            assert record == round6.encode_plaquette(grid)
            assert codec.decode_plaquette(record, 16) == round6.decode_plaquette(record)
            for scale in range(3):
                assert codec.encode_fallback(grid, scale) == round6.encode_fallback(grid, scale)
    measured = codec.measure_stream(standard, 16, 2560)
    expected = round6._measure(standard, repo.STREAM_SEED)
    for key, value in expected.items():
        if key == "allocation":
            assert [{k: row[k] for k in old} for row, old in zip(measured[key], value)] == value
            assert len(measured[key]) == len(value)
        elif key != "seed":
            assert measured[key] == value
    assert measured["total_bits"] == 1484
    assert measured["exact_pattern_scales"] == 160
    assert measured["round_trip_exact"] == 32


def test_measurement_whole_budget_optimum_and_nominal_scores():
    rng = Random(7)
    stream = [
        ("parity", repo.parity_grid(rng, 32)),
        ("clumped", repo.clumped_grid(rng, 32)),
        ("jagged", repo.random_grid(rng, 32)),
    ]
    for budget in (36, 250, 600):
        measured = codec.measure_stream(stream, 32, budget)
        rows = measured["allocation"]
        candidates = [
            [row["plaquette_candidate"], *row["fallback_candidates"]] for row in rows
        ]
        combos = product(*[range(len(row)) for row in candidates])
        feasible = []
        for ids in combos:
            selected = [candidates[i][j] for i, j in enumerate(ids)]
            bits = sum(c["bits"] for c in selected)
            score = sum(len(c["scored_complete_scales"]) for c in selected)
            if bits <= budget:
                feasible.append((-score, bits, ids))
        neg_score, bits, ids = min(feasible)
        assert measured["exact_pattern_scales"] == -neg_score
        assert measured["total_bits"] == bits
        assert measured["round_trip_exact"] == measured["round_trip_candidates"] == 3
        assert [r["option"] for r in rows] == [candidates[i][j]["option"] for i, j in enumerate(ids)]


def test_any_inexact_candidate_is_a_build_failure(monkeypatch):
    grid = repo.parity_grid(Random(19), 16)
    # Budget permitting only the low-resolution fallback must not hide a bad
    # plaquette decoder. A corruption is a build failure, not a lost score.
    monkeypatch.setattr(codec, "decode_plaquette", lambda r, size: ((0,) * size,) * size)
    with pytest.raises(AssertionError, match="failed exact reconstruction"):
        codec.measure_stream([("parity", grid)], 16, 10)
    with pytest.raises(AssertionError, match="incorrect recovered flat count"):
        codec.verify_fallback(grid, codec.encode_fallback(((0,) * 16,) * 16, 0))
