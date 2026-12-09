"""Codec, allocation and fixture-level Part B verification."""
from itertools import product
from random import Random

import pytest

from training.fractal import round2_sieve as repo
from training.fractal import round6_part_b as b


def test_bijection_on_all_transform_basis_vectors_and_random_grids():
    # Both directions of the 256-bit linear transform, including every
    # boundary and interior coordinate independently.
    for index in range(256):
        boundary = tuple(int(i == index) for i in range(31))
        ones = () if index < 31 else (index - 31,)
        grid = b.reconstruct(boundary, ones)
        assert b.transform(grid) == (boundary, ones)
        assert b.decode_plaquette(b.encode_plaquette(grid)) == grid

    rng = Random(42)
    for _ in range(32):
        grid = repo.random_grid(rng)
        assert b.reconstruct(*b.transform(grid)) == grid
        assert b.decode_plaquette(b.encode_plaquette(grid)) == grid


def test_exact_31_boundary_order_and_row_major_plaquette_positions():
    grid = tuple(tuple(int((i, j) == (0, 0)) for j in range(16)) for i in range(16))
    boundary, ones = b.transform(grid)
    assert boundary == tuple(int(i in (0, 1, 16)) for i in range(31))
    assert ones == (0,)

    corner = tuple(tuple(int((i, j) == (15, 15)) for j in range(16)) for i in range(16))
    assert b.transform(corner) == ((0,) * 31, (224,))


def test_modes_and_minimum_rice_cost_charge_every_bit():
    zeros = ((0,) * 16,) * 16
    assert b.encode_plaquette(zeros) == "10" + "0" * 31
    assert len(b.encode_plaquette(repo.parity_grid(Random(4)))) == 33
    for flag in (0, 1):
        boundary = (flag,) + (0,) * 30
        ones = (1, 4, 10, 100, 224)
        grid = b.reconstruct(boundary, ones)
        record = b.encode_plaquette(grid)
        expected_costs = [sum((v >> k) + 1 + k for v in b.gaps(ones)) for k in range(8)]
        selected_k = int(record[3 + flag * 31:6 + flag * 31], 2)
        assert record[:3] == "11" + str(flag)
        assert selected_k == expected_costs.index(min(expected_costs))
        assert len(record) == 6 + flag * 31 + min(expected_costs)
        assert b.decode_plaquette(record) == grid


def test_rice_framing_and_invalid_records():
    ones = (0, 1, 4, 12, 224)
    assert b.rice_encode((0, 1, 2), 0) == "010110"
    for k in range(8):
        payload = b.rice_encode(b.gaps(ones), k)
        assert len(payload) == b.rice_cost(b.gaps(ones), k)
        assert b.rice_decode_positions(payload, k) == ones
    for invalid in (
        "", "0", "10", "10" + "0" * 32, "110000",
        "1100001",  # unary quotient without its zero terminator
        "1101110",  # missing 7-bit remainder
        "111" + "0" * 31 + "0000",  # noncanonical flag/payload
        "110111" + "1" + "0" + "1111111",  # position 255
    ):
        with pytest.raises(ValueError):
            b.decode_plaquette(invalid)
    with pytest.raises(ValueError):
        b.reconstruct((0,) * 31, (10, 10))
    with pytest.raises(ValueError):
        b.reconstruct((0,) * 31, (225,))


def test_prefix_and_fallback_charges_and_guaranteed_counts():
    grid = repo.random_grid(Random(17))
    assert [b.fallback_bits(s) for s in (0, 1, 2)] == [10, 29, 81]
    for scale in range(3):
        record = b.encode_fallback(grid, scale)
        assert record.startswith("0")
        assert len(record) == b.fallback_bits(scale)
        decoded_scale, state = b.decode_fallback(record)
        assert decoded_scale == scale
        assert state == repo.FlatCountArray.from_grid(grid, 4 - scale)
        nominal, extra = b._verify_fallback(grid, record)
        assert nominal == tuple(range(scale + 1))
        assert extra == ()
    # Saturation may prove complete finer scales; account separately from
    # the literal fallback points, never count partial matches.
    empty = ((0,) * 16,) * 16
    assert b._verify_fallback(empty, b.encode_fallback(empty, 0)) == ((0,), (1, 2, 3, 4))


def test_dp_matches_exhaustive_small_allocations():
    def option(name, bits, score):
        return b.Option(name, "0" * bits, tuple(range(score)))

    choices = (
        (option("a1", 7, 5), option("a2", 4, 3), option("a3", 2, 1)),
        (option("b1", 3, 3), option("b2", 2, 1), option("b3", 6, 5)),
        (option("c1", 5, 4), option("c2", 2, 2)),
    )
    with pytest.raises(ValueError):
        b.allocate(choices, 5)
    for budget in range(6, 22):
        combinations = [
            ids for ids in product(*(range(len(row)) for row in choices))
            if sum(choices[i][j].bits for i, j in enumerate(ids)) <= budget
        ]
        expected = min(combinations, key=lambda ids: (
            -sum(choices[i][j].score for i, j in enumerate(ids)),
            sum(choices[i][j].bits for i, j in enumerate(ids)), ids,
        ))
        assert b.allocate(choices, budget) == tuple(choices[i][j] for i, j in enumerate(expected))


def test_overlay_is_seeded_parity_xor_solid_rectangle_and_same_clumps():
    standard = repo.generate_stream()
    overlays, rectangles = b.overlay_stream(standard)
    assert (overlays, rectangles) == b.overlay_stream(standard)
    assert len(rectangles) == 16
    for index, ((label, grid), (new_label, changed)) in enumerate(zip(standard, overlays)):
        if label == "clumped":
            assert (new_label, changed) == (label, grid)
            assert index not in rectangles
        else:
            rect = rectangles[index]
            assert new_label == "overlay"
            assert rect["area"] == (rect["row_stop"] - rect["row_start"]) * (rect["col_stop"] - rect["col_start"])
            assert 20 <= rect["area"] <= 80
            base = tuple(
                tuple(changed[i][j] ^ int(
                    rect["row_start"] <= i < rect["row_stop"] and rect["col_start"] <= j < rect["col_stop"]
                ) for j in range(16)) for i in range(16)
            )
            assert repo.independent_parity(base)


def test_measured_fixed_lines_and_reproducibility():
    result = b.run_part_b()
    assert result == b.run_part_b()
    assert result["verdict"] == "STRONG PASS"
    for stream, bits in (("standard", 1484), ("overlay", 1898)):
        measured = result[stream]
        assert measured["round_trip_exact"] == measured["round_trip_candidates"] == 32
        assert measured["mean_D_clumped"] == 85 / 16
        assert measured["exact_pattern_scales"] == measured["total_pattern_scales"] == 160
        assert measured["clumped_exact_pattern_scales"] == 80
        assert measured["total_bits"] == bits
        assert sum(p["bits"] for p in measured["allocation"]) == bits <= 2560
        assert all(p["exact_scales"] == [0, 1, 2, 3, 4] for p in measured["allocation"])
        assert all(not c["repo_extra_complete_scales"]
                   for p in measured["allocation"] for c in p["fallback_candidates"])
    assert result["pass_lines"] == {
        "standard_at_least_148": True, "mean_D_at_most_28": True, "overlay_at_least_140": True,
        "standard_at_most_138": False, "mean_D_at_least_40": False,
    }
