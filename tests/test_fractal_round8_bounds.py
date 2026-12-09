"""Independent checks for the proof-only all-flip-set cost relaxation."""
from itertools import product
from random import Random

import pytest

from training.fractal import round2_sieve as repo
from training.fractal import round7_codec as old
from training.fractal import round8
from training.fractal import round8_bounds as bounds
from training.fractal import round8_codec as codec


def test_incidence_and_bounds_cover_every_exception_subset_at_side_four():
    # The complete search (2**16 exception sets) is tractable at side four.
    # Check the lower bound against actual tagged serialized bitstrings,
    # not another implementation of the relaxation.
    side = 4
    grid = (
        (1, 0, 1, 1),
        (0, 1, 1, 0),
        (1, 1, 1, 1),
        (0, 0, 0, 1),
    )
    result = bounds.lossless_lower_bounds(grid)
    best = float("inf")
    minimum_by_boundary = {False: float("inf"), True: float("inf")}
    for mask in range(1 << (side * side)):
        flips = tuple(p for p in range(side * side) if mask >> p & 1)
        record = codec.encode_hybrid(grid, flips)
        best = min(best, len(record))
        has_boundary = any(old.transform(codec.toggle_cells(grid, flips))[0])
        minimum_by_boundary[has_boundary] = min(minimum_by_boundary[has_boundary], len(record))
    assert all(value < float("inf") for value in minimum_by_boundary.values())
    assert result["hybrid_bits_lower_bound"] <= best
    assert result["lossless_bits_lower_bound"] <= min(
        best, len(codec.encode_raw(grid)), len(codec.encode_plaquette(grid))
    )


@pytest.mark.parametrize("size", [4, 8, 16])
def test_incidence_bound_and_rice_bound_independently(size):
    rng = Random(26)
    grid = repo.random_grid(rng, size)
    boundary, original = old.transform(grid)
    dmask = sum(1 << p for p in original)
    incidence = bounds._cell_incidence(size)
    for p, predicted in enumerate(incidence):
        _, changed = old.transform(codec.toggle_cells(grid, (p,)))
        assert predicted == dmask ^ sum(1 << q for q in changed)
    coverage = bounds._coverage_bounds(dmask, incidence)
    result = bounds.lossless_lower_bounds(grid)
    for count in (0, 1, 2, size, size * size // 2, size * size):
        flips = rng.sample(range(size * size), count)
        base = codec.toggle_cells(grid, flips)
        actual_boundary, actual_positions = old.transform(base)
        n_lb, end_lb = coverage[count]
        assert n_lb <= len(actual_positions)
        assert end_lb <= (actual_positions[-1] + 1 if actual_positions else 0)
        assert bounds._residual_inner_bound(size, any(actual_boundary), n_lb, end_lb) <= len(
            old.encode_plaquette(base)
        )
        assert result["hybrid_bits_lower_bound"] <= len(codec.encode_hybrid(grid, flips))


def test_stream_proof_dp_matches_exhaustive_outcomes():
    side = 8
    rng = Random(26)
    stream = (
        ("noisy_parity", repo.random_grid(rng, side)),
        ("noisy_parity", repo.parity_grid(rng, side)),
        ("clumped", repo.clumped_grid(rng, side)),
    )
    choices = []
    for label, grid in stream:
        row = bounds.lossless_lower_bounds(grid)
        choices.append((
            (4, int(label == "noisy_parity"), row["plaquette_or_hybrid_bits_lower_bound"]),
            (3, 0, row["fallback_bits"]),
            (4, 0, row["raw_bits"]),
        ))
    outcomes = [tuple(map(sum, zip(*selected))) for selected in product(*choices)]
    for budget in (50, 100, 200):
        for score_threshold in (9, 10, 12):
            for qualifying_threshold in (0, 1, 2):
                result = bounds.stream_certificate(
                    stream, score_threshold, qualifying_threshold, budget
                )
                pass_cost = min(
                    (bits for score, q, bits in outcomes
                     if score >= score_threshold and q >= qualifying_threshold),
                    default=None,
                )
                assert result["minimum_bits_for_both_pass_lines_lower_bound"] == pass_cost
                assert result["pass_lines_impossible_under_record_format"] == (
                    pass_cost is None or pass_cost > budget
                )
                assert result["maximum_score_upper_bound_within_budget"] == max(
                    (score for score, _, bits in outcomes if bits <= budget), default=None
                )


def test_pinned_s1_s2_pass_constraints_impossible_even_in_relaxed_format():
    streams = round8.streams()
    for name, score, noisy, expected_bits, expected_upper_score in (
        ("S1", 156, 0, 2637, 154),
        ("S2", 152, 14, 2790, 146),
    ):
        cert = bounds.stream_certificate(streams[name], score, noisy)
        assert cert["minimum_bits_for_both_pass_lines_lower_bound"] == expected_bits > 2560
        assert cert["maximum_score_upper_bound_within_budget"] == expected_upper_score < score
        assert cert["pass_lines_impossible_under_record_format"]
        assert len(cert["patterns"]) == 32
        for row, (_, grid) in zip(cert["patterns"], streams[name]):
            # Actual heuristic codes cannot be cheaper than the universal lower bound.
            assert row["hybrid_bits_lower_bound"] <= len(codec.encode_hybrid(grid))
            assert row["plaquette_bits"] == len(codec.encode_plaquette(grid))
            assert row["raw_bits"] == len(codec.encode_raw(grid))
