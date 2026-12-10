"""Proof checks for the round-9 outcome DP and all-F cost relaxation."""
from itertools import product
from random import Random

import pytest

from training.fractal import round2_sieve as repo
from training.fractal import round7_codec as old
from training.fractal import round8_codec as prior
from training.fractal.round6_part_b import Option
from training.fractal import round9_bounds as bounds


def _option(name, bits, score):
    return Option(name, "0" * bits, tuple(range(score)))


def test_candidate_outcome_dp_matches_bruteforce_with_noisy_raw_retention():
    labels = ("noisy_parity", "noisy_parity", "clumped")
    candidates = (
        (_option("raw", 10, 5), _option("fallback", 3, 2), _option("fallback_3", 8, 4)),
        (_option("hybrid", 13, 5), _option("fallback", 5, 3), _option("fallback_3", 8, 4)),
        (_option("plaquette", 8, 5), _option("fallback", 2, 1), _option("fallback_3", 4, 4)),
    )
    outcomes = [(sum(o.score for o in selected),
                 sum(label == "noisy_parity" and o.score == 5 for label, o in zip(labels, selected)),
                 sum(o.bits for o in selected)) for selected in product(*candidates)]
    for budget in range(7, 33):
        feasible = [outcome for outcome in outcomes if outcome[2] <= budget]
        expected_score = max((score for score, _, _ in feasible), default=None)
        max_noisy = max((noisy for score, noisy, _ in feasible if score == expected_score), default=None)
        for score_threshold in (None, 10, 13, 15):
            for noisy_threshold in (0, 1, 2):
                result = bounds.candidate_certificate(candidates, labels, budget=budget,
                    minimum_score=score_threshold, minimum_noisy_full=noisy_threshold)
                target_score = expected_score if score_threshold is None else score_threshold
                expected_pass = min((cost for score, noisy, cost in outcomes
                    if target_score is not None and score >= target_score and noisy >= noisy_threshold), default=None)
                assert result["minimum_full_bits"] == 31
                assert result["optimum_score"] == expected_score
                assert result["max_noisy_full_at_optimum"] == max_noisy
                assert result["minimum_pass_bits"] == expected_pass
                assert result["pass_line_feasible"] == (expected_pass is not None and expected_pass <= budget)
                next_score = min((cost for score, _, cost in outcomes
                                  if expected_score is not None and score > expected_score), default=None)
                assert result["minimum_next_score_bits"] == next_score
                if next_score is not None:
                    assert next_score > budget


def test_all_f_bound_covers_every_flip_set_at_side_four():
    from training.fractal import round9_codec as codec

    grid = (
        (1, 0, 1, 1),
        (0, 1, 1, 0),
        (1, 1, 1, 1),
        (0, 0, 0, 1),
    )
    cert = bounds.lossless_lower_bounds(grid)
    best = min(len(codec.encode_hybrid(grid, tuple(p for p in range(16) if f >> p & 1)))
               for f in range(1 << 16))
    assert cert["hybrid_bits_lower_bound"] <= best
    known = min(len(codec.encode_plaquette(grid)), len(codec.encode_raw(grid)))
    assert cert["minimum_full_bits_lower_bound"] <= min(best, known)
    assert bounds.joint_full_bits_lower_bound(grid, known) <= min(best, known)


@pytest.mark.parametrize("size", [4, 8, 16])
def test_residual_interval_bound_includes_dense_complements_and_real_cost(size):
    from training.fractal import round9_codec as codec

    rng = Random(20261209)
    masks = bounds._cell_incidence(size)
    grids = (repo.random_grid(rng, size), repo.parity_grid(rng, size), repo.clumped_grid(rng, size))
    for grid in grids:
        _, original_positions = old.transform(grid)
        original = sum(1 << p for p in original_positions)
        d_space = (size - 1) ** 2
        relaxed = bounds._residual_bounds(original, masks, d_space)
        lower = bounds.lossless_lower_bounds(grid)["hybrid_bits_lower_bound"]
        n = size * size
        for count in sorted({0, 1, 2, size, n // 2 - 1, n // 2, n // 2 + 1, n - 2, n - 1, n}):
            flips = tuple(rng.sample(range(n), count))
            base = prior.toggle_cells(grid, flips)
            boundary, positions = old.transform(base)
            lo, end, hi = relaxed[min(count, n - count)]
            assert lo <= len(positions) <= hi
            assert end <= (positions[-1] + 1 if positions else 0)
            bound = bounds._residual_inner_bound(size, any(boundary), lo, end, hi)
            actual_bits = len(codec.encode_hybrid(grid, flips))
            overhead = 2 + 2 * (count + 1).bit_length() - 1 + bounds._entropy_width(n, count)
            assert bound <= actual_bits - overhead
            assert lower <= actual_bits


def test_all_f_outcomes_bound_actual_candidate_certificate():
    from training.fractal import round9_codec as codec

    rng = Random(20261209)
    side = 16
    stream = (("noisy_parity", repo.random_grid(rng, side)),
              ("clumped", repo.clumped_grid(rng, side)))
    choices = tuple(tuple(_option(f"fallback_{s}", codec.fallback_bits(side, s), s + 1)
                          for s in range(4))
                    + (_option("plaquette", len(codec.encode_plaquette(grid)), 5),
                       _option("hybrid", len(codec.encode_hybrid(grid, ())), 5),
                       _option("raw", len(codec.encode_raw(grid)), 5)) for _, grid in stream)
    for budget in (80, 160, 256, 400):
        actual = bounds.candidate_certificate(choices, [label for label, _ in stream], budget=budget,
                                              minimum_score=9, minimum_noisy_full=1)
        relaxed = bounds.all_flip_set_certificate(stream, budget=budget,
                                                   minimum_score=9, minimum_noisy_full=1)
        assert relaxed["minimum_full_bits_lower_bound"] <= actual["minimum_full_bits"]
        assert relaxed["maximum_score_upper_bound"] >= actual["optimum_score"]
        assert relaxed["maximum_noisy_full_upper_bound_any_score"] >= actual["maximum_noisy_full_at_any_feasible_score"]
        assert relaxed["minimum_pass_bits_lower_bound"] <= actual["minimum_pass_bits"]


def test_joint_frontier_matches_exhaustive_four_by_four():
    import numpy as np

    rng = Random(20261209)
    grid = repo.random_grid(rng, 4)
    side = len(grid)
    full = side * side
    # Brute-force every exception set once. Compute exact min |D| for
    # each cardinality cap and suffix cutoff, both orientations / boundary
    # conditions, independently of the derivative-state DP.
    modes = ((False, False), (True, False), (True, True))
    expected = {mode: np.full((side, full // 2 + 1), 1000) for mode in modes}
    for mask in range(1 << full):
        cells = tuple(i for i in range(full) if mask >> i & 1)
        base = prior.toggle_cells(grid, cells)
        boundary, defects = old.transform(base)
        cutoff = (defects[-1] // (side - 1) + 1) if defects else 0
        for (zero, complement), table in expected.items():
            count = full - len(cells) if complement else len(cells)
            if zero and any(boundary) or count > full // 2:
                continue
            table[cutoff:, count:] = np.minimum(table[cutoff:, count:], len(defects))
    for (zero, complement), reference in expected.items():
        actual = bounds._joint_residual_frontier(grid, full // 2, zero, complement)
        assert np.array_equal(reference, actual)
