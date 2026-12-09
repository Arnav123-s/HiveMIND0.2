"""Round 7 edge curves: seeded geometry/noise, exact costs and crossover."""
from itertools import pairwise

import pytest

from training.fractal import round2_sieve as repo
from training.fractal import round6_part_b as round6
from training.fractal import round7_part_b as b


@pytest.fixture(scope="module")
def result():
    return b.run_part_b()


def test_random_walk_blobs_are_paired_nested_connected_and_reproducible():
    paths = b.walk_paths()
    assert paths == b.walk_paths()
    assert len(paths) == 16
    for path in paths:
        assert len(path) == 1 + b.WALK_STEPS
        assert all(0 <= i < 16 and 0 <= j < 16 for i, j in path)
        assert all(abs(i - k) + abs(j - ell) <= 1 for (i, j), (k, ell) in pairwise(path))
        previous = {(i, j) for i in range(16) for j in range(16)}
        for roughness in b.ROUGHNESS_LEVELS:
            grid = b.walk_blob(path, roughness)
            points = {(i, j) for i in range(16) for j in range(16) if grid[i][j]}
            assert set(path) <= points <= previous
            reached = {path[0]}
            todo = [path[0]]
            while todo:
                i, j = todo.pop()
                for point in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if point in points and point not in reached:
                        reached.add(point)
                        todo.append(point)
            assert reached == points
            previous = points
        assert previous == set(path)
    with pytest.raises(ValueError):
        b.walk_blob(paths[0], -1)


def test_b1_curves_keep_original_parity_slots_and_account_for_every_candidate(result):
    levels = result["b1"]["roughness_levels"]
    expected_parity = [index for index, (family, _grid) in enumerate(repo.generate_stream()) if family == "parity"]
    assert len(levels) >= 4
    assert [row["mean_D_clumped"] for row in levels] == [2.8125, 4.5, 6.1875, 9.6875, 16.875, 39.125]
    assert [row["total_bits"] for row in levels] == [1392, 1581, 1736, 2003, 2430, 2542]
    assert [row["exact_pattern_scales"] for row in levels] == [160, 160, 160, 160, 160, 146]
    assert all(a["mean_occupancy"] >= z["mean_occupancy"] for a, z in pairwise(levels))
    assert levels[-1]["mean_holes"] > levels[0]["mean_holes"]
    for level in levels:
        assert level["round_trip_exact"] == level["round_trip_candidates"] == 32
        assert level["budget_bits"] == 2560
        assert level["total_pattern_scales"] == 160
        allocation = level["allocation"]
        assert [row["index"] for row in allocation] == list(range(32))
        assert [row["index"] for row in allocation if row["family"] == "parity"] == expected_parity
        assert all(row["D_ones"] == 0 and row["plaquette_bits"] == 33 for row in allocation if row["family"] == "parity")
        assert sum(row["bits"] for row in allocation) == level["total_bits"] <= 2560
        assert sum(len(row["exact_scales"]) for row in allocation) == level["exact_pattern_scales"]
        # Lower score means only the retained complete levels were scored, not
        # any raw approximation. All candidates including fallback selections
        # had the independently checked plaquette round trip above.
        for row in allocation:
            if row["option"].startswith("fallback"):
                scale = int(row["option"][-1])
                assert row["exact_scales"] == list(range(scale + 1))
            else:
                assert row["exact_scales"] == list(range(5))


def test_b2_uniform_distinct_nested_flips_and_record_lengths_against_round6(result):
    b2 = result["b2"]
    assert b2["fallback_scale_2_bits"] == round6.fallback_bits(2) == 81
    levels = b2["levels"]
    assert [level["nominal_flip_rate"] for level in levels] == [0.01, 0.02, 0.05]
    assert [level["flips_per_pattern"] for level in levels] == [3, 5, 13]
    assert [level["mean_D"] for level in levels] == [10, 15.75, 38.6875]
    assert [level["mean_plaquette_bits"] for level in levels] == [93.75, 119.75, 191.375]
    parity = {index: grid for index, (family, grid) in enumerate(repo.generate_stream()) if family == "parity"}
    previous = {index: set() for index in parity}
    for level in sorted(levels + b2["auxiliary_levels"], key=lambda row: row["flips_per_pattern"]):
        flips = level["flips_per_pattern"]
        assert level["measured_flip_rate"] == flips / 256
        assert level["round_trip_exact"] == level["round_trip_candidates"] == len(parity)
        assert {row["index"] for row in level["patterns"]} == set(parity)
        for row in level["patterns"]:
            index = row["index"]
            positions = row["flip_positions"]
            assert len(positions) == len(set(positions)) == flips
            assert set(positions) <= set(range(256))
            assert previous[index] <= set(positions)
            previous[index] = set(positions)
            flat = [bit for line in parity[index] for bit in line]
            for cell in positions:
                flat[cell] ^= 1
            noisy = tuple(tuple(flat[i:i + 16]) for i in range(0, 256, 16))
            exact = round6.encode_plaquette(noisy)
            assert round6.decode_plaquette(exact) == noisy
            assert row["plaquette_bits"] == len(exact)
            assert row["D_ones"] == len(round6.transform(noisy)[1])
            assert row["fallback_bits"] == len(round6.encode_fallback(noisy, 2)) == 81
        assert (level["plaquette_cheaper_count"] + level["tie_count"] + level["fallback_cheaper_count"]) == 16
    assert b2["first_measured_mean_crossover"]["measured_flip_rate"] == 3 / 256
    assert b2["first_measured_all_patterns_crossover"]["measured_flip_rate"] == 3 / 256
    assert b2["first_measured_individual_crossover"]["measured_flip_rate"] == 2 / 256
    assert b2["first_measured_individual_crossover"]["fallback_cheaper_count"] == 6


def test_b3_crossover_uses_all_observations_and_retains_overlap(result):
    b3 = result["b3"]
    jagged = [row for level in result["b1"]["roughness_levels"] for row in level["allocation"] if row["family"] == "jagged"]
    noise = [row for level in result["b2"]["levels"] + result["b2"]["auxiliary_levels"] for row in level["patterns"]]
    points = jagged + noise
    assert b3["combined_observations"] == len(points) == 192
    assert b3["cheaper_D_max"] == max(row["D_ones"] for row in points if row["plaquette_bits"] < 81) == 8
    assert b3["fallback_cheaper_D_min"] == min(row["D_ones"] for row in points if row["plaquette_bits"] > 81) == 7
    assert b3["overlap_D_values"] == [7, 8]
    assert b3["first_observed_D_always_strictly_more_expensive_at_or_above"] == 9
    assert b3["mean_cost_crossover"]["first_D_with_mean_above_81"] == 8
    assert b3["mean_cost_crossover"]["subsequent_D_with_mean_at_or_below_81"] == []
    for row in b3["observations_by_D"]:
        costs = [r["plaquette_bits"] for r in points if r["D_ones"] == row["D_ones"]]
        assert row["min_plaquette_bits"] == min(costs)
        assert row["max_plaquette_bits"] == max(costs)
        assert row["mean_plaquette_bits"] == sum(costs) / len(costs)
    full_fallbacks = b3["fully_recoverable_fallback_observations"]
    assert len(full_fallbacks) == 4
    assert all(row["D_ones"] == 0 and row["cheapest_full_fallback_bits"] == 10 for row in full_fallbacks)
