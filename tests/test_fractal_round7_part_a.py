"""Scale measurements keep the pinned stream, accounting, and exactness."""
from collections import Counter
from random import Random

import pytest

from training.fractal import round2_sieve as repo
from training.fractal import round7_part_a as a


def test_scaled_standard_stream_replays_round2_draw_order():
    assert a.scaled_standard_stream(16) == repo.generate_stream()
    for n in (16, 32, 64):
        stream = a.scaled_standard_stream(n)
        rng = Random(repo.STREAM_SEED)
        labels = ["parity"] * 16 + ["clumped"] * 16
        rng.shuffle(labels)
        assert [label for label, _ in stream] == labels
        assert Counter(labels) == {"parity": 16, "clumped": 16}
        for label, grid in stream:
            generator = repo.parity_grid if label == "parity" else repo.clumped_grid
            assert grid == generator(rng, n)
            assert len(grid) == n and all(len(row) == n for row in grid)
        assert a.scaled_standard_stream(n) == stream


def test_budgets_scale_exactly_with_grid_area():
    assert [a.budget_for_size(n) for n in (16, 32, 64)] == [2560, 10240, 40960]
    for fn in (a.budget_for_size, a.scaled_standard_stream):
        with pytest.raises(ValueError):
            fn(24)


@pytest.fixture(scope="module")
def measurements():
    return a.run_part_a()


def test_baseline_matches_all_round6_fields(measurements):
    baseline = measurements["baseline_16"]
    assert baseline["stream_identical"] and baseline["round6_match"]
    assert baseline["round6_exact_pattern_scales"] == baseline["round6_total_pattern_scales"] == 160
    assert baseline["round6_total_bits"] == 1484
    assert baseline["round6_mean_D_clumped"] == 85 / 16
    assert baseline["round6_round_trip_exact"] == baseline["round6_round_trip_candidates"] == 32
    assert "allocation" in baseline["compared_fields"]


def test_scale_accounting_is_complete_and_all_candidates_exact(measurements):
    for key, n, count in (("32", 32, 6), ("64", 64, 7)):
        row = measurements["sizes"][key]
        assert row["size"] == n
        assert row["scale_count"] == count
        assert row["scale_sides_coarse_to_fine"] == [n >> i for i in range(count)]
        assert row["total_pattern_scales"] == 32 * count
        assert len(row["allocation"]) == row["round_trip_exact"] == row["round_trip_candidates"] == 32
        assert len(row["clumped_D_values"]) == 16
        assert row["mean_D_clumped"] == sum(row["clumped_D_values"]) / 16
        assert row["exact_pattern_scales"] == sum(len(p["exact_scales"]) for p in row["allocation"])
        assert row["total_bits"] == sum(p["bits"] for p in row["allocation"])
        assert row["budget_bits"] == a.budget_for_size(n)
        assert row["unused_bits"] == row["budget_bits"] - row["total_bits"] >= 0
        assert row["plaquette_only_bits"] == sum(p["plaquette_bits"] for p in row["allocation"])
        assert row["plaquette_only_unused_bits"] == row["budget_bits"] - row["plaquette_only_bits"]
        assert row["all_plaquette_fit"] == (row["plaquette_only_bits"] <= row["budget_bits"])
        for pattern in row["allocation"]:
            assert len(pattern["fallback_candidates"]) == 3
            if pattern["option"].startswith("plaquette"):
                assert pattern["exact_scales"] == list(range(count))
            else:
                assert pattern["exact_scales"] == list(range(len(pattern["exact_scales"])))
