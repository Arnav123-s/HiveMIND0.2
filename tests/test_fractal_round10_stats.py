"""Independent event counts, KT likelihood and fixed-count shuffle checks."""
from fractions import Fraction
from itertools import product
from math import log2
from random import Random

import pytest

from training.fractal import round7_codec, round9, round10_stats as stats


def test_plaquette_events_exhaustive():
    # A single 2x2's categorization is determined by the physical crossings:
    # 0 or 4 open edges are uniform or saddle; 2 with opposite open edges
    # are straight, while corner types are distinguished by entering edges.
    totals = [0] * 6
    for nw, ne, sw, se in product(range(2), repeat=4):
        top, left, bottom, right = nw ^ ne, nw ^ sw, sw ^ se, ne ^ se
        open_edges = top + left + bottom + right
        if open_edges == 0:
            event = 0
        elif open_edges == 4:
            event = 4
        elif top == bottom and left == right:
            event = 2
        elif top + left == 0:
            event = 1
        elif top + left == 2:
            event = 5
        else:
            event = 3
        grid = ((nw, ne), (sw, se))
        counts = stats.context_counts(grid)
        assert sum(sum(pair) for pair in counts["KT3"]) == 1
        assert sum(sum(pair) for pair in counts["Frozen24"]) == 1
        assert counts["KT3"][event // 2][event % 2] == 1
        totals[event] += 1
    assert totals == [2, 2, 4, 4, 2, 2]


def test_ideal_kt_matches_exact_sequential_rational_probabilities():
    events = (0, 0, 1, 1, 0, 1, 1, 1)
    for sequence in (events, tuple(reversed(events))):
        likelihood = Fraction(1, 1)
        counts = [0, 0]
        for d in sequence:
            likelihood *= Fraction(2 * counts[d] + 1, 2 * sum(counts) + 2)
            counts[d] += 1
        assert stats.kt_ideal_bits([counts, (0, 0)]) == pytest.approx(-log2(likelihood))


def test_shuffle_transform_preserves_boundary_and_defect_count():
    stream = round9.streams()["S1"]
    rng = Random(17)
    for _, grid in stream:
        boundary, defects = stats._boundary_and_defects(grid)
        assert (boundary, defects) == round7_codec.transform(grid)
        size = len(grid)
        recovered = stats._reconstruct(boundary, defects, size)
        assert tuple(tuple(row) for row in recovered) == grid
        shuffled = tuple(sorted(rng.sample(range((size - 1) ** 2), len(defects))))
        grid2 = stats._reconstruct(boundary, shuffled, size)
        assert stats._boundary_and_defects(grid2) == (boundary, shuffled)


def test_diagnostic_and_shuffle_are_deterministic_and_refit_tables():
    stream = round9.streams()["S1"]
    a = stats.measure(stream, shuffle_trials=7, shuffle_seed=12)
    b = stats.measure(stream, shuffle_trials=7, shuffle_seed=12)
    assert a == b
    assert a["pooled"]["event_counts"] == dict(zip(stats.EVENT_NAMES, [3432, 146, 2129, 330, 1013, 150]))
    for row in a["patterns"]:
        assert sum(row["event_counts"].values()) == 225
        assert row["D_ones"] == sum(row["event_counts"][e] for e in stats.EVENT_NAMES[1::2])
    for test in a["shuffle"]["tests"].values():
        assert test["p_value"] == (1 + test["greater_or_equal_count"]) / 8
        assert len(test["null_gains_bits"]) == 7
    assert stats.fit_table([((10, 0), (0, 0), (0, 10))], 3) == (0, 15, 31)
