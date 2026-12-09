import itertools
import unittest

from training.fractal.round2_depth import (
    FlatCounts,
    aligned_counts,
    flat_bits,
    flat_oracle,
    query_hits,
    run_seed,
    score_units,
    stream_pyramid,
)
from training.fractal.round2_pyramid import pyramid2d_bits


class DepthDiagnosticTests(unittest.TestCase):
    def test_flat_widths_include_max_count(self):
        self.assertEqual([flat_bits(32, k) for k in range(7)],
                         [1024, 768, 320, 112, 36, 11, 0])
        self.assertEqual([flat_bits(64, k) for k in range(8)],
                         [4096, 3072, 1280, 448, 144, 44, 13, 0])
        counts = [[0, 16], [5, 11]]
        state = FlatCounts.from_counts(8, 2, counts)
        self.assertEqual(state.level_grid(), counts)
        self.assertEqual(state.bits, 20)
        self.assertLess(state.payload, 1 << state.bits)

    def test_query_accuracy_and_equal_scale_weighting(self):
        truth = aligned_counts([[1, 0], [0, 1]])
        # Half-up prediction is one at every pixel; root count is exact.
        hits = query_hits(truth, 1, [[2]])
        self.assertEqual(hits, [2, 1])
        self.assertEqual(score_units(hits), 6)  # 6/8 = 75%
        self.assertEqual(query_hits(truth, 0, [[1, 0], [0, 1]]), [4, 1])
        self.assertEqual(query_hits(truth, 2, None), [2, 0])
        homogeneous = aligned_counts([[1, 1], [1, 1]])
        self.assertEqual(query_hits(homogeneous, 1, [[4]]), [4, 1])

    def test_mixed_level_dp_matches_exhaustive(self):
        costs = [11, 6, 2, 0]
        profiles = [[50, 41, 30, 9], [50, 36, 34, 0], [50, 49, 12, 10]]
        for budget in range(22):
            score, assignment = flat_oracle(profiles, costs, budget)
            feasible = [
                (sum(profiles[i][level] for i, level in enumerate(levels)),
                 -sum(costs[level] for level in levels))
                for levels in itertools.product(range(len(costs)), repeat=len(profiles))
                if sum(costs[level] for level in levels) <= budget
            ]
            spent = sum(costs[level] for level in assignment)
            self.assertEqual((score, -spent), max(feasible))
            self.assertEqual(score, sum(profiles[i][level] for i, level in enumerate(assignment)))

    def test_stream_drops_oldest_root_when_necessary(self):
        grids = [
            [[int((r + c) % 2 == k % 2) for c in range(4)] for r in range(4)]
            for k in range(3)
        ]
        budget = pyramid2d_bits(4, 2)
        states, peak, occupancy = stream_pyramid(grids, budget)
        self.assertEqual(states[:2], [None, None])
        self.assertEqual(states[2].level, 2)
        self.assertEqual(states[2].level_grid()[0][0], 8)
        self.assertEqual(peak, budget)
        self.assertEqual(occupancy, [budget] * 3)

    def test_budget_and_oracle_dominance_small_stream(self):
        record = run_seed(8, 4, 2051, 170)
        for arm in ("flat_oracle", "pyramid"):
            data = record[arm]
            self.assertLessEqual(data["peak_persistent_bits"], 170)
            self.assertEqual(data["final_bits"], sum(data["bits_by_pattern"]))
            self.assertEqual(data["score_units"], score_units(data["scale_hits"]))
            self.assertEqual(len(data["levels"]), 32)
        self.assertLessEqual(record["delta_units"], 0)
        self.assertEqual(record, run_seed(8, 4, 2051, 170))


if __name__ == "__main__":
    unittest.main()
