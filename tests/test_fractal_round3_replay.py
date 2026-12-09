"""Regression and pairing checks for the streamed flat fallback."""

import json
import unittest
from pathlib import Path

from training.fractal.round2_sieve import (
    BUDGET,
    FlatCountArray,
    generate_stream,
    parity_generators,
)
from training.fractal.round3_replay import run


class TestRound3Replay(unittest.TestCase):
    def test_flat_coarsening_matches_direct_encoding(self):
        # The only state passed to coarsen is its retained count payload.
        for _, grid in generate_stream():
            state = FlatCountArray.from_grid(grid)
            for level in range(1, 5):
                state = state.coarsen()
                self.assertEqual(state, FlatCountArray.from_grid(grid, level))
                self.assertLess(state.bits, FlatCountArray.from_grid(grid, level - 1).bits)
            with self.assertRaises(ValueError):
                state.coarsen()

    def test_paired_pyramid_reproduces_pinned_round2(self):
        report = Path(__file__).resolve().parents[1] / "training/reports/fractal_round2.json"
        recorded = json.loads(report.read_text(encoding="utf-8"))["part_a"]
        replay = run()
        self.assertEqual(replay["configuration"]["stream_order"],
                         recorded["configuration"]["stream_order"])
        self.assertEqual(replay["configuration"]["stream_seed"],
                         recorded["configuration"]["stream_seed"])
        self.assertEqual(replay["pyramid"]["scores"], recorded["machines"]["routed"])
        self.assertEqual(replay["pyramid"]["reads"], recorded["reads"])

    def test_flat_replay(self):
        replay = run()
        flat = replay["flat"]["scores"]
        reads = replay["flat"]["reads"]
        # Exact paired outcomes on the fixed round-2 stream.
        self.assertEqual(replay["clumped_scales_F"], 51)
        self.assertEqual(flat["exact_pattern_scales"], 131)
        self.assertEqual(flat["total_bits"], 2512)
        self.assertEqual(flat["peak_resident_bits"], 2549)
        self.assertEqual(reads["bits_read"], 70040)
        self.assertEqual(reads["query_count"], 9280)
        self.assertEqual(reads["mean_bits_per_query"], 70040 / 9280)
        self.assertEqual(replay["verdict"], "flat wins")
        self.assertEqual(replay["flat_minus_pyramid_overall_percentage_points"], 1.25)
        self.assertEqual(replay["flat_minus_pyramid_clumped_percentage_points"], 2.5)

        self.assertEqual(sum(row["bits"] for row in flat["allocation"]), flat["total_bits"])
        self.assertLessEqual(max(flat["admission_bits"]), BUDGET)
        self.assertTrue(all(step["resident_bits_after"] <= BUDGET for step in flat["coarsenings"]))
        for (_, grid), item in zip(generate_stream(), flat["allocation"]):
            if parity_generators(grid) is not None:
                self.assertEqual(item["mode"], "factored")
                self.assertEqual(item["level"], 0)
            else:
                self.assertEqual(item["mode"], "flat")
        self.assertEqual(replay, run())


if __name__ == "__main__":
    unittest.main()
