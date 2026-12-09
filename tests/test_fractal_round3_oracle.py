"""Round-3 uniform allocation pricing and same-charge regression checks."""

import unittest

from training.fractal import round2_sieve as r2, round3_oracle
from training.fractal.round2_pyramid import factored_bits, pyramid2d_bits


class TestRound3Oracle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = round3_oracle.run()

    def test_uniform_4x4_payload_fits_but_charged_layout_does_not(self):
        result = self.result
        uniform = result["uniform_4x4"]
        self.assertEqual(result["configuration"]["budget_bits"], 2560)
        self.assertEqual(result["configuration"]["mode_tag_bits"], 1)
        self.assertEqual(uniform["counts_per_pattern"], 16)
        self.assertEqual(uniform["bits_per_count"], 5)
        self.assertEqual(uniform["payload_bits_per_pattern"], 80)
        self.assertEqual(uniform["charged_bits_per_pattern"], 81)
        self.assertEqual(uniform["payload_bits"], 2560)
        self.assertEqual(uniform["tag_bits"], 32)
        self.assertEqual(uniform["charged_bits"], 2592)
        self.assertEqual(uniform["bits_over_budget"], 32)
        self.assertFalse(uniform["fits_budget"])
        self.assertEqual(uniform["exact_pattern_scales"], 96)
        self.assertEqual(uniform["clumped_exact_pattern_scales"], 48)
        self.assertTrue(result["fixed_audit_line_met"])

    def test_original_comparison_uses_same_tag_on_every_record(self):
        expected = {
            "routed": (129, 49, 2544, 2544),
            "optimal_flat": (95, 47, 2540, 2540),
            "pure_2d": (89, 44, 2524, 2560),
        }
        cost = {"factored": factored_bits, "flat": r2.flat_cost, "2d": pyramid2d_bits}
        for name, machine in self.result["machines"].items():
            with self.subTest(machine=name):
                self.assertEqual(
                    tuple(machine[key] for key in ("exact_pattern_scales",
                                                  "clumped_exact_pattern_scales",
                                                  "total_bits", "peak_resident_bits")),
                    expected[name],
                )
                self.assertLessEqual(machine["peak_resident_bits"], r2.BUDGET)
                self.assertEqual(len(machine["allocation"]), 32)
                for record in machine["allocation"]:
                    self.assertEqual(record["bits"], 1 + cost[record["mode"]](16, record["level"]))
                self.assertEqual(machine["total_bits"], sum(r["bits"] for r in machine["allocation"]))

    def test_no_unaccounted_runtime_nondeterminism(self):
        self.assertEqual(round3_oracle.run(), self.result)

    def test_full_stream_oracle_against_cost_indexed_dp(self):
        # The original oracle indexes score -> cheapest allocation. Cross-check
        # its optimum with an independent cost-indexed DP: bit s of each entry
        # says that some allocation of exactly that cost achieved score s.
        reachable = [0] * (r2.BUDGET + 1)
        reachable[0] = 1
        for _, grid in r2.generate_stream():
            states = [r2.FlatCountArray.from_grid(grid, level) for level in range(5)]
            after = [0] * len(reachable)
            for state in states:
                cost = r2.charge(state)
                score = r2.exact_scale_count(state)
                for bits in range(r2.BUDGET + 1 - cost):
                    after[bits + cost] |= reachable[bits] << score
            reachable = after
        best_score = max(mask.bit_length() - 1 for mask in reachable)
        min_bits = next(bits for bits, mask in enumerate(reachable) if mask & (1 << best_score))
        measured = self.result["machines"]["optimal_flat"]
        self.assertEqual((best_score, min_bits),
                         (measured["exact_pattern_scales"], measured["total_bits"]))


if __name__ == "__main__":
    unittest.main()
