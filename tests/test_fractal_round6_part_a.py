"""Auditor allocation and independent exact-knapsack regression tests."""
from itertools import product
import unittest

from training.fractal.round2_sieve import generate_stream, optimal_flat
from training.fractal.round6_part_a import (
    PackedScale3, RawParity, candidates, choice_rows, optimal, run_part_a,
)


class TestRound6PartA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_part_a()
        cls.models = cls.result["models"]

    def assert_model(self, name, score, clumped, bits, feasible=True):
        model = self.models[name]
        self.assertEqual((model["score"], model["clumped_score"], model["bits"],
                          model["feasible"]), (score, clumped, bits, feasible))
        self.assertEqual(model["bits"], model["payload_bits"] + model["header_bits"])
        self.assertEqual(model["bits"], sum(r["bits"] for r in model["allocation"]))
        self.assertEqual(model["score"], sum(r["exact_scales"] for r in model["allocation"]))
        self.assertEqual(model["score"], model["clumped_score"] + model["parity_score"])
        self.assertEqual(model["headroom_bits"], model["budget_bits"] - bits)

    def test_literal_auditor_static_and_header_sensitivities(self):
        self.assert_model("auditor_static", 136, 56, 2544)
        self.assertEqual(self.models["auditor_static"]["parity_bits"], 512)
        self.assertEqual(self.models["auditor_static"]["clumped_bits"], 2032)
        self.assertEqual(self.models["auditor_static"]["header_bits"], 64)
        self.assertEqual(self.models["auditor_static"]["histogram"], {
            "clumped/flat/scale_2": 12, "clumped/flat/scale_4": 4,
            "parity/raw_parity/scale_4": 16,
        })
        self.assert_model("auditor_static_uniform_header", 136, 56, 2576, False)
        self.assert_model("auditor_static_additional_header", 136, 56, 2592, False)
        self.assert_model("auditor_codec_repo_tag_static", 136, 56, 2512)
        self.assert_model("repo_static", 136, 56, 2928, False)
        self.assertEqual(self.models["repo_static"]["parity_bits"], 928)
        self.assertEqual(self.models["repo_static"]["clumped_bits"], 2000)

    def test_dp_under_both_accountings(self):
        self.assert_model("auditor_clumped", 56, 56, 2032)
        self.assert_model("repo_clumped", 56, 56, 2000)
        self.assert_model("repo_clumped_actual_parity_remainder", 51, 51, 1584)
        self.assert_model("auditor_mixed", 136, 56, 2544)
        self.assert_model("auditor_uniform_header", 135, 55, 2512)
        self.assert_model("auditor_flat", 94, 47, 2552)
        self.assert_model("repo_flat", 95, 47, 2540)
        self.assert_model("repo_mixed", 131, 51, 2512)
        self.assert_model("repo_routed_greedy", 131, 51, 2512)
        self.assertEqual(self.models["repo_routed_greedy"]["peak_bits"], 2549)
        stream = generate_stream()
        self.assertEqual([r["repo_level"] for r in self.models["repo_flat"]["allocation"]],
                         [state.level for state in optimal_flat(stream)])
        self.assertEqual(self.result["configuration"]["flat_extra_scales_over_nominal"], 0)
        self.assertTrue(self.result["configuration"]["repo_pyramid2d_dominated_by_flat"])
        self.assertEqual(self.result["configuration"]["repo_pyramid2d_payload_costs"],
                         [10, 31, 91, 235, 427])

    def test_packing_sensitivity(self):
        self.assertEqual(PackedScale3.bits, 149)
        self.assertEqual(RawParity.bits, 31)
        self.assert_model("auditor_clumped_packed", 58, 58, 2018)
        self.assert_model("auditor_mixed_packed", 138, 58, 2530)
        self.assert_model("auditor_uniform_header_packed", 137, 57, 2493)
        self.assert_model("repo_mixed_packed_hypothetical", 132, 52, 2500)
        self.assertEqual(self.models["auditor_mixed_packed"]["histogram"],
                         {"clumped/base5/scale_3": 10, "clumped/flat/scale_2": 6,
                          "parity/raw_parity/scale_4": 16})
        # Decode all actual grid patterns, including packed base-5 carries.
        for label, grid in generate_stream():
            packed = PackedScale3.from_grid(grid)
            self.assertLess(packed.payload, 1 << PackedScale3.bits)
            self.assertEqual(packed.counts(), [
                sum(grid[i + di][j + dj] for di, dj in product(range(2), repeat=2))
                for i in range(0, 16, 2) for j in range(0, 16, 2)
            ])
            if label == "parity":
                raw = RawParity.from_grid(grid)
                self.assertLess(raw.payload, 1 << RawParity.bits)
                self.assertEqual(raw.to_grid(), grid)
            else:
                with self.assertRaises(ValueError):
                    RawParity.from_grid(grid)

    def test_cross_price_and_score_bridge(self):
        self.assertTrue(self.result["passed"])
        bridge = self.result["score_bridge"]
        self.assertEqual([s["fixed_allocation_bits_delta"] for s in bridge["steps"]],
                         [-32, 416, 3184])
        self.assertEqual([s["score_delta"] for s in bridge["steps"]], [0, -5, -36])
        self.assertEqual(bridge["unexplained_scales"], 0)
        for name, ledger, bits, scores, feasible in (
            ("auditor_static", "repo_actual", 2928, 136, False),
            ("auditor_static", "repo_tag_same_codec", 2512, 136, True),
            ("auditor_mixed_packed", "repo_actual", 3344, 138, False),
            ("repo_mixed", "auditor_literal", 2128, 131, True),
            ("repo_flat", "auditor_literal", 2604, 95, False),
            ("repo_clumped", "auditor_literal", 2032, 56, True),
        ):
            crossed = self.models[name]["same_retention_cross_prices"][ledger]
            self.assertEqual((crossed["defined"], crossed["bits"], crossed["score"],
                              crossed["feasible"]), (True, bits, scores, feasible))

    def test_dp_matches_bruteforce_small_stream(self):
        # Heterogeneous options and awkward budget; verify the actual recurrence
        # independently instead of just checking historical headline scores.
        rows = choice_rows(candidates(generate_stream()[:4]),
                           flat_header=1, parity_mode="factored")
        for budget in (50, 100, 149, 256, 350, 430, 610):
            result = optimal(rows, budget)
            score, neg_bits = max(
                (sum(r.score for r in allocation), -sum(r.bits for r in allocation))
                for allocation in product(*rows)
                if sum(r.bits for r in allocation) <= budget
            )
            self.assertEqual(sum(r.score for r in result), score)
            self.assertEqual(sum(r.bits for r in result), -neg_bits)

    def test_deterministic_results(self):
        self.assertEqual(self.result, run_part_a())


if __name__ == "__main__":
    unittest.main()
