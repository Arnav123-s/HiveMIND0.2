"""Independent checks for the round-2 sieve memory experiment."""

import itertools
import unittest

from training.fractal.round2_pyramid import (
    CountPyramid2D,
    FactoredParityPyramid,
    parity_generators,
)
from training.fractal.round2_sieve import (
    BUDGET,
    FlatCountArray,
    budgeted_stream,
    charge,
    exact_scale_count,
    flat_cost,
    generate_stream,
    independent_parity,
    optimal_flat,
    recover_query,
    run,
)


def tiny_grid(code):
    return tuple(tuple((code >> (i * 2 + j)) & 1 for j in range(2)) for i in range(2))


class TestRound2Sieve(unittest.TestCase):
    def test_flat_costs(self):
        self.assertEqual([flat_cost(16, k) for k in range(5)], [256, 192, 80, 28, 9])
        self.assertEqual([charge(FlatCountArray(16, k, 0)) for k in range(5)],
                         [257, 193, 81, 29, 10])

    def test_sieve_equivalence_and_coarse_queries_exhaustively(self):
        grids = [tiny_grid(code) for code in range(16)]
        parity = [g for g in grids if independent_parity(g)]
        self.assertEqual(len(parity), 8)
        for grid in grids:
            self.assertEqual(parity_generators(grid) is not None, grid in parity)
            states = [
                (CountPyramid2D.from_grid(grid).coarsen(), grids,
                 lambda g: CountPyramid2D.from_grid(g).coarsen()),
                (FlatCountArray.from_grid(grid, 1), grids,
                 lambda g: FlatCountArray.from_grid(g, 1)),
            ]
            if grid in parity:
                states.append((FactoredParityPyramid.from_grid(grid).coarsen(), parity,
                               lambda g: FactoredParityPyramid.from_grid(g).coarsen()))
            for state, domain, encode in states:
                compatible = [g for g in domain if encode(g) == state]
                exact = True
                for i, j in itertools.product(range(2), repeat=2):
                    values = {g[i][j] for g in compatible}
                    expected = next(iter(values)) if len(values) == 1 else None
                    got, reads = recover_query(state, i, j, 1)
                    self.assertEqual(got, expected, (grid, state, i, j))
                    self.assertLessEqual(reads, state.bits)
                    exact &= expected is not None
                self.assertEqual(exact_scale_count(state), 1 + int(exact))

    def test_oracle_matches_brute_force(self):
        # Include highly unequal level scores; empty and full patterns can
        # recover every fine count even from a coarsened root count.
        stream = [("clumped", tiny_grid(code)) for code in (0, 3, 5, 7, 15)]
        for budget in range(20, 27):
            candidates = []
            for levels in itertools.product(range(2), repeat=len(stream)):
                states = [FlatCountArray.from_grid(g, level)
                          for (_, g), level in zip(stream, levels)]
                bits = sum(map(charge, states))
                if bits <= budget:
                    candidates.append((-sum(map(exact_scale_count, states)), bits, levels))
            if candidates:
                chosen = optimal_flat(stream, budget)
                self.assertEqual(
                    (-sum(map(exact_scale_count, chosen)),
                     sum(map(charge, chosen)), tuple(s.level for s in chosen)),
                    min(candidates),
                )
            else:
                with self.assertRaises(ValueError):
                    optimal_flat(stream, budget)

    def test_hard_cap_and_fixed_seed(self):
        stream = generate_stream()
        self.assertEqual(stream, generate_stream())
        self.assertEqual(sum(f == "parity" for f, _ in stream), 16)
        for routed in (False, True):
            states, peak, admission, coarsenings = budgeted_stream(stream, routed)
            self.assertEqual(len(states), 32)
            self.assertEqual(peak, max(admission))
            self.assertLessEqual(peak, BUDGET)
            self.assertEqual(sum(map(charge, states)), admission[-1])
            self.assertTrue(all(e["resident_bits_after"] <= BUDGET for e in coarsenings))
            self.assertTrue(all(e["bits_freed"] > 0 and e["loss"] >= 0 for e in coarsenings))

    def test_measured_results_internal_consistency(self):
        r = run()
        for machine in r["machines"].values():
            self.assertEqual(sum(p["bits"] for p in machine["allocation"]), machine["total_bits"])
            self.assertLessEqual(machine["total_bits"], BUDGET)
            exact = sum(len(p["exact_scales"]) for p in machine["allocation"])
            clumped = sum(len(p["exact_scales"]) for p in machine["allocation"]
                          if p["family"] == "clumped")
            self.assertEqual(exact, machine["exact_pattern_scales"])
            self.assertEqual(clumped, machine["clumped_exact_pattern_scales"])
            self.assertEqual(machine["overall_percent"], 100 * exact / 160)
            self.assertEqual(machine["clumped_percent"], 100 * clumped / 80)
        reads = r["reads"]
        self.assertEqual(reads["query_count"], sum(x["queries"] for x in reads["by_scale"].values()))
        self.assertEqual(reads["bits_read"], sum(x["bits_read"] for x in reads["by_scale"].values()))
        self.assertEqual(reads["mean_bits_per_query"], reads["bits_read"] / reads["query_count"])
        self.assertEqual(r["certification"]["negative_count"], 10_000)
        self.assertEqual(r["certification"]["parity_stream_accepts"], 16)
        # Gate booleans are assessed against the fixed lines, not used to tune
        # the experiment. A future miss should remain visible as a result.
        self.assertEqual(r["pass_lines"]["routed_overall_at_least_78_percent"],
                         r["machines"]["routed"]["overall_percent"] >= 78.0)
        self.assertEqual(r["pass_lines"]["clumped_margin_at_least_3_points"],
                         r["clumped_margin_points"] >= 3.0)
        self.assertEqual(r["pass_lines"]["mean_read_at_most_13_bits"],
                         reads["mean_bits_per_query"] <= 13.0)


if __name__ == "__main__":
    unittest.main()
