"""Check the exact admission policy separately from the round-5 finding."""

import itertools
import json
import unittest
from pathlib import Path

from training.fractal import round2_sieve as r2
from training.fractal.round5_planner import exact_admission, run


def reachable(state):
    states = [state]
    while 1 << state.level < state.size:
        state = state.coarsen()
        states.append(state)
    return states


class TestExactAdmission(unittest.TestCase):
    def test_dp_matches_brute_force_for_mixed_states(self):
        checker = tuple(tuple((i + j) % 2 for j in range(4)) for i in range(4))
        clump = tuple(tuple(int(i < 3 and j > 1) for j in range(4)) for i in range(4))
        saturated = ((0,) * 4,) * 4
        # Already forgotten checker cells cannot be restored. The saturated
        # flat state retains every exact scale even after all coarsenings.
        states = [
            r2.FactoredParityPyramid.from_grid(checker).coarsen(),
            r2.FlatCountArray.from_grid(clump),
            r2.FlatCountArray.from_grid(saturated),
        ]
        possibilities = [
            (sum(map(r2.exact_scale_count, k)), sum(map(r2.charge, k)),
             tuple(s.level for s in k))
            for k in itertools.product(*(reachable(s) for s in states))
        ]
        for budget in range(1, sum(map(r2.charge, states)) + 1):
            viable = [candidate for candidate in possibilities if candidate[1] <= budget]
            with self.subTest(budget=budget):
                if viable:
                    self.assertEqual(exact_admission(states, budget), max(viable))
                else:
                    with self.assertRaises(ValueError):
                        exact_admission(states, budget)

    def test_oldest_breaks_exact_score_and_charge_tie(self):
        grid = ((1, 0, 0, 0),) + ((0,) * 4,) * 3
        state = r2.FlatCountArray.from_grid(grid)
        coarse = state.coarsen()
        budget = r2.charge(state) + r2.charge(coarse)
        self.assertEqual(exact_admission([state, state], budget),
                         (r2.exact_scale_count(state) + r2.exact_scale_count(coarse),
                          budget, (1, 0)))

    def test_only_policy_changes_and_every_admission_fits(self):
        result = run()
        # Check the entire untouched greedy replay against the pinned report,
        # not just the summary. The user-supplied clumped number was the
        # pyramid fallback, not the flat-fallback number.
        path = Path(__file__).resolve().parents[1] / "training/reports/fractal_round3.json"
        pinned = json.loads(path.read_text(encoding="utf-8"))["paired_fallback"]
        self.assertEqual(result["greedy"], pinned["flat"])
        self.assertEqual(result["requested_greedy"]["clumped_exact_pattern_scales"], 49)
        self.assertEqual(result["greedy"]["scores"]["clumped_exact_pattern_scales"], 51)
        self.assertEqual(result["baseline_matches"], {
            "exact_pattern_scales": True,
            "clumped_exact_pattern_scales": False,
            "total_bits": True,
            "mean_bits_per_query": True,
        })
        self.assertEqual(result["configuration"]["stream_order"],
                         pinned["configuration"]["stream_order"])
        self.assertEqual(result["configuration"]["read_weights"], [1] * 5)
        planner = result["planner"]["scores"]
        admission_checks = result["planner"]["admission_checks"]
        self.assertEqual(len(admission_checks), 32)
        self.assertEqual([p["charged_bits"] for p in admission_checks], planner["admission_bits"])
        for entry in admission_checks:
            self.assertLessEqual(entry["charged_bits"], r2.BUDGET)
            self.assertLessEqual(entry["exact_pattern_scales"], (entry["arrival"] + 1) * 5)
            target = entry["target_plan"]
            if target is not None:
                self.assertEqual(entry["charged_bits"], target["planned_bits"])
                self.assertEqual(entry["exact_pattern_scales"], target["planned_exact_pattern_scales"])
                self.assertTrue(all(a <= b for a, b in zip(
                    target["before_levels"], target["target_levels"]
                )))
        self.assertEqual(admission_checks[-1]["exact_pattern_scales"],
                         planner["exact_pattern_scales"])
        self.assertEqual(admission_checks[-1]["charged_bits"], planner["total_bits"])
        for old, new in zip(result["greedy"]["scores"]["allocation"], planner["allocation"]):
            self.assertEqual((new["index"], new["mode"], new["family"]),
                             (old["index"], old["mode"], old["family"]))
        self.assertEqual(sum(p["bits"] for p in planner["allocation"]), planner["total_bits"])
        self.assertEqual(sum(len(p["exact_scales"]) for p in planner["allocation"]),
                         planner["exact_pattern_scales"])
        reads = result["planner"]["reads"]
        self.assertEqual(reads["bits_read"] / reads["query_count"], reads["mean_bits_per_query"])
        # The measured result, including all allocations and traces, repeats;
        # there is intentionally no minimum planner performance threshold.
        self.assertEqual(result, run())


if __name__ == "__main__":
    unittest.main()
