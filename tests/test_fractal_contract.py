"""End-to-end acceptance contract with the fixed, predeclared seeds.

This test intentionally executes all L=4 transitions and 200 discovery
trials (a few seconds on a CPU) instead of treating the checked-in JSON as
proof that the current implementation still works.
"""
import unittest

from training.fractal.experiment import run_part1


class FractalContractTests(unittest.TestCase):
    def test_all_fixed_acceptance_lines(self):
        part1 = run_part1()
        self.assertTrue(part1["passed"], part1["discrepancies"])
        self.assertEqual(
            [(r["states"], r["transitions"], r["errors"]) for r in part1["exhaustive"]],
            [(41, 328, 0), (1035, 18630, 0), (42785, 1369120, 0)],
        )

        # As in the experiment runner, later parts do not run on a Part 1 miss.
        from training.fractal.discovery import run_suites
        from training.fractal.spotchecks import spotcheck_results

        discovery = run_suites()
        self.assertEqual(len(discovery["structured"]["trials"]), 100)
        self.assertEqual(len(discovery["noise"]["trials"]), 100)
        self.assertTrue(discovery["passed"], discovery["pass_lines"])
        checks = spotcheck_results()
        self.assertTrue(checks["passed"], checks)


if __name__ == "__main__":
    unittest.main()
