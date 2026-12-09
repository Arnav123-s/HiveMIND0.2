"""Independent state/transition audits of the exact parity-grid learner."""

import unittest

from training.fractal.exhaustive import exhaustive_passed, verify_exhaustive


class ExhaustiveParityTests(unittest.TestCase):
    def test_audited_counts(self):
        for L, states, transitions in ((2, 41, 328), (3, 1035, 18630)):
            with self.subTest(L=L):
                result = verify_exhaustive(L)
                self.assertEqual(result["states"], states)
                self.assertEqual(result["transitions"], transitions)
                self.assertEqual(result["errors"], 0)
                self.assertEqual(result["encode_decode_checks"], states)
                self.assertTrue(exhaustive_passed(result))


if __name__ == "__main__":
    unittest.main()
