"""Local unit checks; exhaustive transition auditing is run separately."""

import unittest

from training.fractal.parity import ParityLearner


class TestParityLearner(unittest.TestCase):
    def test_cycle_is_forced_and_rejects_without_mutation(self):
        learner = ParityLearner(2)
        self.assertIsNone(learner.forced(1, 1))
        self.assertTrue(learner.accept(0, 0, 1))
        self.assertTrue(learner.accept(0, 1, 0))
        self.assertTrue(learner.accept(1, 0, 0))
        self.assertEqual(learner.forced(1, 1), 1)
        before = learner.copy()
        self.assertFalse(learner.accept(1, 1, 0))
        self.assertEqual(vars(learner), vars(before))
        self.assertTrue(learner.accept(1, 1, 1))
        self.assertEqual(vars(learner), vars(before))
        self.assertEqual(learner.forced(0, 0), 1)
        self.assertEqual(learner.forced(0, 1), 0)
        self.assertEqual(learner.forced(1, 0), 0)

    def test_canonical_encoding_independent_of_commitment_order(self):
        first, second = ParityLearner(3), ParityLearner(3)
        edges = [(2, 2, 1), (1, 1, 0), (2, 1, 1), (0, 0, 0)]
        for edge in edges:
            self.assertTrue(first.accept(*edge))
        for edge in reversed(edges):
            self.assertTrue(second.accept(*edge))
        code = first.encode()
        self.assertEqual(code, second.encode())
        self.assertEqual(code, (0, 2, 3, 0, 2, 2))
        decoded = ParityLearner.decode(3, code)
        self.assertEqual(decoded.encode(), code)
        for i in range(3):
            for j in range(3):
                self.assertEqual(decoded.forced(i, j), first.forced(i, j))
        self.assertTrue(decoded.accept(2, 0, 0))
        self.assertIsNone(first.forced(2, 0))

    def test_invalid_codes_not_silently_interpreted(self):
        for code in [(0, 2, 4), (1, 2, 4, 6), (0, 0, 4, 6),
                     (0, 2, 2, 4), (0, 2, 7, 6), (0, 2, 4, -1)]:
            with self.subTest(code=code), self.assertRaises(ValueError):
                ParityLearner.decode(2, code)

    def test_merging_nontrivial_components_preserves_all_constraints(self):
        learner = ParityLearner(4)
        edges = [(0, 0, 0), (1, 0, 1), (2, 2, 1), (3, 2, 0), (3, 3, 1)]
        for edge in edges:
            self.assertTrue(learner.accept(*edge))
        # Larger component on the column side forces a size-based root swap.
        self.assertTrue(learner.accept(1, 2, 1))
        for i, j, y in edges:
            self.assertEqual(learner.forced(i, j), y)
        self.assertEqual(learner.forced(0, 3), 1)


if __name__ == "__main__":
    unittest.main()
