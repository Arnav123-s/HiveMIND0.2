"""State layout and exact semantics of the ranked learner."""
import unittest

from training.fractal.round2_learner import FlatParityLearner, L
from training.fractal.round3_learner import (
    PARTITION_BITS, PARTITION_COUNT, PARTITION_MASK, RankedParityLearner,
    audit_commitments, commitment_streams, run,
)


class TestRankedLearner(unittest.TestCase):
    def test_payload_only(self):
        machine = RankedParityLearner()
        self.assertEqual(PARTITION_COUNT, 10_153_054_354_133_705_795_859_540)
        self.assertEqual(PARTITION_BITS, 84)
        self.assertEqual(machine.persistent_bits, 115)
        self.assertEqual(machine.__slots__, ("_payload",))
        self.assertFalse(hasattr(machine, "__dict__"))
        for edge in ((9, 9, 1), (10, 9, 0), (2, 12, 1), (2, 9, 0)):
            self.assertTrue(machine.accept(*edge))
        self.assertLess(machine.payload, 1 << 115)
        self.assertLess(machine.payload & PARTITION_MASK, PARTITION_COUNT)
        restored = object.__new__(RankedParityLearner)
        restored._payload = machine.payload
        self.assertEqual(restored.encode(), machine.encode())
        self.assertEqual(restored.rectangle_count(1, 2, 10, 9),
                         machine.rectangle_count(1, 2, 10, 9))
        self.assertEqual(restored.accept(0, 15, 1), machine.accept(0, 15, 1))
        self.assertEqual(restored.payload, machine.payload)

    def test_prior_commitments_survive(self):
        ranked, flat = RankedParityLearner(), FlatParityLearner()
        edges = [
            (9, 9, 1), (10, 9, 0), (9, 8, 0), (2, 12, 1), (3, 12, 0),
            (2, 8, 1), (0, 15, 1), (0, 9, 1), (3, 8, 1), (3, 8, 0),
            (10, 12, 1),
        ]
        accepted = []
        for edge in edges:
            before = ranked.payload
            a, b = flat.accept(*edge), ranked.accept(*edge)
            self.assertEqual(a, b)
            if b:
                accepted.append(edge)
            else:
                self.assertEqual(ranked.payload, before)
            self.assertEqual(ranked.encode(), flat.encode())
            for i, j, y in accepted:
                self.assertEqual(ranked.forced(i, j), y)
                self.assertEqual(ranked.rectangle_count(i, j, 1, 1), y)
            for i in range(L):
                for j in range(L):
                    self.assertEqual(ranked.forced(i, j), flat.forced(i, j))

    def test_seeded_audit_smoke(self):
        result = run(6, 100, 30, 10, timing=False)
        self.assertTrue(result["commitments"]["passed"])
        self.assertEqual(result["commitments"]["decisions_matching"], 600)
        self.assertTrue(result["rectangles"]["passed"])
        self.assertEqual(result["rectangles"]["counts_matching"], 300)
        self.assertEqual(result["rectangles"]["distinct_canonical_states"], 30)
        self.assertGreater(result["rectangles"]["fully_connected_states"], 0)
        self.assertGreater(result["rectangles"]["partly_connected_states"], 0)

    def test_long_trajectory_audit(self):
        result = audit_commitments(commitment_streams(1, 300))
        self.assertTrue(result["passed"])
        self.assertEqual(result["decisions_matching"], 300)

    def test_invalid_inputs_dont_mutate(self):
        ranked = RankedParityLearner()
        start = ranked.payload
        for edge in ((-1, 0, 0), (16, 0, 0), (0, 16, 0)):
            with self.assertRaises(IndexError):
                ranked.accept(*edge)
        with self.assertRaises(ValueError):
            ranked.accept(0, 0, 2)
        with self.assertRaises(ValueError):
            ranked.rectangle_count(15, 0, 2, 1)
        self.assertEqual(ranked.payload, start)


if __name__ == "__main__":
    unittest.main()
