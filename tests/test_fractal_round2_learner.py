"""Factored parity learner: semantic, packed-state and measurement checks."""

import unittest

from training.fractal.parity import ParityLearner
from training.fractal.round2_learner import (
    COMMITMENT_BITS,
    COMMITMENT_MASK,
    FactoredParityLearner,
    FlatParityLearner,
    L,
    ROOT_OFFSETS,
    ROOT_WIDTHS,
    run,
    state_sizes,
)
from training.fractal.round2_pyramid import FactoredParityPyramid


class TestRound2Learner(unittest.TestCase):
    def test_persistent_state_bits_and_fields(self):
        sizes = state_sizes()
        self.assertEqual(sum(ROOT_WIDTHS), COMMITMENT_BITS)
        self.assertEqual(COMMITMENT_BITS, 129)
        self.assertEqual(sizes["flat"]["total_persistent_bits"], 160)
        self.assertEqual(sizes["factored"]["total_persistent_bits"], 186)
        self.assertEqual(sizes["factored"]["generator_bits"], 57)
        self.assertEqual(sizes["flat"]["generator_bits"], 31)
        self.assertEqual(sizes["factored"]["glue_bits"], 0)
        self.assertEqual(sizes["independent_fixed_width_connectivity_lower_bound_bits"], 84)
        self.assertFalse(sizes["claim_met"])

        for machine in (FlatParityLearner(), FactoredParityLearner()):
            # No hidden per-instance dictionary or other persistent fields.
            self.assertFalse(hasattr(machine, "__dict__"))
            self.assertEqual(machine.__slots__, ())
            self.assertEqual(type(machine).__base__.__slots__, ("_payload",))
            for edge in ((0, 8, 1), (3, 8, 0), (9, 12, 1), (3, 12, 1)):
                self.assertTrue(machine.accept(*edge))
            self.assertLess(machine.payload, 1 << machine.persistent_bits)

            # Decode commitment fields directly from the one packed integer.
            root_word = machine.payload & COMMITMENT_MASK
            roots = tuple(
                (root_word >> offset) & ((1 << width) - 1)
                for offset, width in zip(ROOT_OFFSETS, ROOT_WIDTHS)
            )
            self.assertEqual(roots, tuple(entry // 2 for entry in machine.encode()))
            values = machine.generators()
            self.assertEqual(values[0], 0)
            self.assertTrue(all(values[v] == 0 for v, root in enumerate(roots) if v == root))
            gen_word = machine.payload >> COMMITMENT_BITS
            if isinstance(machine, FactoredParityLearner):
                pyramid = FactoredParityPyramid(L, 0, gen_word)
                self.assertEqual(tuple(sum(pyramid.generators(), ())), values)
            else:
                self.assertEqual(gen_word, sum(values[i] << (i - 1) for i in range(1, 2 * L)))

            # A copy with *only* the payload restored is a complete machine.
            restored = object.__new__(type(machine))
            restored._payload = machine.payload
            self.assertEqual(restored.encode(), machine.encode())
            self.assertEqual(restored.rectangle_count(1, 3, 9, 7),
                             machine.rectangle_count(1, 3, 9, 7))
            self.assertEqual(restored.accept(1, 1, 1), machine.accept(1, 1, 1))
            self.assertEqual(restored.payload, machine.payload)

    def test_component_flips_preserve_all_prior_commitments(self):
        flat = FlatParityLearner()
        factored = FactoredParityLearner()
        original = ParityLearner(L)
        # Create, merge and flip nontrivial components, then test cycles.
        edges = [
            (9, 9, 1), (10, 9, 0), (9, 8, 0),
            (2, 12, 1), (3, 12, 0), (2, 8, 1),
            (0, 15, 1), (0, 9, 1),
            (3, 8, 1), (3, 8, 0), (10, 12, 1),
        ]
        accepted = []
        for edge in edges:
            expected = original.accept(*edge)
            if expected:
                accepted.append(edge)
            for machine in (flat, factored):
                before = machine.payload
                self.assertEqual(machine.accept(*edge), expected)
                if not expected:
                    self.assertEqual(machine.payload, before)
                self.assertEqual(machine.encode(), original.encode())
                for i in range(L):
                    for j in range(L):
                        self.assertEqual(machine.forced(i, j), original.forced(i, j))
                for i, j, y in accepted:
                    self.assertEqual(machine.rectangle_count(i, j, 1, 1), y)

    def test_rectangle_counts_of_witness_not_assertions_about_free_cells(self):
        machine = FactoredParityLearner()
        self.assertEqual(machine.rectangle_count(0, 0, L, L), 0)
        self.assertIsNone(machine.forced(1, 1))
        self.assertTrue(machine.accept(15, 1, 1))
        self.assertTrue(machine.accept(2, 8, 1))
        self.assertTrue(machine.accept(15, 4, 0))
        expected = machine.generators()
        for rectangle in ((0, 0, L, L), (1, 3, 11, 9), (0, 5, 13, 11), (15, 1, 1, 1)):
            r, c, h, w = rectangle
            direct = sum(
                expected[i] ^ expected[L + j]
                for i in range(r, r + h) for j in range(c, c + w)
            )
            self.assertEqual(machine.rectangle_count(*rectangle), direct)

    def test_seeded_audit_smoke(self):
        results = run(commitment_count=1000, rectangle_states=30, rectangles_per_state=5)
        self.assertTrue(results["checks_passed"])
        self.assertEqual(results["commitments"]["flat_factored_decisions_matching"], 1000)
        self.assertEqual(results["rectangles"]["factored_counts_matching"], 150)
        self.assertGreater(results["rectangles"]["fully_connected_states"], 0)
        self.assertGreater(results["rectangles"]["partly_connected_states"], 0)
        self.assertFalse(results["claim_met"])

    def test_bad_commitment_and_rectangle_inputs(self):
        for machine in (FlatParityLearner(), FactoredParityLearner()):
            before = machine.payload
            with self.assertRaises(IndexError):
                machine.accept(-1, 0, 0)
            with self.assertRaises(ValueError):
                machine.accept(0, 0, 3)
            with self.assertRaises(ValueError):
                machine.rectangle_count(15, 0, 2, 1)
            with self.assertRaises(ValueError):
                machine.rectangle_count(0, 0, 1, 0)
            self.assertEqual(machine.payload, before)


if __name__ == "__main__":
    unittest.main()
