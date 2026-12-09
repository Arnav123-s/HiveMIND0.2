"""Local machine semantics and scoring checks (no 200-trial suite in pytest)."""

import unittest
from random import Random

from training.fractal.discovery import (
    DiscoveryLearner,
    RawCommitmentTable,
    SURPLUS_THRESHOLD,
    evaluate_pass_lines,
    locked_state_bits,
    raw_state_bits,
    run_trial,
)
from training.fractal.stencils import RULE90_ID, StencilFamily


class TestRawCommitmentTable(unittest.TestCase):
    def test_raw_only_forces_explicit_values_and_rejects_conflicts(self):
        table = RawCommitmentTable(4)
        self.assertEqual(table.state_bits, 0)
        self.assertTrue(table.accept(3, 1))
        self.assertEqual(table.state_bits, 3)  # ceil(log2 C(4,1)) + 1
        self.assertEqual(table.forced(3), 1)
        self.assertIsNone(table.forced(0))
        self.assertTrue(table.accept(3, 1))
        before = table.values.copy()
        self.assertFalse(table.accept(3, 0))
        self.assertEqual(table.values, before)
        self.assertEqual(table.state_bits, 3)

    def test_enumerative_charge(self):
        self.assertEqual(raw_state_bits(256, 256), 256)
        self.assertEqual(locked_state_bits(256, 46), 231)


class TestDiscoveryLearner(unittest.TestCase):
    def test_kill_candidate_not_correction(self):
        zero = StencilFamily.from_id(1)
        learner = DiscoveryLearner((zero,))
        self.assertTrue(learner.accept(0, 1))
        self.assertEqual(learner.alive_mask, 0)
        self.assertIsNone(learner.surplus(0))
        self.assertEqual(learner.raw_commitments, [(0, 1)])
        self.assertTrue(learner.accept(0, 1))
        self.assertFalse(learner.accept(0, 0))
        self.assertTrue(learner.accept(10, 0))
        self.assertEqual(learner.raw_commitments, [(0, 1), (10, 0)])
        self.assertIsNone(learner.locked_family)
        self.assertEqual(learner.forced(0), 1)
        self.assertIsNone(learner.forced(1))

    def test_surplus_counts_distinct_commitments_and_lock_rejects_no_mutation(self):
        zero = StencilFamily.from_id(1)
        other = StencilFamily.from_id(RULE90_ID)
        learner = DiscoveryLearner((other, zero))
        # Dimension ordering, not caller ordering, determines which survivor
        # can lock. Zero-dimensional homogeneous family forces every 0 bit.
        for cell in range(SURPLUS_THRESHOLD - 1):
            self.assertTrue(learner.accept(cell, 0))
        self.assertEqual(learner.surplus(0), SURPLUS_THRESHOLD - 1)
        self.assertIsNone(learner.locked_family)
        self.assertTrue(learner.accept(0, 0))
        self.assertIsNone(learner.locked_family)
        self.assertTrue(learner.accept(SURPLUS_THRESHOLD - 1, 0))
        self.assertEqual(learner.locked_family.id, zero.id)
        self.assertEqual(learner.rank, 0)
        self.assertEqual(learner.basis_commitments, [])
        self.assertEqual(learner.raw_commitments, [])
        self.assertEqual(learner.candidate_systems, [])
        self.assertEqual(learner.post_lock_bits, 15)
        before = (learner.rank, learner.basis_commitments.copy(), learner.forced(100))
        self.assertFalse(learner.accept(100, 1))
        self.assertEqual(
            (learner.rank, learner.basis_commitments, learner.forced(100)), before
        )
        self.assertTrue(learner.accept(100, 0))

    def test_rule90_lock_replays_independent_basis(self):
        rule90 = StencilFamily.from_id(RULE90_ID)
        learner = DiscoveryLearner((rule90,))
        target = rule90.sample(Random(123))
        free = list(rule90.free_cells)
        order = free + [cell for cell in range(256) if cell not in free]
        for cell in order[:65]:
            self.assertTrue(learner.accept(cell, (target >> cell) & 1))
        self.assertEqual(learner.locked_family.id, RULE90_ID)
        self.assertEqual(learner.rank, 46)
        self.assertEqual([cell for cell, _ in learner.basis_commitments], free)
        for cell in range(256):
            self.assertEqual(learner.forced(cell), (target >> cell) & 1)
        contradiction = (target >> order[65]) & 1 ^ 1
        before = learner.basis_commitments.copy()
        self.assertFalse(learner.accept(order[65], contradiction))
        self.assertEqual(learner.rank, 46)
        self.assertEqual(learner.basis_commitments, before)
        self.assertEqual(learner.post_lock_bits, 231)

    def test_trial_counts_only_unseen_predictions(self):
        zero = StencilFamily.from_id(1)
        result = run_trial(0, list(range(256)), (zero,))
        self.assertEqual(result["c_lock_time"], 19)
        self.assertEqual(result["c_at_lock_predictions"], 237)
        self.assertEqual(result["c_forced_predictions"], 237)
        self.assertEqual(result["c_correct_predictions"], 237)
        self.assertEqual(result["c_accuracy_percent"], 100.0)
        self.assertEqual(result["c_peak_post_lock_bits"], 15)
        self.assertEqual(result["b_accepted"], 256)
        self.assertEqual(result["c_accepted"], 256)
        self.assertEqual(result["a_accepted"], 256)
        with self.assertRaises(ValueError):
            run_trial(0, [0] * 256, (zero,))

    def test_no_lock_is_not_a_prediction_success(self):
        zero = StencilFamily.from_id(1)
        result = run_trial(1, list(range(256)), (zero,))
        self.assertIsNone(result["c_lock_time"])
        self.assertIsNone(result["c_accuracy_percent"])
        self.assertEqual(result["c_forced_predictions"], 0)
        self.assertEqual(result["c_rejections"], 0)
        self.assertIsNone(result["c_peak_post_lock_bits"])
        lines = evaluate_pass_lines([result], [result])
        self.assertTrue(lines["structured_zero_rejections"])
        self.assertFalse(lines["structured_predictions_accuracy_and_timely_lock"])
        self.assertFalse(lines["structured_peak_post_lock_bits"])
        self.assertTrue(lines["noise_zero_false_locks"])


if __name__ == "__main__":
    unittest.main()
