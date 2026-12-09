import unittest

from training.fractal.counting import (
    AUDITED_MINIMUM_BITS,
    ceil_log2,
    compatible_family_count,
    complete_learner_bits,
    counting_results,
    majority_anchor_decode,
    majority_anchor_encode,
    majority_anchor_results,
)


class TestCompatibleFamilyCounting(unittest.TestCase):
    def test_recurrence_and_bits(self):
        for n in range(17):
            self.assertEqual(compatible_family_count(n, 0), 1)
            self.assertEqual(compatible_family_count(0, n), 1)
        for a in range(6):
            for b in range(6):
                self.assertEqual(compatible_family_count(a, b),
                                 compatible_family_count(b, a))
        self.assertEqual(compatible_family_count(1, 1), 3)
        for L, expected in ((2, 41), (3, 1035), (4, 42785)):
            self.assertEqual(compatible_family_count(L, L), expected)
        self.assertEqual({L: complete_learner_bits(L) for L in AUDITED_MINIMUM_BITS},
                         {2: 6, 3: 11, 4: 16, 5: 22, 8: 42, 16: 105})
        self.assertTrue(all(row["passed"] for row in counting_results()))

    def test_ceil_log2_exact(self):
        self.assertEqual(ceil_log2(1), 0)
        for k in (1, 64, 100, 105):
            self.assertEqual(ceil_log2(1 << k), k)
            self.assertEqual(ceil_log2((1 << k) + 1), k + 1)
        with self.assertRaises(ValueError):
            ceil_log2(0)
        with self.assertRaises(ValueError):
            compatible_family_count(-1, 1)


class TestMajorityAnchor(unittest.TestCase):
    def test_examples(self):
        # x_center=1 but majority=0; the two contrasts are 1, 1.
        self.assertEqual(majority_anchor_encode(0b010, 3), (0, 0b11))
        self.assertEqual(majority_anchor_decode(0, 0b11, 3), 0b010)
        # x_center=0 but majority=1; the same contrasts distinguish
        # these complements only with the majority bit.
        self.assertEqual(majority_anchor_encode(0b101, 3), (1, 0b11))
        self.assertEqual(majority_anchor_decode(1, 0b11, 3), 0b101)
        for b in (3, 9, 25):
            self.assertEqual(majority_anchor_encode(0, b), (0, 0))
            self.assertEqual(majority_anchor_encode((1 << b) - 1, b), (1, 0))

    def test_property(self):
        results = majority_anchor_results()
        self.assertEqual([row["samples"] for row in results], [8, 512, 200_000])
        self.assertTrue(all(row["passed"] and row["errors"] == 0 for row in results))
        # Check that the full code space also round-trips at the small widths.
        for b in (3, 9):
            for majority in (0, 1):
                for contrasts in range(1 << (b - 1)):
                    block = majority_anchor_decode(majority, contrasts, b)
                    self.assertEqual(majority_anchor_encode(block, b),
                                     (majority, contrasts))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            majority_anchor_encode(0, 2)
        with self.assertRaises(ValueError):
            majority_anchor_encode(8, 3)
        with self.assertRaises(ValueError):
            majority_anchor_decode(0, 4, 3)
        with self.assertRaises(ValueError):
            majority_anchor_decode(2, 1, 3)


if __name__ == "__main__":
    unittest.main()
