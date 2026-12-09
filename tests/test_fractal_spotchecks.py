import unittest

from training.fractal.spotchecks import (
    direct_rank,
    dyadic_monomial_masks,
    parity_tensor_basis,
    spotcheck_results,
    stencil_constraints,
)


class TestDirectRank(unittest.TestCase):
    def test_small_rank_with_dependencies(self):
        self.assertEqual(direct_rank(iter(())), 0)
        self.assertEqual(direct_rank([0, 1, 2, 3, 4, 6]), 3)
        self.assertEqual(direct_rank([0b1000, 0b1010, 0b0010]), 2)

    def test_translated_parity_stencil_constraints(self):
        self.assertEqual(
            stencil_constraints(2, ((0, 0), (0, 1), (1, 0), (1, 1))),
            (0b1111,),
        )
        # There are four translated 2x2 constraints on a 3x3 grid.
        masks = stencil_constraints(3, ((1, -2), (1, -1), (2, -2), (2, -1)))
        self.assertEqual(len(masks), 4)
        self.assertEqual(direct_rank(masks), 4)
        self.assertTrue(all(mask.bit_count() == 4 for mask in masks))


class TestSpotchecks(unittest.TestCase):
    def test_reed_muller_vectors(self):
        masks = dyadic_monomial_masks(2, 2)
        self.assertEqual(masks, (0b1111, 0b1010, 0b1100, 0b1000))
        self.assertEqual(direct_rank(masks), 4)

    def test_tensor_basis(self):
        self.assertEqual(parity_tensor_basis(1), (0b1001, 0b1010, 0b1100))
        basis = parity_tensor_basis(2)
        self.assertEqual(len(basis), 9)
        self.assertTrue(all(mask.bit_length() <= 16 for mask in basis))
        self.assertTrue(all(mask.bit_count() == 4 for mask in basis))
        self.assertEqual(direct_rank(basis), 9)
        # A product vector has even parity in each dyadic 2x2 block.
        masks = [0b11 | (0b11 << 4), (0b11 | (0b11 << 4)) << 2,
                 (0b11 | (0b11 << 4)) << 8, (0b11 | (0b11 << 4)) << 10]
        self.assertTrue(all((v & mask).bit_count() % 2 == 0
                            for v in basis for mask in masks))

    def test_fixed_spot_checks(self):
        results = spotcheck_results()
        rows = results["stencil_families"]
        self.assertEqual([r["dimension"] for r in rows], [31, 46, 60])
        self.assertEqual([r["rank"] for r in rows], [225, 210, 196])
        self.assertEqual([r["dimension"] for r in results["reed_muller"]], [37, 93])
        self.assertEqual(results["tensor_stack"]["dimension"], 81)
        self.assertLessEqual(abs(results["log2_binomial"]["value"] - 170.0), 0.5)
        self.assertTrue(results["passed"])


if __name__ == "__main__":
    unittest.main()
