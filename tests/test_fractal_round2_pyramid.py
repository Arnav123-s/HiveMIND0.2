"""Independent direct-count checks of the round-2 packed primitives."""

import random
import unittest

from training.fractal.round2_pyramid import (
    CountPyramid2D,
    FactoredParityPyramid,
    factored_bits,
    parity_generators,
    pyramid2d_bits,
)


def direct(grid, y, x, h, w):
    return sum(sum(row[x:x + w]) for row in grid[y:y + h])


class Round2PyramidTests(unittest.TestCase):
    def test_fixed_costs_include_gauge_and_reserved_bit(self):
        self.assertEqual([pyramid2d_bits(16, l) for l in range(5)], [427, 235, 91, 31, 10])
        self.assertEqual([factored_bits(16, l) for l in range(5)], [57, 42, 27, 16, 9])
        # Width is charged independently of numerical payload's leading zeros.
        self.assertEqual(CountPyramid2D.from_grid([[0] * 16 for _ in range(16)]).bits, 427)
        self.assertEqual(FactoredParityPyramid.from_generators([0] * 16, [0] * 16).bits, 57)

    def test_2d_roundtrips_and_coarsening(self):
        rng = random.Random(1909)
        for size in (1, 2, 4, 16, 32, 64):
            grids = (
                tuple(tuple(rng.getrandbits(1) for _ in range(size)) for _ in range(size)),
                tuple((0,) * size for _ in range(size)),
                tuple((1,) * size for _ in range(size)),
            )
            for grid in grids:
                p = CountPyramid2D.from_grid(grid)
                self.assertEqual(type(p)(size, 0, p.payload).to_grid(), grid)
                for l in range(size.bit_length()):
                    self.assertEqual(p.level, l)
                    self.assertLess(p.payload, 1 << p.bits)
                    for block_size in (1 << l, size):
                        scale = block_size.bit_length() - 1
                        decoded = p.level_grid(scale)
                        for y in range(0, size, block_size):
                            for x in range(0, size, block_size):
                                expected = direct(grid, y, x, block_size, block_size)
                                n, reads = p.query(y, x, block_size)
                                self.assertEqual(n, expected)
                                self.assertEqual(decoded[y // block_size][x // block_size], expected)
                                self.assertGreater(reads, 0)
                                self.assertLessEqual(reads, p.bits)
                    if l + 1 < size.bit_length():
                        child = p.coarsen()
                        self.assertEqual(child.payload, p.payload & ((1 << child.bits) - 1))
                        p = child
        with self.assertRaises(ValueError):
            p.coarsen()
        with self.assertRaises(ValueError):
            p.query(0, 0, 1)
        with self.assertRaises(ValueError):
            p.to_grid()

    def test_sieve_all_2x2_patterns_and_nonlocal_identity(self):
        for bits in range(16):
            grid = tuple(tuple((bits >> (2 * y + x)) & 1 for x in range(2)) for y in range(2))
            expected = bits.bit_count() % 2 == 0
            generators = parity_generators(grid)
            self.assertEqual(generators is not None, expected)
            if expected:
                r, c = generators
                self.assertEqual(r[0], 0)
                self.assertEqual(tuple(tuple(a ^ b for b in c) for a in r), grid)
            else:
                with self.assertRaises(ValueError):
                    FactoredParityPyramid.from_grid(grid)
        rng = random.Random(9807)
        for _ in range(100):
            grid = tuple(tuple(rng.getrandbits(1) for _ in range(4)) for _ in range(4))
            every_2_by_2 = all(
                grid[a][b] ^ grid[a][d] ^ grid[c][b] ^ grid[c][d] == 0
                for a in range(4) for c in range(a + 1, 4)
                for b in range(4) for d in range(b + 1, 4)
            )
            self.assertEqual(parity_generators(grid) is not None, every_2_by_2)

    def test_factored_roundtrips_rectangles_and_coarsening(self):
        rng = random.Random(283)
        for size in (1, 2, 4, 16, 32):
            for _ in range(4):
                r, c = tuple(rng.getrandbits(1) for _ in range(size)), tuple(
                    rng.getrandbits(1) for _ in range(size))
                grid = tuple(tuple(a ^ b for b in c) for a in r)
                f = FactoredParityPyramid.from_generators(r, c)
                self.assertEqual(f, FactoredParityPyramid.from_grid(grid))
                # Equivalent gauge must produce the same physical bit payload.
                self.assertEqual(f, FactoredParityPyramid.from_generators(
                    tuple(a ^ 1 for a in r), tuple(b ^ 1 for b in c)))
                self.assertEqual(type(f)(size, 0, f.payload).to_grid(), grid)
                for l in range(size.bit_length()):
                    self.assertLess(f.payload, 1 << f.bits)
                    block_size = 1 << l
                    for y in range(0, size, block_size):
                        for x in range(0, size, block_size):
                            self.assertEqual(f.query(y, x, block_size)[0],
                                             direct(grid, y, x, block_size, block_size))
                    for _ in range(30):
                        y, x = rng.randrange(size // block_size), rng.randrange(size // block_size)
                        h, w = rng.randint(1, size // block_size - y), rng.randint(1, size // block_size - x)
                        y, x, h, w = (v * block_size for v in (y, x, h, w))
                        count, reads = f.rectangle_count(y, x, h, w)
                        self.assertEqual(count, direct(grid, y, x, h, w))
                        self.assertLessEqual(reads, f.bits)
                    if l + 1 < size.bit_length():
                        f = f.coarsen()
        with self.assertRaises(ValueError):
            f.coarsen()
        with self.assertRaises(ValueError):
            f.query(0, 0, 1)
        with self.assertRaises(ValueError):
            f.generators()

    def test_field_reads_include_missing_child_recovery(self):
        p = CountPyramid2D.from_grid([[1] * 16 for _ in range(16)])
        self.assertEqual(p.query(0, 0, 16), (256, 9))
        self.assertEqual(p.query(0, 0, 8), (64, 7))
        self.assertEqual(p.query(0, 0, 1), (1, 1))
        self.assertEqual(p.query(15, 15, 1), (1, 9 + 3 * (7 + 5 + 3 + 1)))
        f = FactoredParityPyramid.from_generators([0] * 16, [1] * 16)
        self.assertEqual(f.query(0, 0, 16), (256, 9))
        self.assertEqual(f.query(0, 0, 1), (1, 1))
        self.assertEqual(f.query(15, 15, 1), (1, 28))
        self.assertEqual(f.row_count(0, 1), (0, 0))
        # Dyadic cover of [8,16) reads the root and left 8 count, no leaves.
        self.assertEqual(f.col_count(8, 8), (8, 9))
        # Cover [0,3): stored parent 0..2 plus stored leaf at index 2.
        self.assertEqual(f.interval_count(1, 0, 3), (3, 3))


if __name__ == "__main__":
    unittest.main()
