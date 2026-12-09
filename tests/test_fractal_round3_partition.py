"""Exact partition codec: independent enumeration and full-size checks."""

import unittest
from itertools import product
from random import Random

from training.fractal.round3_partition import (
    PARTITION_BITS,
    PARTITION_COUNT,
    partition_count,
    rank_partition,
    unrank_partition,
)


def _independent_partitions(rows, columns):
    """Small exhaustive canonical-root enumeration, independent of the codec."""
    for roots in product(*(range(v + 1) for v in range(rows + columns))):
        if any(roots[root] != root for root in roots):
            continue
        blocks = {}
        for v, root in enumerate(roots):
            blocks.setdefault(root, []).append(v)
        if all(
            len(block) == 1 or any(v < rows for v in block)
            and any(v >= rows for v in block)
            for block in blocks.values()
        ):
            yield roots


class TestRound3Partition(unittest.TestCase):
    def test_independent_exhaustive_small_partitions(self):
        for rows in range(5):
            for columns in range(5):
                with self.subTest(rows=rows, columns=columns):
                    expected = set(_independent_partitions(rows, columns))
                    count = partition_count(rows, columns)
                    self.assertEqual(count, len(expected))
                    observed = {
                        unrank_partition(rank, rows, columns) for rank in range(count)
                    }
                    self.assertEqual(observed, expected)
                    for rank in range(count):
                        self.assertEqual(
                            rank_partition(
                                unrank_partition(rank, rows, columns), rows, columns
                            ),
                            rank,
                        )

    def test_full_size_count_and_boundary_ranks(self):
        self.assertEqual(PARTITION_COUNT, 10_153_054_354_133_705_795_859_540)
        self.assertEqual(PARTITION_BITS, 84)
        connected = (0,) * 32
        singletons = tuple(range(32))
        self.assertEqual(unrank_partition(0), connected)
        self.assertEqual(unrank_partition(PARTITION_COUNT - 1), singletons)
        self.assertEqual(rank_partition(connected), 0)
        self.assertEqual(rank_partition(singletons), PARTITION_COUNT - 1)
        for rank in (1, 2, (1 << 83), PARTITION_COUNT - 2, PARTITION_COUNT - 3):
            self.assertEqual(rank_partition(unrank_partition(rank)), rank)

    def test_seeded_full_size_rank_roundtrips(self):
        rng = Random(2026121303)
        for _ in range(1000):
            rank = rng.randrange(PARTITION_COUNT)
            roots = unrank_partition(rank)
            self.assertEqual(rank_partition(roots), rank)
            self.assertTrue(all(0 <= r <= v and roots[r] == r
                                for v, r in enumerate(roots)))
            for root in set(roots):
                block = [v for v, label in enumerate(roots) if label == root]
                self.assertTrue(len(block) == 1 or min(block) < 16 <= max(block))

    def test_invalid_states(self):
        for roots in (
            (0,), (0, 2, 2, 3), (0, 0, 1, 3),
            (0, 0, 2, 3), (0, 1, 2, 2), (0, -1, 2, 3),
        ):
            with self.subTest(roots=roots), self.assertRaises(ValueError):
                rank_partition(roots, 2, 2)
        for rank in (-1, PARTITION_COUNT, 1.5):
            with self.subTest(rank=rank), self.assertRaises(ValueError):
                unrank_partition(rank)
        for rows, columns in ((-1, 1), (2, -1), (2.5, 1)):
            with self.subTest(rows=rows, columns=columns):
                with self.assertRaises(ValueError):
                    partition_count(rows, columns)
                with self.assertRaises(ValueError):
                    rank_partition((), rows, columns)
                with self.assertRaises(ValueError):
                    unrank_partition(0, rows, columns)


if __name__ == "__main__":
    unittest.main()
