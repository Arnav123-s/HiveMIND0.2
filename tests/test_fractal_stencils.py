"""GF2 and translation-complete stencil library checks (stdlib only)."""

from itertools import product
from random import Random
import unittest

from training.fractal.gf2 import LinearSystem, rank
from training.fractal.stencils import (
    RULE90_ID,
    StencilFamily,
    canonical_id,
    canonical_offsets,
    library,
)


class GF2Tests(unittest.TestCase):
    def test_incremental_system_against_exhaustive_assignments(self):
        rng = Random(271828)
        for n in range(1, 8):
            system = LinearSystem(n)
            assignments = set(range(1 << n))
            for _ in range(100):
                mask, y = rng.getrandbits(n), rng.randrange(2)
                expected = {x for x in assignments if (x & mask).bit_count() % 2 == y}
                before = (system._rows.copy(), system._rhs.copy(), system.rank)
                self.assertEqual(system.add(mask, y), bool(expected))
                if expected:
                    assignments = expected
                else:
                    self.assertEqual(before, (system._rows, system._rhs, system.rank))
                self.assertEqual(len(assignments), 1 << (n - system.rank))
                for probe in range(1 << n):
                    values = {(x & probe).bit_count() % 2 for x in assignments}
                    self.assertEqual(system.forced(probe), next(iter(values)) if len(values) == 1 else None)

    def test_bare_rank(self):
        self.assertEqual(rank([]), 0)
        self.assertEqual(rank([0, 0, 0]), 0)
        self.assertEqual(rank([0b110, 0b011, 0b101]), 2)
        self.assertEqual(rank([0b110, 0b111, 0b101]), 3)


class StencilTests(unittest.TestCase):
    def test_library_has_every_translation_class(self):
        families = library()
        all_keys = {canonical_offsets(stencil) for stencil in range(1, 512)}
        self.assertEqual(all_keys, {family.offsets for family in families})
        self.assertLessEqual(len(families), 511)
        self.assertEqual(len(families), len({family.id for family in families}))
        self.assertEqual(
            [(f.dimension, f.id) for f in families],
            sorted((f.dimension, f.id) for f in families),
        )
        for stencil in range(1, 512):
            offsets = canonical_offsets(stencil)
            self.assertEqual(offsets, canonical_offsets(canonical_id(stencil)))
            self.assertEqual(offsets[0], (0, 0))
            # Independently collect every placement of this translation key:
            placements = []
            for i, j in product(range(3), repeat=2):
                members = [(r + i, c + j) for r, c in offsets]
                if all(0 <= r < 3 and 0 <= c < 3 for r, c in members):
                    placements.append(sum(1 << (3 * r + c) for r, c in members))
            self.assertEqual(canonical_id(stencil), min(placements))

    def test_library_basis_spans_and_satisfies_constraints(self):
        for f in library():
            self.assertEqual(len(f.cell_masks), 256)
            self.assertEqual(f.dimension, 256 - rank(f.constraint_masks))
            self.assertEqual(rank(f.cell_masks), f.dimension)
            self.assertEqual(
                [f.cell_masks[i] for i in f.free_cells],
                [1 << k for k in range(f.dimension)],
            )
            for constraint in f.constraint_masks:
                total = 0
                while constraint:
                    bit = constraint & -constraint
                    total ^= f.cell_masks[bit.bit_length() - 1]
                    constraint ^= bit
                self.assertEqual(total, 0)

    def test_rule90_free_boundaries_and_samples(self):
        f = StencilFamily.from_id(RULE90_ID)
        self.assertEqual(f.dimension, 46)
        expected_free = tuple(range(16)) + tuple(
            i * 16 + j for i in range(1, 16) for j in (0, 15)
        )
        self.assertEqual(f.free_cells, expected_free)
        rng = Random(20261209)
        for _ in range(25):
            target = f.sample(rng)
            for i in range(15):
                for j in range(1, 15):
                    left = target >> (16 * i + j - 1)
                    right = target >> (16 * i + j + 1)
                    below = target >> (16 * (i + 1) + j)
                    self.assertEqual((left ^ right ^ below) & 1, 0)


if __name__ == "__main__":
    unittest.main()
