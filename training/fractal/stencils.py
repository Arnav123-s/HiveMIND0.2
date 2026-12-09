"""All translation-unique nonzero 3x3 stencil families on an open grid."""

from dataclasses import dataclass
from functools import lru_cache
from random import Random

from .gf2 import LinearSystem


# x[i+1,j] XOR x[i,j-1] XOR x[i,j+1] = 0.
RULE90_ID = (1 << 0) | (1 << 2) | (1 << 4)


def canonical_offsets(stencil: int) -> tuple[tuple[int, int], ...]:
    """Shift the lexicographically first member of the stencil to (0,0).

    A lower row can extend left of that first member, producing a negative
    column offset. Preserve these signed offsets as the translation key.
    """
    if not 1 <= stencil < 512:
        raise ValueError("stencil must be a nonzero 9-bit mask")
    members = [divmod(i, 3) for i in range(9) if stencil & (1 << i)]
    r0, c0 = members[0]
    return tuple((r - r0, c - c0) for r, c in members)


def canonical_id(stencil: int) -> int:
    """Encode the translation key as the minimum nonnegative 3x3 bit mask.

    A literal topmost-leftmost anchor can entail negative columns, which
    cannot be encoded as a 9-bit row-major mask directly. Translate the
    anchored shape so its minimum column is zero (its topmost row is already
    zero). This reversible mapping preserves the deduplicated identities
    and gives the minimum numeric 9-bit ID over translations of the shape.
    """
    offsets = canonical_offsets(stencil)
    min_col = min(c for _, c in offsets)
    return sum(1 << (r * 3 + c - min_col) for r, c in offsets)


def translated_constraints(
    offsets: tuple[tuple[int, int], ...], L: int
) -> tuple[int, ...]:
    """Return one nonzero equation for every placement wholly inside the grid."""
    min_row, max_row = min(r for r, _ in offsets), max(r for r, _ in offsets)
    min_col, max_col = min(c for _, c in offsets), max(c for _, c in offsets)
    return tuple(
        sum(1 << ((i + r) * L + j + c) for r, c in offsets)
        for i in range(-min_row, L - max_row)
        for j in range(-min_col, L - max_col)
    )


@dataclass(frozen=True)
class StencilFamily:
    """A homogeneous stencil family in its exact free-coordinate basis."""

    L: int
    id: int
    offsets: tuple[tuple[int, int], ...]
    dimension: int
    constraint_masks: tuple[int, ...]
    free_cells: tuple[int, ...]
    cell_masks: tuple[int, ...]

    @classmethod
    def from_id(cls, stencil_id: int, L: int = 16) -> "StencilFamily":
        if L <= 0:
            raise ValueError("grid side length must be positive")
        identifier = canonical_id(stencil_id)
        offsets = canonical_offsets(identifier)
        constraints = translated_constraints(offsets, L)
        system = LinearSystem(L * L)
        for equation in constraints:
            if not system.add(equation, 0):
                raise AssertionError("homogeneous equations cannot conflict")
        free_cells, cell_masks = system.homogeneous_coordinate_masks()
        dimension = L * L - system.rank
        if len(free_cells) != dimension:
            raise AssertionError("rank/nullity mismatch")
        return cls(L, identifier, offsets, dimension, constraints, free_cells, cell_masks)

    def sample(self, rng: Random) -> int:
        """Draw a uniform packed grid; each free-coordinate vector occurs once."""
        vector = rng.getrandbits(self.dimension)
        return sum(
            ((vector & mask).bit_count() & 1) << i
            for i, mask in enumerate(self.cell_masks)
        )


@lru_cache(maxsize=None)
def library(L: int = 16) -> tuple[StencilFamily, ...]:
    """Enumerate all nonzero patterns; deduplicate only by translation."""
    ids = {canonical_id(mask) for mask in range(1, 512)}
    families = [StencilFamily.from_id(mask, L) for mask in sorted(ids)]
    return tuple(sorted(families, key=lambda family: (family.dimension, family.id)))
