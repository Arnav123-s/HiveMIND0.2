"""Exact, integer-bit-vector Gaussian elimination over F2."""

from collections.abc import Iterable


def rank(vectors: Iterable[int]) -> int:
    """Return the binary row rank, without constructing a dense matrix."""
    pivots: dict[int, int] = {}
    for vector in vectors:
        if vector < 0:
            raise ValueError("bit vectors must be nonnegative integers")
        while vector:
            pivot = vector.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = vector
                break
            vector ^= pivots[pivot]
    return len(pivots)


class LinearSystem:
    """Incremental affine constraints over `dimension` binary coordinates.

    Integers encode the coefficient masks. The highest nonzero coefficient
    of each stored row is its pivot; a pivot is never changed after insertion.
    A rejected (inconsistent) row does not alter any stored row or RHS.
    """

    def __init__(self, dimension: int):
        if dimension < 0:
            raise ValueError("dimension must be nonnegative")
        self.dimension = dimension
        self.rank = 0
        self._rows = [0] * dimension
        self._rhs = [0] * dimension

    def _check_mask(self, mask: int) -> None:
        if mask < 0 or mask.bit_length() > self.dimension:
            raise ValueError("coefficient mask is outside the coordinate space")

    def add(self, mask: int, y: int) -> bool:
        """Accept a constraint if consistent, rejecting without mutation."""
        self._check_mask(mask)
        if y not in (0, 1):
            raise ValueError("constraint value must be 0 or 1")
        rows, rhs = self._rows, self._rhs
        while mask:
            pivot = mask.bit_length() - 1
            row = rows[pivot]
            if not row:
                rows[pivot] = mask
                rhs[pivot] = y
                self.rank += 1
                return True
            mask ^= row
            y ^= rhs[pivot]
        return y == 0

    def forced(self, mask: int) -> int | None:
        """Return the unique value of a linear form, or None if it is free."""
        self._check_mask(mask)
        rows, rhs = self._rows, self._rhs
        y = 0
        while mask:
            pivot = mask.bit_length() - 1
            row = rows[pivot]
            if not row:
                return None
            mask ^= row
            y ^= rhs[pivot]
        return y

    def homogeneous_coordinate_masks(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return (free coordinates, each coordinate's mask in that basis).

        Only defined for the homogeneous system, as masks themselves do not
        encode affine offsets. Free variables are ordered by their original
        index. The triangular echelon rows have highest-index pivots, so
        substitution proceeds in ascending original index.
        """
        if any(self._rhs):
            raise ValueError("coordinate masks require a homogeneous system")
        free_cells: list[int] = []
        cell_masks: list[int] = []
        for i, row in enumerate(self._rows):
            if not row:
                cell_masks.append(1 << len(free_cells))
                free_cells.append(i)
            else:
                coefficients = row ^ (1 << i)
                mask = 0
                while coefficients:
                    lowest = coefficients & -coefficients
                    mask ^= cell_masks[lowest.bit_length() - 1]
                    coefficients ^= lowest
                cell_masks.append(mask)
        return tuple(free_cells), tuple(cell_masks)
