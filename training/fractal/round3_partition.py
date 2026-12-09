"""Enumerative codec for unsigned components of a bipartite commitment graph.

Every component is a singleton or contains at least one vertex of each
colour.  Labelling vertices with their component minimum gives the same
unsigned root representation as the round-2 learner (rows first, zero-based).

Let D(r, c) be the number of such partitions of r row and c column labels.
The component containing the least row is either that row alone or a mixed
component with a rows and b columns.  Choosing the other a-1 rows and the b
columns, then partitioning the remaining labels, gives

    D(r, c) = D(r-1, c) + sum(C(r-1,a-1) C(c,b) D(r-a,c-b)),

    1 <= a <= r, 1 <= b <= c; D(r,0) = D(0,c) = 1.

Each distinct choice contributes a disjoint, contiguous rank interval.
The order is descending (a,b), followed by the singleton-row choice.
Within a size pair use lexicographic combination ranks (row subset first,
column subset second), then the residual partition rank as the least
significant digit.  Thus a fully connected partition has rank 0 and the
all-singleton partition has rank D(r,c)-1.

Only dimension-dependent combinatorial tables are shared.  No partition,
root list, or decoded learner state is retained by this codec.
"""

from __future__ import annotations

from bisect import bisect_right
from functools import lru_cache
from math import comb
from types import MappingProxyType
from typing import Sequence


def _validate_dimensions(rows: int, columns: int) -> None:
    if not (
        isinstance(rows, int) and isinstance(columns, int)
        and rows >= 0 and columns >= 0
    ):
        raise ValueError("partition dimensions must be nonnegative integers")


@lru_cache(maxsize=None)
def partition_count(rows: int = 16, columns: int = 16) -> int:
    """Count feasible partitions of distinct row and column vertices."""
    _validate_dimensions(rows, columns)
    if not rows or not columns:
        return 1
    return partition_count(rows - 1, columns) + sum(
        comb(rows - 1, a - 1) * comb(columns, b)
        * partition_count(rows - a, columns - b)
        for a in range(1, rows + 1)
        for b in range(1, columns + 1)
    )


@lru_cache(maxsize=None)
def _blocks(rows: int, columns: int):
    """Dimension-only intervals; keys/sizes/offsets do not depend on a state."""
    sizes = tuple(
        (a, b)
        for a in range(rows, 0, -1)
        for b in range(columns, 0, -1)
    ) + ((1, 0),)
    starts = []
    offset = 0
    for a, b in sizes:
        starts.append(offset)
        offset += (
            comb(rows - 1, a - 1) * comb(columns, b)
            * partition_count(rows - a, columns - b)
        )
    assert offset == partition_count(rows, columns)
    return sizes, tuple(starts), MappingProxyType(dict(zip(sizes, starts)))


def _combination_rank(n: int, indices: Sequence[int]) -> int:
    """Rank a sorted subset of size k among the C(n,k) lexicographic choices."""
    k = len(indices)
    rank = 0
    start = 0
    for p, chosen in enumerate(indices):
        for skipped in range(start, chosen):
            rank += comb(n - skipped - 1, k - p - 1)
        start = chosen + 1
    return rank


def _combination_unrank(n: int, k: int, rank: int) -> tuple[int, ...]:
    """Invert _combination_rank without enumerating all C(n,k) subsets."""
    indices = []
    start = 0
    for p in range(k):
        for chosen in range(start, n - k + p + 1):
            block = comb(n - chosen - 1, k - p - 1)
            if rank < block:
                indices.append(chosen)
                start = chosen + 1
                break
            rank -= block
    assert len(indices) == k and rank == 0
    return tuple(indices)


def rank_partition(
    roots: Sequence[int], rows: int = 16, columns: int = 16
) -> int:
    """Return a zero-based rank for a feasible canonical root tuple.

    Raises ValueError for a noncanonical or infeasible root representation.
    """
    _validate_dimensions(rows, columns)
    if len(roots) != rows + columns or any(
        not isinstance(root, int) or not 0 <= root <= v or roots[root] != root
        for v, root in enumerate(roots)
    ):
        raise ValueError("roots must give a least-vertex label for each vertex")

    if all(v == root for v, root in enumerate(roots)):
        return partition_count(rows, columns) - 1

    rs = list(range(rows))
    cs = list(range(rows, rows + columns))
    rank = 0
    while rs and cs:
        r, c = len(rs), len(cs)
        root = rs[0]
        row_indices = tuple(
            i for i, v in enumerate(rs[1:]) if roots[v] == root
        )
        col_indices = tuple(i for i, v in enumerate(cs) if roots[v] == root)
        a, b = 1 + len(row_indices), len(col_indices)
        if not b and a != 1:
            raise ValueError("a nonsingleton component must contain both colours")

        # The first size block consists of just the all-connected choice,
        # giving residual rank zero; avoid any combination work for it.
        if a == r and b == c:
            return rank

        _, _, starts = _blocks(r, c)
        row_rank = _combination_rank(r - 1, row_indices)
        col_rank = _combination_rank(c, col_indices)
        rank += starts[a, b] + (
            row_rank * comb(c, b) + col_rank
        ) * partition_count(r - a, c - b)
        rs = [v for v in rs[1:] if roots[v] != root]
        cs = [v for v in cs if roots[v] != root]

    # Once one colour is exhausted, every remaining label must be isolated.
    if any(roots[v] != v for v in rs + cs):
        raise ValueError("a nonsingleton component must contain both colours")
    return rank


def unrank_partition(
    rank: int, rows: int = 16, columns: int = 16
) -> tuple[int, ...]:
    """Recover the unique canonical root tuple for a feasible partition rank."""
    _validate_dimensions(rows, columns)
    total = partition_count(rows, columns)
    if not isinstance(rank, int) or not 0 <= rank < total:
        raise ValueError("partition rank outside the feasible interval")
    roots = list(range(rows + columns))
    if rank == total - 1:
        return tuple(roots)

    rs = list(range(rows))
    cs = list(range(rows, rows + columns))
    while rs and cs:
        r, c = len(rs), len(cs)
        root = rs[0]
        if rank == 0:
            # All remaining vertices are one connected component.
            for v in rs + cs:
                roots[v] = root
            break

        sizes, starts, _ = _blocks(r, c)
        i = bisect_right(starts, rank) - 1
        a, b = sizes[i]
        choice, rank = divmod(rank - starts[i], partition_count(r - a, c - b))
        row_rank, col_rank = divmod(choice, comb(c, b))
        row_indices = set(_combination_unrank(r - 1, a - 1, row_rank))
        col_indices = set(_combination_unrank(c, b, col_rank))

        rows_left = []
        for j, v in enumerate(rs[1:]):
            if j in row_indices:
                roots[v] = root
            else:
                rows_left.append(v)
        columns_left = []
        for j, v in enumerate(cs):
            if j in col_indices:
                roots[v] = root
            else:
                columns_left.append(v)
        rs, cs = rows_left, columns_left
    return tuple(roots)


PARTITION_COUNT = partition_count()
PARTITION_BITS = (PARTITION_COUNT - 1).bit_length()
