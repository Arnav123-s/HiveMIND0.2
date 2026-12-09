"""An exact commitment learner for binary row-XOR-column grids.

The disjoint-set forest stores each variable's XOR with its parent. A
commitment adds an edge between row and column vertices; cycles test prior
constraints without adding new information. A connected component represents
all known pairwise XOR differences, not a choice of absolute variable values.
"""

from __future__ import annotations

from collections.abc import Sequence


class ParityLearner:
    """Incremental parity union-find on the ``2 * L`` grid variables.

    Vertices ``0 .. L-1`` are rows, and ``L .. 2*L-1`` are columns.
    Union by size keeps root walks logarithmic. Root walks are deliberately
    read-only: rejecting a commitment never changes even the forest's internal
    representation (path compression would violate that guarantee).
    """

    def __init__(self, L: int):
        if not isinstance(L, int) or L < 1:
            raise ValueError("L must be a positive integer")
        self.L = L
        self.parent = list(range(2 * L))
        self.potential = [0] * (2 * L)  # variable XOR parent
        self.size = [1] * (2 * L)  # size is meaningful at roots only

    def _find(self, vertex: int) -> tuple[int, int]:
        """Return a root and the vertex's XOR with it, without writing."""
        parity = 0
        while self.parent[vertex] != vertex:
            parity ^= self.potential[vertex]
            vertex = self.parent[vertex]
        return vertex, parity

    def _column_vertex(self, i: int, j: int) -> int:
        if not (isinstance(i, int) and isinstance(j, int)
                and 0 <= i < self.L and 0 <= j < self.L):
            raise IndexError((i, j))
        return self.L + j

    def accept(self, i: int, j: int, y: int) -> bool:
        """Commit to ``x[i, j] == y`` iff consistent with all earlier accepts."""
        column = self._column_vertex(i, j)
        if not isinstance(y, int) or y not in (0, 1):
            raise ValueError("commitment value must be 0 or 1")
        a, pa = self._find(i)
        b, pb = self._find(column)
        if a == b:
            return pa ^ pb == y

        # r[i] XOR c[j] = y implies root_a XOR root_b = y XOR pa XOR pb.
        # This is symmetric in the two roots, even if union by size swaps them.
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.potential[b] = y ^ pa ^ pb
        self.size[a] += self.size[b]
        return True

    def forced(self, i: int, j: int) -> int | None:
        """Return the uniquely determined cell value, or ``None`` if free."""
        column = self._column_vertex(i, j)
        a, pa = self._find(i)
        b, pb = self._find(column)
        return pa ^ pb if a == b else None

    def copy(self) -> ParityLearner:
        """Return an independent learner with exactly the same forest."""
        other = object.__new__(type(self))
        other.L = self.L
        other.parent = self.parent.copy()
        other.potential = self.potential.copy()
        other.size = self.size.copy()
        return other

    def encode(self) -> tuple[int, ...]:
        """Return a canonical, lossless code of the *logical* learner state.

        For each vertex the entry is ``2 * canonical_root + parity``, where
        canonical_root is the smallest vertex in the component and parity is
        its XOR with that vertex. Thus order, tree shape and representative
        choice do not affect the code. This tuple is not a claim to achieve
        the theoretical minimum bit count of a compact enumerative encoding.
        """
        roots: dict[int, tuple[int, int]] = {}
        code = []
        # Ascending order makes the first encountered vertex of each component
        # its canonical root. Remove that root's potential as a gauge choice.
        for v in range(2 * self.L):
            root, parity = self._find(v)
            representative, offset = roots.setdefault(root, (v, parity))
            code.append(2 * representative + (parity ^ offset))
        return tuple(code)

    @classmethod
    def decode(cls, L: int, code: Sequence[int]) -> ParityLearner:
        """Reconstruct the logical learner state encoded by :meth:`encode`.

        Reject a malformed/noncanonical code. Every nonsingleton component
        must span both row and column vertices, since edges are bipartite.
        """
        learner = cls(L)
        if len(code) != 2 * L:
            raise ValueError("wrong code length")
        counts = [0] * (2 * L)
        row_counts = [0] * (2 * L)
        for v, entry in enumerate(code):
            if not isinstance(entry, int) or entry < 0:
                raise ValueError("code entries must be nonnegative integers")
            root, parity = divmod(entry, 2)
            if root > v or code[root] != 2 * root:
                raise ValueError("noncanonical component root")
            learner.parent[v] = root
            learner.potential[v] = parity
            counts[root] += 1
            if v < L:
                row_counts[root] += 1
        for root, count in enumerate(counts):
            if count > 1 and row_counts[root] in (0, count):
                raise ValueError("nonsingleton component must span both axes")
        learner.size = counts
        return learner
