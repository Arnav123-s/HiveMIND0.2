"""Packed, fixed-width count pyramids for the round-2 memory experiments.

The bit count is the width of the logical payload, including leading zeroes,
not the size of a Python object. Grid size and retained level define the layout;
there are no per-pattern tables, addresses, or cached original pixels. Mode
tags (when required) are charged by the memory experiment. Level/length framing
is external, as in the supplied level costs.

A query's bit-read count sums the widths of fields actually extracted from the
packed integer. Recovering an omitted child recursively reads its parent and
the stored siblings; arithmetic, shared layout constants and a known gauge
zero cost no reads. Within a single query each field is read at most once.
"""

from dataclasses import dataclass
from functools import lru_cache


def _depth(size: int) -> int:
    if size < 1 or size & (size - 1):
        raise ValueError("size must be a positive power of two")
    return size.bit_length() - 1


def _check_level(size: int, level: int) -> int:
    depth = _depth(size)
    if not 0 <= level <= depth:
        raise ValueError("invalid retained level")
    return depth


def _block_level(size: int, block_size: int, retained: int) -> int:
    level = _depth(block_size)
    if block_size > size or level < retained:
        raise ValueError("block scale not retained")
    return level


def _binary_grid(grid) -> tuple:
    size = len(grid)
    _depth(size)
    if any(len(row) != size or any(x not in (0, 1) for x in row) for row in grid):
        raise ValueError("expected a square binary grid")
    return tuple(tuple(int(x) for x in row) for row in grid)


def parity_generators(grid):
    """Sieve all adjacent 2x2 squares; return canonical (r,c) or None.

    The adjacent-square constraints imply every other 2x2 parity constraint
    by XORing the adjacent squares in its rectangle, so this is an exact
    parity-family membership test, not a sampled check or classifier.
    """
    grid = _binary_grid(grid)
    size = len(grid)
    violation = 0
    for i in range(size - 1):
        a, b = grid[i], grid[i + 1]
        for j in range(size - 1):
            violation |= a[j] ^ a[j + 1] ^ b[j] ^ b[j + 1]
    if violation:
        return None
    return (tuple(row[0] ^ grid[0][0] for row in grid), grid[0])


class _Reader:
    """Per-query transient accounting of the physical fields accessed."""
    __slots__ = ("payload", "bits", "cache")

    def __init__(self, payload: int):
        self.payload = payload
        self.bits = 0
        self.cache = {}

    def read(self, offset: int, width: int) -> int:
        if not width:
            return 0
        key = (offset, width)
        if key not in self.cache:
            self.cache[key] = (self.payload >> offset) & ((1 << width) - 1)
            self.bits += width
        return self.cache[key]


@lru_cache(maxsize=None)
def pyramid2d_bits(size: int, level: int) -> int:
    """Specified 2D cost, including the one reserved root bit.

    The natural numeric root width is (size**2).bit_length(); the requested
    schedule is one bit larger (e.g. 10 rather than 9 for 16x16). Retain a
    physical reserved zero slot in the format so that all charged widths match
    that schedule. Each refinement stores three child count fields per parent.
    """
    depth = _check_level(size, level)
    total = (size * size).bit_length() + 1
    for child_level in range(depth - 1, level - 1, -1):
        blocks_per_axis = size >> (child_level + 1)
        total += 3 * blocks_per_axis ** 2 * (2 * child_level + 1)
    return total


def _field2d(size: int, level: int, row: int, col: int):
    """Offset and width of an explicit child (row/col are cell offsets)."""
    s = 1 << level
    child = 2 * ((row // s) & 1) + ((col // s) & 1)
    if child == 3:
        raise ValueError("bottom-right child has no explicit field")
    stride = size >> (level + 1)
    parent = (row // (2 * s)) * stride + col // (2 * s)
    width = 2 * level + 1
    return pyramid2d_bits(size, level + 1) + (parent * 3 + child) * width, width


@dataclass(frozen=True, slots=True)
class CountPyramid2D:
    size: int
    level: int
    payload: int

    def __post_init__(self):
        if not 0 <= self.payload < (1 << self.bits):
            raise ValueError("payload does not fit in fixed-width state")

    @property
    def bits(self) -> int:
        return pyramid2d_bits(self.size, self.level)

    @classmethod
    def from_grid(cls, grid):
        original = _binary_grid(grid)
        size = len(original)
        depth = _depth(size)
        levels = [original]
        while len(levels[-1]) > 1:
            old = levels[-1]
            n = len(old)
            levels.append(tuple(tuple(
                old[r][c] + old[r][c + 1] + old[r + 1][c] + old[r + 1][c + 1]
                for c in range(0, n, 2)) for r in range(0, n, 2)))
        payload = levels[-1][0][0]
        # The reserved root slot is left at zero.
        for level in range(depth - 1, -1, -1):
            block_size = 1 << level
            counts = levels[level]
            for r in range(0, len(counts), 2):
                for c in range(0, len(counts), 2):
                    for dr, dc in ((0, 0), (0, 1), (1, 0)):
                        y, x = r + dr, c + dc
                        offset, _ = _field2d(size, level, y * block_size, x * block_size)
                        payload |= counts[y][x] << offset
        return cls(size, 0, payload)

    def coarsen(self):
        if self.level == _depth(self.size):
            raise ValueError("already at coarsest level")
        # All finer fields are a suffix, so dropping them is lossless at
        # every retained scale and needs no access to the original pattern.
        bits = pyramid2d_bits(self.size, self.level + 1)
        return type(self)(self.size, self.level + 1, self.payload & ((1 << bits) - 1))

    def _read_count(self, reader, level, row, col):
        size = self.size
        s = 1 << level
        if s == size:
            return reader.read(0, (size * size).bit_length())
        if (row // s) & (col // s) & 1:
            # Both low block-index bits set: this is the omitted BR child.
            r, c = row - s, col - s
            parent = self._read_count(reader, level + 1, r, c)
            return parent - sum(reader.read(*_field2d(size, level, r + dr, c + dc))
                                for dr, dc in ((0, 0), (0, s), (s, 0)))
        return reader.read(*_field2d(size, level, row, col))

    def query(self, row: int, col: int, block_size: int) -> tuple[int, int]:
        level = _block_level(self.size, block_size, self.level)
        if (row % block_size or col % block_size or row < 0 or col < 0
                or row + block_size > self.size or col + block_size > self.size):
            raise ValueError("block must be aligned and inside grid")
        reader = _Reader(self.payload)
        count = self._read_count(reader, level, row, col)
        return count, reader.bits

    def level_grid(self, level: int | None = None) -> tuple:
        """Decode all counts of a retained scale in a single top-down scan."""
        level = self.level if level is None else level
        depth = _check_level(self.size, level)
        if level < self.level:
            raise ValueError("block scale not retained")
        old = ((self.payload & ((1 << ((self.size * self.size).bit_length())) - 1),),)
        for child_level in range(depth - 1, level - 1, -1):
            n = len(old)
            new = [[0] * (2 * n) for _ in range(2 * n)]
            width = 2 * child_level + 1
            mask = (1 << width) - 1
            offset = pyramid2d_bits(self.size, child_level + 1)
            for r in range(n):
                for c in range(n):
                    a = (self.payload >> offset) & mask
                    b = (self.payload >> (offset + width)) & mask
                    d = (self.payload >> (offset + 2 * width)) & mask
                    offset += 3 * width
                    new[2 * r][2 * c] = a
                    new[2 * r][2 * c + 1] = b
                    new[2 * r + 1][2 * c] = d
                    new[2 * r + 1][2 * c + 1] = old[r][c] - a - b - d
            old = new
        return tuple(map(tuple, old))

    def to_grid(self) -> tuple:
        if self.level != 0:
            raise ValueError("full grid not retained")
        return self.level_grid(0)


@lru_cache(maxsize=None)
def factored_bits(size: int, level: int) -> int:
    """Two 1D count pyramids; one width saved per level by canonical r[0]=0."""
    depth = _check_level(size, level)
    total = 2 * (depth + 1) - 1
    for child_level in range(depth - 1, level - 1, -1):
        parents = size >> (child_level + 1)
        total += 2 * parents * (child_level + 1) - 1
    return total


def _field1d(size: int, axis: int, level: int, start: int):
    """Offset and width of an explicit left-child interval in a 1D pyramid."""
    s = 1 << level
    if level == _depth(size):
        # Row root is smaller by one bit; the gauge pins row bit zero.
        return (0, level) if axis == 0 else (level, level + 1)
    parent = start // (2 * s)
    parents = size >> (level + 1)
    width = level + 1
    base = factored_bits(size, level + 1)
    if axis == 0:
        return (base, width - 1) if parent == 0 else (base + parent * width - 1, width)
    return base + parents * width - 1 + parent * width, width


@dataclass(frozen=True, slots=True)
class FactoredParityPyramid:
    size: int
    level: int
    payload: int

    def __post_init__(self):
        if not 0 <= self.payload < (1 << self.bits):
            raise ValueError("payload does not fit in fixed-width state")

    @property
    def bits(self) -> int:
        return factored_bits(self.size, self.level)

    @classmethod
    def from_generators(cls, r, c):
        size = len(r)
        depth = _depth(size)
        if len(c) != size or any(x not in (0, 1) for x in (*r, *c)):
            raise ValueError("expected two equal-length binary vectors")
        gauge = int(r[0])
        vectors = [tuple(int(x) ^ gauge for x in axis) for axis in (r, c)]
        payload = 0
        for axis, vector in enumerate(vectors):
            offset, _ = _field1d(size, axis, depth, 0)
            payload |= sum(vector) << offset
            for level in range(depth - 1, -1, -1):
                s = 1 << level
                for start in range(0, size, 2 * s):
                    offset, _ = _field1d(size, axis, level, start)
                    payload |= sum(vector[start:start + s]) << offset
        return cls(size, 0, payload)

    @classmethod
    def from_grid(cls, grid):
        generators = parity_generators(grid)
        if generators is None:
            raise ValueError("grid is not a parity grid")
        return cls.from_generators(*generators)

    def coarsen(self):
        if self.level == _depth(self.size):
            raise ValueError("already at coarsest level")
        bits = factored_bits(self.size, self.level + 1)
        return type(self)(self.size, self.level + 1, self.payload & ((1 << bits) - 1))

    def _read_count(self, reader, axis, level, start):
        if level == _depth(self.size) or not ((start >> level) & 1):
            return reader.read(*_field1d(self.size, axis, level, start))
        left = start - (1 << level)
        return (self._read_count(reader, axis, level + 1, left)
                - reader.read(*_field1d(self.size, axis, level, left)))

    def _aligned_count(self, axis, start, block_size):
        level = _block_level(self.size, block_size, self.level)
        if start < 0 or start % block_size or start + block_size > self.size:
            raise ValueError("interval must be aligned and inside grid")
        reader = _Reader(self.payload)
        count = self._read_count(reader, axis, level, start)
        return count, reader.bits

    def row_count(self, start: int, block_size: int):
        return self._aligned_count(0, start, block_size)

    def col_count(self, start: int, block_size: int):
        return self._aligned_count(1, start, block_size)

    def _interval_count(self, reader, axis, start, length):
        end = start + length
        step = 1 << self.level
        if (length < 0 or start < 0 or end > self.size
                or start % step or end % step):
            raise ValueError("interval endpoints must be retained and inside grid")
        count = 0
        while start < end:
            # Largest dyadic block starting here and fitting in the interval.
            width = 1 << ((end - start).bit_length() - 1)
            if start:
                width = min(width, start & -start)
            level = width.bit_length() - 1
            count += self._read_count(reader, axis, level, start)
            start += width
        return count

    def interval_count(self, axis: int, start: int, length: int):
        if axis not in (0, 1):
            raise ValueError("axis must be 0 (row) or 1 (column)")
        reader = _Reader(self.payload)
        count = self._interval_count(reader, axis, start, length)
        return count, reader.bits

    def rectangle_count(self, row: int, col: int, height: int, width: int):
        reader = _Reader(self.payload)
        r = self._interval_count(reader, 0, row, height)
        c = self._interval_count(reader, 1, col, width)
        return width * r + height * c - 2 * r * c, reader.bits

    def query(self, row: int, col: int, block_size: int):
        _block_level(self.size, block_size, self.level)
        if row % block_size or col % block_size:
            raise ValueError("block must be aligned")
        return self.rectangle_count(row, col, block_size, block_size)

    def generators(self) -> tuple:
        if self.level != 0:
            raise ValueError("full generators not retained")
        reader = _Reader(self.payload)
        return tuple(tuple(self._read_count(reader, axis, 0, start)
                           for start in range(self.size)) for axis in (0, 1))

    def to_grid(self) -> tuple:
        rows, cols = self.generators()
        return tuple(tuple(r ^ c for c in cols) for r in rows)
