"""Round-4 exact rule-plus-exception codecs.

The logical payloads are bitstrings (including zeroes), not Python object
sizes. Grid size, record lengths and the choice of exception encoding are
provided by the surrounding store, as in the round-2/3 length framing.
One parity mode tag is physically included in the rule bitstring.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

from .round2_pyramid import parity_generators
from .round2_sieve import TAG_BITS


PARITY_TAG = "1" * TAG_BITS
GAP_CODE = "Elias gamma"
Entry = tuple[int, int]
Grid = tuple[tuple[int, ...], ...]


def _cells(L: int) -> int:
    if not isinstance(L, int) or L < 1 or L & (L - 1):
        raise ValueError("L must be a positive power of two")
    return L * L


def _check_bits(bits: str) -> None:
    if not isinstance(bits, str) or set(bits) - {"0", "1"}:
        raise ValueError("payload must be a binary string")


def address_width(L: int) -> int:
    """Number of bits in a zero-based row-major cell index."""
    return (_cells(L) - 1).bit_length()


def encode_rule(grid: Sequence[Sequence[int]]) -> str:
    """Certify an exact parity rule and serialize its gauge-fixed generators."""
    _cells(len(grid))
    generators = parity_generators(grid)
    if generators is None:
        raise ValueError("grid is not a parity pattern")
    rows, columns = generators
    # The sieve uses r[0] == 0, which needs no stored generator bit.
    return PARITY_TAG + "".join(map(str, rows[1:] + columns))


def decode_rule(L: int, bits: str) -> Grid:
    """Expand just the stored rule; no original generators/grid needed."""
    _cells(L)
    _check_bits(bits)
    if len(bits) != TAG_BITS + 2 * L - 1 or not bits.startswith(PARITY_TAG):
        raise ValueError("bad parity rule length or mode tag")
    rows = "0" + bits[TAG_BITS:TAG_BITS + L - 1]
    columns = tuple(map(int, bits[TAG_BITS + L - 1:]))
    complement = tuple(x ^ 1 for x in columns)
    return tuple(columns if r == "0" else complement for r in rows)


def _sorted_entries(L: int, entries: Iterable[Entry]) -> tuple[Entry, ...]:
    N = _cells(L)
    result = []
    seen = set()
    for index, value in entries:
        if not isinstance(index, int) or not 0 <= index < N:
            raise ValueError("exception index out of range")
        if index in seen:
            raise ValueError("duplicate exception index")
        if not isinstance(value, int) or value not in (0, 1):
            raise ValueError("exception value must be a bit")
        seen.add(index)
        result.append((index, value))
    return tuple(sorted(result))


def encode_addressed(L: int, entries: Iterable[Entry]) -> str:
    """Store each exception as a fixed-width cell index and replacement bit."""
    width = address_width(L)
    return "".join(
        (format(i, f"0{width}b") if width else "") + str(int(value))
        for i, value in _sorted_entries(L, entries)
    )


def decode_addressed(L: int, bits: str) -> tuple[Entry, ...]:
    """Parse addressed records up to their externally framed boundary."""
    width = address_width(L)
    _check_bits(bits)
    step = width + 1
    if len(bits) % step:
        raise ValueError("truncated addressed exception")
    return _sorted_entries(
        L,
        ((int(bits[p:p + width], 2) if width else 0, int(bits[p + width]))
         for p in range(0, len(bits), step)),
    )


def gamma_encode(gap: int) -> str:
    """Elias gamma: floor(log2(gap)) zeroes followed by binary gap."""
    if not isinstance(gap, int) or gap < 1:
        raise ValueError("gamma gaps must be positive integers")
    body = format(gap, "b")
    return "0" * (len(body) - 1) + body


def encode_streamed(L: int, entries: Iterable[Entry]) -> str:
    """Row-major positive gaps (first = index+1) and replacement bits."""
    previous = -1
    parts = []
    for index, value in _sorted_entries(L, entries):
        parts.append(gamma_encode(index - previous) + str(int(value)))
        previous = index
    return "".join(parts)


def decode_streamed(L: int, bits: str) -> tuple[Entry, ...]:
    """Parse prefix-free gamma gaps plus values until the payload boundary."""
    N = _cells(L)
    _check_bits(bits)
    pos, previous = 0, -1
    entries = []
    while pos < len(bits):
        first_one = bits.find("1", pos)
        if first_one < 0:
            raise ValueError("truncated streamed gap")
        end = first_one + (first_one - pos) + 1
        if end >= len(bits):
            raise ValueError("truncated streamed gap or value")
        index = previous + int(bits[first_one:end], 2)
        if index >= N:
            raise ValueError("streamed exception index out of range")
        entries.append((index, int(bits[end])))
        previous, pos = index, end + 1
    return tuple(entries)


def reconstruct(L: int, rule_bits: str, exception_bits: str, encoding: str) -> Grid:
    """Reconstruct using only stored payloads and the external layout."""
    grid = [list(row) for row in decode_rule(L, rule_bits)]
    if encoding == "addressed":
        entries = decode_addressed(L, exception_bits)
    elif encoding == "streamed":
        entries = decode_streamed(L, exception_bits)
    else:
        raise ValueError("unknown exception encoding")
    for index, value in entries:
        i, j = divmod(index, L)
        grid[i][j] = value
    return tuple(map(tuple, grid))
