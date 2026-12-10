"""Round 10 contextual plaquette arithmetic records.

Records extend the round-9 pure-plaquette namespace without changing any
legacy wire: round-9 P always starts with 0010 or 0011. The new namespace 000 has a fixed two-bit selector:
00000 identifies KT3,
00010 Frozen3, and 00011 Frozen24 (00001 is reserved). A one-bit boundary-presence flag followed
by the unchanged 31 differences when nonzero is the round-9 nonflat rule.

The arithmetic interval is represented by integers, not floating point or
an ideal-length estimate. After exactly (side-1)**2 binary symbols the
encoder emits the shortest dyadic *cell* completely inside the final
half-open interval (lower endpoint first on ties). The framed decoder
uses the cell midpoint and independently rescales its relative coordinate
after each symbol. It also checks that the whole cell stayed inside the
decoded final interval. No assumed termination bits, hidden length fields,
or untransmitted probabilities are required within an indexed frame.
"""
from __future__ import annotations

from . import round7_codec as old
from .round6_part_b import _check_record

SIDE = 16
MODES = ("KT3", "Frozen3", "Frozen24")
TAGS = {"KT3": "00000", "Frozen3": "00010", "Frozen24": "00011"}
CONTEXTS = {"KT3": 3, "Frozen3": 3, "Frozen24": 24}


def context_symbols(grid, contexts: int = 3, *, force_single: bool = False):
    """Yield raster-order (context, D) from the source's causal neighbors.

    Context numbering: 1 = constant; 3 = h+v; 4 = 2*h+v; 24 =
    8*(h+v) + 4*upper_right + 2*north_west + previous_D.
    The two optional missing-neighbor flags default to zero.
    """
    grid = old._binary_grid(grid)
    if contexts not in (1, 3, 4, 24):
        raise ValueError("expected 1, 3, 4 or 24 contexts")
    n = len(grid)
    for i in range(1, n):
        previous_d = 0
        for j in range(1, n):
            nw = grid[i - 1][j - 1]
            north, west = grid[i - 1][j], grid[i][j - 1]
            h, v = north ^ nw, west ^ nw
            d = grid[i][j] ^ north ^ west ^ nw
            if force_single or contexts == 1:
                c = 0
            elif contexts == 3:
                c = h + v
            elif contexts == 4:
                c = 2 * h + v
            else:
                upper_right = north ^ grid[i - 1][j + 1] if j + 1 < n else 0
                c = 8 * (h + v) + 4 * upper_right + 2 * nw + previous_d
            yield c, d
            previous_d = d


def context_counts(grid, contexts: int = 3, *, force_single: bool = False):
    """Ordered (number of zero D, number of one D) pairs per context."""
    counts = [[0, 0] for _ in range(contexts)]
    for c, d in context_symbols(grid, contexts, force_single=force_single):
        counts[c][d] += 1
    return tuple(map(tuple, counts))


def mode(record: str) -> str:
    _check_record(record)
    for name, tag in TAGS.items():
        if record.startswith(tag):
            return name
    raise ValueError("not a round-10 contextual record")


def _parameters(name, table):
    if name not in MODES:
        raise ValueError("invalid contextual record mode")
    n = CONTEXTS[name]
    if name == "KT3":
        if table is not None:
            raise ValueError("KT3 uses no transmitted probability table")
        # Integer weights 2*n_0+1, 2*n_1+1 encode the symmetric KT model.
        return [[1, 1] for _ in range(n)], True
    if table is None:
        raise ValueError("frozen mode requires its transmitted probability table")
    table = tuple(table)
    if len(table) != n or any(type(q) is not int or not 0 <= q <= 31 for q in table):
        raise ValueError("expected one five-bit integer per frozen context")
    # Odd midpoint quantization avoids infinite costs at both endpoints.
    return [[63 - 2*q, 2*q + 1] for q in table], False


def _shortest_cell(low, high, denominator):
    """Exact shortest prefix whose entire dyadic interval is admissible."""
    if not 0 <= low < high <= denominator:
        raise AssertionError("invalid arithmetic interval")
    delta = high - low
    # A conservative integer lower bound; test containment exactly.
    width = max(0, (denominator - 1).bit_length() - delta.bit_length())
    scale = 1 << width
    while True:
        k = (low * scale + denominator - 1) // denominator
        if (k + 1) * denominator <= high * scale:
            return format(k, f"0{width}b") if width else ""
        width += 1
        scale <<= 1


def _encode_arithmetic(symbols, weights, adaptive):
    # Preserve exact integer interval endpoints even at extremely low
    # probability; no underflow or quantized KT state is possible.
    lo, hi, denom = 0, 1, 1
    for c, d in symbols:
        w = weights[c]
        total = sum(w)
        span = hi - lo
        split = lo * total + span * w[0]
        if d == 0:
            lo, hi = lo * total, split
        else:
            lo, hi = split, hi * total
        denom *= total
        if adaptive:
            w[d] += 2
    return _shortest_cell(lo, hi, denom)


def encode(grid, mode: str, table=None, force_single: bool = False) -> str:
    """Emit actual bits of one new record; table bits are a stream charge."""
    grid = old._binary_grid(grid)
    weights, adaptive = _parameters(mode, table)
    boundary, _ = old.transform(grid)
    b = "1" + "".join(map(str, boundary)) if any(boundary) else "0"
    arithmetic = _encode_arithmetic(
        context_symbols(grid, CONTEXTS[mode], force_single=force_single),
        weights, adaptive,
    )
    return TAGS[mode] + b + arithmetic


def _split_record(record: str, size: int):
    old._check_size(size)
    name = mode(record)
    tag_width = len(TAGS[name])
    if len(record) <= tag_width:
        raise ValueError("missing boundary flag")
    offset = tag_width + 1
    n = 2 * size - 1
    if record[tag_width] == "1":
        boundary = tuple(map(int, record[offset:offset+n]))
        if len(boundary) != n or not any(boundary):
            raise ValueError("invalid or truncated nonzero boundary")
        offset += n
    else:
        boundary = (0,) * n
    payload = record[offset:]
    if not payload:
        raise ValueError("missing arithmetic cell")
    return name, boundary, payload


def ledger(record: str, size: int = SIDE) -> dict:
    """Widths from the wire itself, including the exact arithmetic cell."""
    name, boundary, payload = _split_record(record, size)
    return {"mode_tag_bits": len(TAGS[name]), "boundary_flag_bits": 1,
            "boundary_bits": len(boundary) if any(boundary) else 0,
            "arithmetic_bits": len(payload), "total_bits": len(record)}


def decode(record: str, table=None, force_single: bool = False, *, size: int = SIDE):
    """Independent arithmetic inverse from the framed wire and table.

    Unlike the encoder's direct source-neighbor calculation, the decoder
    maintains column/row edge parities by updating h and v by the decoded D.
    It never invokes the encoder, transform or source context iterator.
    """
    name, boundary, payload = _split_record(record, size)
    weights, adaptive = _parameters(name, table)

    # Exact midpoint and half-width of the received dyadic cell. Following
    # each decoded symbol we normalize the midpoint relative to the chosen
    # subinterval. The half-width receives the same affine scale factor.
    code = int(payload, 2)
    pos, denom, radius = 2 * code + 1, 1 << (len(payload) + 1), 1
    grid = [[0] * size for _ in range(size)]
    grid[0][0] = boundary[0]
    for j in range(1, size):
        grid[0][j] = grid[0][j - 1] ^ boundary[j]
    for i in range(1, size):
        grid[i][0] = grid[i - 1][0] ^ boundary[size - 1 + i]
    horizontal = list(boundary[:size])
    for i in range(1, size):
        v, previous_d = boundary[size - 1 + i], 0
        for j in range(1, size):
            h = horizontal[j]
            nw = grid[i - 1][j - 1]
            c = h + v
            if force_single:
                c = 0
            elif name == "Frozen24":
                ur = grid[i - 1][j] ^ grid[i - 1][j + 1] if j + 1 < size else 0
                c = 8*c + 4*ur + 2*nw + previous_d
            w = weights[c]
            total = sum(w)
            scaled = pos * total
            split = w[0] * denom
            d = int(scaled >= split)
            # Normalized inverse, not interval-splitting encoder arithmetic.
            pos = scaled - split if d else scaled
            denom *= w[d]
            radius *= total
            if adaptive:
                w[d] += 2
            horizontal[j] = h ^ d
            v ^= d
            grid[i][j] = grid[i][j - 1] ^ horizontal[j]
            previous_d = d
    if pos - radius < 0 or pos + radius > denom:
        raise ValueError("arithmetic cell crosses decoded interval boundary")
    return tuple(map(tuple, grid))
