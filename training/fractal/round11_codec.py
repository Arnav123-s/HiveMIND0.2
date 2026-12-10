"""Round 11 boundary-chain and stream-persistent KT plaquette candidates.

Old records are unchanged. The original round-11 modes use the previously
reserved 00001 namespace. Three modes imply a chain-coded boundary; StreamKT24 also has zero
(0), raw nonzero (10), and chain-coded (11) boundary escapes. A raw boundary
is followed by the ordinary interior dyadic cell. A chain-coded boundary and
its interior share a *single* shortest contained dyadic cell; there is no
uncharged boundary length, arithmetic termination or model table.

Boundary symbols are the existing origin + top differences, then the left
differences; the latter omit the shared origin. Each line starts with a fair
first bit and two fresh KT transition counters indexed by its preceding bit.
No source-fitted boundary statistics or cross-line past are needed. Interior
StreamKT24 uses round 10's 24 causal contexts; its caller maintains the same
24 pairs of odd KT weights from stream start to end, updating only for this
mode. No pattern-specific reset, transmitted counts or source-side training.

The optional recheck candidate uses a previously invalid hybrid prefix and
the same header width as a coded StreamKT24 record. It replaces only the
boundary probability model: fair origin and a single persistent difference
pair shared by both lines. The caller advances that pair from every selected
counting record (including decoded old escapes), and from no other record.

The externally configured force_single control pools every interior symbol in
context 0 without changing tags, table widths, boundary probabilities or
counting history. Both encoder and decoder must use the same configuration.
"""
from __future__ import annotations

from . import round10_codec as prior
from . import round7_codec as old
from .round6_part_b import _check_record

SIDE = 16
TAGS = {
    "CodedFrozen3": "0000100",
    "CodedFrozen24": "0000101",
    "CodedKT3": "0000110",
    "StreamKT24": "0000111",
}
MODES = tuple(TAGS)
TABLE_MODE = {"CodedFrozen3": "Frozen3", "CodedFrozen24": "Frozen24"}
CONTEXTS = {"CodedFrozen3": 3, "CodedFrozen24": 24, "CodedKT3": 3, "StreamKT24": 24}
ESCAPES = {"zero": "0", "raw": "10", "coded": "11"}
# Previously impossible hybrid prefix: 01 (hybrid), 1 (gamma of 1,
# zero flips), 0 (invalid base prefix). Use the same nine-bit header
# width as StreamKT24's coded escape to isolate the boundary model change.
PERSISTENT_MODE = "StreamKT24Boundary"
PERSISTENT_TAG = "011000000"


def fresh_boundary_weights():
    return [1, 1]


def _check_boundary_weights(weights):
    if (not isinstance(weights, list) or len(weights) != 2
            or any(type(w) is not int or w < 1 or w % 2 != 1 for w in weights)):
        raise ValueError("boundary weights must be one mutable pair of positive odd KT weights")


def advance_boundary(weights, boundary):
    """Train on known differences, not origin, even for old counting escapes."""
    _check_boundary_weights(weights)
    for bit in boundary[1:]:
        weights[bit] += 2


def fresh_weights():
    """One stream's symmetric KT initial weights, 2*n_b + 1."""
    return [[1, 1] for _ in range(24)]


def _check_weights(weights):
    if (not isinstance(weights, list) or len(weights) != 24
            or any(not isinstance(pair, list) or len(pair) != 2
                   or any(type(w) is not int or w < 1 or w % 2 != 1 for w in pair)
                   for pair in weights)
            or len({id(pair) for pair in weights}) != 24):
        raise ValueError("StreamKT24 needs 24 distinct mutable pairs of positive odd KT weights")


def visit_counts(weights):
    """Per-context (zero, one) visits since the stream's symmetric prior."""
    _check_weights(weights)
    return tuple(tuple((w - 1) // 2 for w in pair) for pair in weights)


def mode(record):
    _check_record(record)
    for name, tag in TAGS.items():
        if record.startswith(tag):
            return name
    raise ValueError("not a round-11 contextual record")


def _escape(record, name):
    offset = len(TAGS[name])
    if name != "StreamKT24":
        return "coded", offset
    for choice, tag in ESCAPES.items():
        if record.startswith(tag, offset):
            return choice, offset + len(tag)
    raise ValueError("missing or truncated boundary selector")


def boundary_mode(record):
    return _escape(record, mode(record))[0]


def _parameters(name, table, weights):
    if name == "StreamKT24":
        if table is not None:
            raise ValueError("StreamKT24 uses no transmitted table")
        _check_weights(weights)
        # Work transactionally; callers see updates only on successful encode
        # or decode. This also means failed input cannot desynchronize a stream.
        return [pair[:] for pair in weights], True
    if weights is not None:
        raise ValueError("only StreamKT24 accepts persistent weights")
    if name not in MODES:
        raise ValueError("invalid round-11 contextual mode")
    return prior._parameters(TABLE_MODE.get(name, "KT3"), table)


class _Interval:
    """Exact encoder interval with integer endpoints, like round 10."""

    def __init__(self):
        self.lo, self.hi, self.denominator = 0, 1, 1

    def append(self, bit, pair, adaptive):
        total = pair[0] + pair[1]
        split = self.lo * total + (self.hi - self.lo) * pair[0]
        if bit:
            self.lo, self.hi = split, self.hi * total
        else:
            self.lo, self.hi = self.lo * total, split
        self.denominator *= total
        if adaptive:
            pair[bit] += 2

    def cell(self):
        return prior._shortest_cell(self.lo, self.hi, self.denominator)


def _boundary_encode(interval, boundary, side):
    for line in (boundary[:side], boundary[side:]):
        interval.append(line[0], [1, 1], False)
        transitions = [[1, 1], [1, 1]]
        previous = line[0]
        for bit in line[1:]:
            interval.append(bit, transitions[previous], True)
            previous = bit


def boundary_cell(boundary, size=SIDE):
    """Standalone shortest cell for the chain (diagnostic, not a wire field)."""
    old._check_size(size)
    if len(boundary) != 2 * size - 1 or any(b not in (0, 1) for b in boundary):
        raise ValueError("invalid boundary")
    interval = _Interval()
    _boundary_encode(interval, boundary, size)
    return interval.cell()


def _encode(grid, name, table, weights, boundary_choice, *, with_ledger, force_single=False):
    grid = old._binary_grid(grid)
    side = len(grid)
    local, adaptive = _parameters(name, table, weights)
    boundary, _ = old.transform(grid)
    tag = TAGS[name]
    prefix = tag
    flags = 0
    if name == "StreamKT24":
        if boundary_choice not in ESCAPES:
            raise ValueError("invalid boundary selector")
        flags = len(ESCAPES[boundary_choice])
        prefix += ESCAPES[boundary_choice]
    elif boundary_choice != "coded":
        raise ValueError("this mode requires a chain-coded boundary")
    interval = _Interval()
    boundary_bits = 0
    if boundary_choice == "raw":
        if not any(boundary):
            raise ValueError("raw escape requires a nonzero boundary; use zero")
        prefix += "".join(map(str, boundary))
        boundary_bits = len(boundary)
    elif boundary_choice == "zero":
        if any(boundary):
            raise ValueError("zero escape requires an all-zero boundary")
    else:
        _boundary_encode(interval, boundary, side)
        if with_ledger:
            boundary_bits = len(interval.cell())
    for context, bit in prior.context_symbols(grid, CONTEXTS[name], force_single=force_single):
        interval.append(bit, local[context], adaptive)
    payload = interval.cell()
    record = prefix + payload
    if name == "StreamKT24":
        for pair, updated in zip(weights, local):
            pair[:] = updated
    if not with_ledger:
        return record
    # The chain-coded portion of one joint cell has no separately serialized
    # length. Attribute the minimum cell width *after* the boundary symbols
    # to the boundary, and the remaining width increments to the interior.
    # This is an exact integer partition, not two concatenated cells.
    arithmetic_bits = len(payload) - (boundary_bits if boundary_choice == "coded" else 0)
    charge = {"mode_tag_bits": len(tag), "boundary_flag_bits": flags,
              "boundary_bits": boundary_bits, "arithmetic_bits": arithmetic_bits,
              "total_bits": len(record)}
    assert arithmetic_bits >= 0 and sum(v for k, v in charge.items() if k != "total_bits") == len(record)
    return record, charge


def encode(grid, mode, table=None, weights=None, boundary_mode="coded", *, force_single=False):
    """Emit actual bits and update supplied stream weights on success."""
    return _encode(grid, mode, table, weights, boundary_mode, with_ledger=False,
                   force_single=force_single)



def boundary_interval(boundary, size=SIDE):
    """Exact chain interval for a boundary, suitable for reuse when pricing."""
    old._check_size(size)
    if len(boundary) != 2 * size - 1 or any(b not in (0, 1) for b in boundary):
        raise ValueError("invalid boundary")
    interval = _Interval()
    _boundary_encode(interval, boundary, size)
    return interval.lo, interval.hi, interval.denominator


def counting_candidate(boundary, symbols, weights, chain_interval=None, *,
                       persistent_boundary_weights=None, force_single=False):
    """Cheapest StreamKT24 wire (raw/zero or chain), given cached source symbols.

    Computes the interior interval once, then composes the chain interval
    with it exactly. The result is bit-for-bit the same as calling encode
    for each escape from copies of the same prior state. If the optional
    boundary pair is provided, also price the new nonzero-boundary candidate
    and update that pair from the known differences. All variants advance
    identical interior and boundary state. Intended for allocator pricing.
    """
    _check_weights(weights)
    local = [pair[:] for pair in weights]
    lo, hi, denominator = 0, 1, 1
    for context, bit in symbols:
        pair = local[0 if force_single else context]
        total = pair[0] + pair[1]
        split = lo * total + (hi - lo) * pair[0]
        if bit:
            lo, hi = split, hi * total
        else:
            lo, hi = lo * total, split
        denominator *= total
        pair[bit] += 2
    tag = TAGS["StreamKT24"]
    ordinary = ("10" + "".join(map(str, boundary))) if any(boundary) else "0"
    raw = tag + ordinary + prior._shortest_cell(lo, hi, denominator)
    if chain_interval is None:
        chain_interval = boundary_interval(boundary, (len(boundary)+1)//2)
    bl, bh, bd = chain_interval
    span = bh - bl
    coded = tag + "11" + prior._shortest_cell(
        bl * denominator + span * lo, bl * denominator + span * hi, bd * denominator)
    candidates = [raw, coded]
    if persistent_boundary_weights is not None:
        # All selected counting variants have the same next state (including
        # the zero escape), so keeping only the cheapest remains exact.
        _check_boundary_weights(persistent_boundary_weights)
        if any(boundary):
            bl, bh, bd = persistent_boundary_interval(boundary, persistent_boundary_weights)
            span = bh - bl
            candidates.append(PERSISTENT_TAG + prior._shortest_cell(
                bl * denominator + span * lo, bl * denominator + span * hi, bd * denominator))
        advance_boundary(persistent_boundary_weights, boundary)
    for pair, updated in zip(weights, local):
        pair[:] = updated
    return min(candidates, key=lambda record: (len(record), record))


def best_counting_record(grid, weights, symbols=None, *, force_single=False):
    """Cheapest actual counting record, updating persistent weights once."""
    grid = old._binary_grid(grid)
    boundary, _ = old.transform(grid)
    if symbols is None:
        symbols = prior.context_symbols(grid, 24, force_single=force_single)
    return counting_candidate(boundary, symbols, weights, force_single=force_single)


def ledger(record, grid, table=None, weights=None, *, force_single=False):
    """Audit an exact record using its decoded grid and pre-record KT weights.

    The input weights are not modified. For a joint cell, the boundary is
    attributed its incremental minimum dyadic cell width, not a separate
    byte-aligned payload or ideal likelihood price.
    """
    name = mode(record)
    replay_weights = None if weights is None else [list(pair) for pair in weights]
    expected, charge = _encode(grid, name, table, replay_weights,
                               boundary_mode(record), with_ledger=True,
                               force_single=force_single)
    if record != expected:
        raise ValueError("record does not match canonical encoding of decoded grid")
    return charge


class _Inverse:
    """Independent normalized midpoint inverse with whole-cell validation."""

    def __init__(self, payload):
        if not payload:
            raise ValueError("missing arithmetic cell")
        self.pos = 2 * int(payload, 2) + 1
        self.denominator, self.radius = 1 << (len(payload) + 1), 1

    def take(self, pair, adaptive):
        total = pair[0] + pair[1]
        scaled = self.pos * total
        split = pair[0] * self.denominator
        bit = int(scaled >= split)
        self.pos = scaled - split if bit else scaled
        self.denominator *= pair[bit]
        self.radius *= total
        if adaptive:
            pair[bit] += 2
        return bit

    def check(self):
        if self.pos - self.radius < 0 or self.pos + self.radius > self.denominator:
            raise ValueError("arithmetic cell crosses decoded interval boundary")


def decode(record, table=None, weights=None, *, size=SIDE, force_single=False):
    """Reconstruct only from stored bits, already-decoded symbols and weights.

    The inverse never reads encoder-side source contexts or boundary symbols.
    It reconstructs each new D using the grid's previous row/column and the
    preceding D recovered within the row. Caller weights are updated only
    after whole-cell containment and all geometry checks succeed.
    """
    old._check_size(size)
    name = mode(record)
    local, adaptive = _parameters(name, table, weights)
    boundary_choice, offset = _escape(record, name)
    if boundary_choice == "raw":
        boundary = tuple(map(int, record[offset:offset + 2*size-1]))
        if len(boundary) != 2*size-1 or not any(boundary):
            raise ValueError("invalid or truncated raw boundary")
        offset += 2*size-1
    elif boundary_choice == "zero":
        boundary = (0,) * (2*size-1)
    inverse = _Inverse(record[offset:])
    if boundary_choice == "coded":
        bits = []
        for length in (size, size-1):
            previous = inverse.take([1, 1], False)
            bits.append(previous)
            transitions = [[1, 1], [1, 1]]
            for _ in range(length-1):
                previous = inverse.take(transitions[previous], True)
                bits.append(previous)
        boundary = tuple(bits)
    grid = _decode_grid(inverse, boundary, local, adaptive, CONTEXTS[name], size,
                        force_single=force_single)
    inverse.check()
    if name == "StreamKT24":
        for pair, updated in zip(weights, local):
            pair[:] = updated
    return grid


def _decode_grid(inverse, boundary, local, adaptive, contexts, size, *, force_single=False):
    """Shared inverse geometry; only the boundary probabilities differ."""
    grid = [[0] * size for _ in range(size)]
    grid[0][0] = boundary[0]
    for j in range(1, size):
        grid[0][j] = grid[0][j-1] ^ boundary[j]
    for i in range(1, size):
        grid[i][0] = grid[i-1][0] ^ boundary[size-1+i]
    for i in range(1, size):
        previous_d = 0
        for j in range(1, size):
            northwest, north, west = grid[i-1][j-1], grid[i-1][j], grid[i][j-1]
            context = (north ^ northwest) + (west ^ northwest)
            if force_single:
                context = 0
            elif contexts == 24:
                ur = north ^ grid[i-1][j+1] if j+1 < size else 0
                context = 8*context + 4*ur + 2*northwest + previous_d
            bit = inverse.take(local[context], adaptive)
            grid[i][j] = northwest ^ north ^ west ^ bit
            previous_d = bit
    return tuple(map(tuple, grid))


def persistent_boundary_interval(boundary, weights):
    """Fair origin, then one persistent KT model for both lines' differences.

    Return exact endpoints without modifying the supplied prior.
    """
    _check_boundary_weights(weights)
    side = (len(boundary) + 1) // 2
    old._check_size(side)
    if len(boundary) != 2 * side - 1 or any(b not in (0, 1) for b in boundary):
        raise ValueError("invalid boundary")
    interval = _Interval()
    interval.append(boundary[0], [1, 1], False)
    local = weights[:]
    for bit in boundary[1:]:
        interval.append(bit, local, True)
    return interval.lo, interval.hi, interval.denominator


def _encode_persistent(grid, weights, boundary_weights, with_ledger, *, force_single=False):
    grid = old._binary_grid(grid)
    local, _ = _parameters("StreamKT24", None, weights)
    boundary, _ = old.transform(grid)
    if not any(boundary):
        raise ValueError("persistent boundary requires nonzero boundary; use zero escape")
    interval = _Interval()
    interval.lo, interval.hi, interval.denominator = persistent_boundary_interval(boundary, boundary_weights)
    if with_ledger:
        boundary_bits = len(interval.cell())
    for context, bit in prior.context_symbols(grid, 24, force_single=force_single):
        interval.append(bit, local[context], True)
    payload = interval.cell()
    record = PERSISTENT_TAG + payload
    advance_boundary(boundary_weights, boundary)
    for pair, updated in zip(weights, local):
        pair[:] = updated
    if not with_ledger:
        return record
    return record, {"mode_tag_bits": len(PERSISTENT_TAG), "boundary_flag_bits": 0,
                    "boundary_bits": boundary_bits, "arithmetic_bits": len(payload) - boundary_bits,
                    "total_bits": len(record)}


def encode_persistent(grid, weights, boundary_weights, *, force_single=False):
    """Encode the extra candidate; advance both shared states on success."""
    return _encode_persistent(grid, weights, boundary_weights, False,
                              force_single=force_single)


def ledger_persistent(record, grid, weights, boundary_weights, *, force_single=False):
    expected, charge = _encode_persistent(grid, [p[:] for p in weights], boundary_weights[:], True,
                                          force_single=force_single)
    if record != expected:
        raise ValueError("record does not match canonical persistent boundary encoding")
    return charge


def decode_persistent(record, weights, boundary_weights, *, size=SIDE, force_single=False):
    """Inverse fair-origin and persistent-difference boundary, then old KT24."""
    old._check_size(size)
    _check_record(record)
    if not record.startswith(PERSISTENT_TAG):
        raise ValueError("not a persistent boundary record")
    local, _ = _parameters("StreamKT24", None, weights)
    _check_boundary_weights(boundary_weights)
    bw = boundary_weights[:]
    inverse = _Inverse(record[len(PERSISTENT_TAG):])
    boundary = (inverse.take([1, 1], False),) + tuple(
        inverse.take(bw, True) for _ in range(2 * size - 2))
    if not any(boundary):
        raise ValueError("persistent boundary requires nonzero boundary; use zero escape")
    grid = _decode_grid(inverse, boundary, local, True, 24, size, force_single=force_single)
    inverse.check()
    boundary_weights[:] = bw
    for pair, updated in zip(weights, local):
        pair[:] = updated
    return grid
