"""Independent, exact Round-11 matched-ablation component decoder.

Only the Python standard library is used; this module imports neither the
project coder/allocator nor fixtures.  It accepts the declared table-free
flat/counting alphabet of the old indexed envelope and B1/B2 sequential log.
The old indexed envelope requires the declared slot count and external
``force_single`` decoder configuration.  B1 selects 24 contexts; B2 selects
one pooled context, with the identical record alphabet and framing.

Arithmetic inversion uses a rational point inside the available suffix and
exact Fraction endpoints, not the production inverse implementation.  A
canonical shortest contained dyadic cell is then derived independently and
checked against the record bits.  The diagnostic boundary cell is the
shortest contained dyadic cell immediately after the boundary symbols; for
joint arithmetic records it is NOT an independently serialized field.
"""
from collections import Counter
from fractions import Fraction
import hashlib
import math

SIDE = 16
BOUNDARY_SYMBOLS = 31
MIN_RECORD_BITS = 3
MAX_RECORD_BITS = 258
FLAT_TAG = "0010"
COUNTING_TAG = "0000111"
PERSISTENT_TAG = "011000000"
CONTEXT_VERSION = 0xB1
POOLED_VERSION = 0xB2


def _bits(data):
    return "".join(f"{byte:08b}" for byte in data)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fraction(value):
    """JSON-compatible, lossless rational endpoint."""
    return [value.numerator, value.denominator]


def _interval(lo, hi):
    return {"lo": _fraction(lo), "hi": _fraction(hi)}


def _cost(width):
    return math.log2(width.denominator) - math.log2(width.numerator)


def _copy_pairs(pairs):
    return [pair[:] for pair in pairs]


def _shortest(lo, hi):
    """Exact independent canonical dyadic search, without production helpers."""
    assert 0 <= lo < hi <= 1
    span = hi - lo
    # Conservative width lower bound; testing uses exact rational arithmetic.
    k = max(0, span.denominator.bit_length() - span.numerator.bit_length() - 1)
    while True:
        q = 1 << k
        c = -(-lo.numerator * q // lo.denominator)
        if Fraction(c + 1, q) <= hi:
            return f"{c:0{k}b}" if k else ""
        k += 1


class _PointDecoder:
    def __init__(self, suffix):
        _require(bool(suffix), "missing arithmetic payload")
        # Strictly inside the available suffix's cell; that cell is nested
        # inside the first arithmetic prefix cell even in a sequential log.
        self.x = Fraction(2 * int(suffix, 2) + 1, 2 ** (len(suffix) + 1))
        self.lo = Fraction(0)
        self.hi = Fraction(1)

    def take(self, pair, adapt=True):
        split = self.lo + (self.hi - self.lo) * Fraction(pair[0], sum(pair))
        bit = int(self.x >= split)
        if bit:
            self.lo = split
        else:
            self.hi = split
        if adapt:
            pair[bit] += 2
        return bit

    def cell(self):
        return _shortest(self.lo, self.hi)

    def width(self):
        return self.hi - self.lo


def _literal_interval(symbol_bits):
    """For an actual raw field, describe its equivalent uniform dyadic cell."""
    if not symbol_bits:
        return Fraction(0), Fraction(1)
    k, q = int(symbol_bits, 2), 1 << len(symbol_bits)
    return Fraction(k, q), Fraction(k + 1, q)


def _grid_from_border(boundary):
    _require(len(boundary) == BOUNDARY_SYMBOLS, "bad boundary width")
    g = [[0] * SIDE for _ in range(SIDE)]
    g[0][0] = boundary[0]
    for i in range(1, SIDE):
        g[0][i] = g[0][i - 1] ^ boundary[i]
        g[i][0] = g[i - 1][0] ^ boundary[SIDE - 1 + i]
    return g


def _transform(g):
    boundary = ([g[0][0]] + [g[0][i] ^ g[0][i - 1] for i in range(1, SIDE)]
                + [g[i][0] ^ g[i - 1][0] for i in range(1, SIDE)])
    defects = [g[i][j] ^ g[i - 1][j] ^ g[i][j - 1] ^ g[i - 1][j - 1]
               for i in range(1, SIDE) for j in range(1, SIDE)]
    return boundary, defects


def _context(g, i, j, previous_d, force_single):
    if force_single:
        return 0
    nw, north, west = g[i - 1][j - 1], g[i - 1][j], g[i][j - 1]
    upper_right = north ^ g[i - 1][j + 1] if j + 1 < SIDE else 0
    return 8 * ((north ^ nw) + (west ^ nw)) + 4 * upper_right + 2 * nw + previous_d


def _decode_record(bits, start, slots_index, contexts, boundary_weights,
                   force_single, framed_end=None):
    cut = len(bits) if framed_end is None else framed_end
    _require(start < cut <= len(bits), "bad record bounds")
    tail = bits[start:cut]
    pos = 0
    raw = flags = joint = 0
    ideal_origin = 0.0
    boundary_cell = ""
    b_lo, b_hi = Fraction(0), Fraction(1)
    interior_interval = None
    boundary_weights_before = boundary_weights[:]
    interior_weights_before = _copy_pairs(contexts)
    raw_span = origin_span = cell_span = selector_span = None
    local_before = local_after = None
    # A literal raw field's bit string is a true wire field; the diagnostic
    # boundary cell for an arithmetic field is not a separate wire substring.
    if tail.startswith(FLAT_TAG):
        mode = "flat"
        tag_string = FLAT_TAG
        pos += len(tag_string)
        raw_field = tail[pos:pos + BOUNDARY_SYMBOLS]
        _require(len(raw_field) == BOUNDARY_SYMBOLS, "truncated flat boundary")
        boundary = list(map(int, raw_field))
        raw = len(raw_field)
        raw_span = [start + pos, start + pos + raw]
        origin_span = [start + pos, start + pos + 1]
        pos += raw
        boundary_cell = raw_field
        b_lo, b_hi = _literal_interval(raw_field)
        ideal_origin = 1.0
        model = "flat_literal"
        g = _grid_from_border(boundary)
        for i in range(1, SIDE):
            for j in range(1, SIDE):
                g[i][j] = g[i-1][j] ^ g[i][j-1] ^ g[i-1][j-1]
        defects = [0] * ((SIDE - 1) ** 2)
        ideal_interior = 0.0
        joint_ideal = 0.0
    else:
        if tail.startswith(PERSISTENT_TAG):
            mode = "persistent"
            tag_string = PERSISTENT_TAG
            pos += len(tag_string)
        elif tail.startswith(COUNTING_TAG):
            tag_string = COUNTING_TAG
            pos += len(tag_string)
            sel_start = pos
            if tail.startswith("0", pos):
                mode, flags = "zero", 1
            elif tail.startswith("10", pos):
                mode, flags = "raw", 2
            elif tail.startswith("11", pos):
                mode, flags = "chain", 2
            else:
                raise ValueError("missing or invalid boundary selector")
            pos += flags
            selector_span = [start + sel_start, start + pos]
        else:
            raise ValueError(f"unsupported record tag at bit {start}")
        if mode == "raw":
            raw_field = tail[pos:pos + BOUNDARY_SYMBOLS]
            _require(len(raw_field) == BOUNDARY_SYMBOLS, "truncated raw boundary")
            boundary = list(map(int, raw_field))
            _require(any(boundary), "raw selector cannot represent a zero boundary")
            raw = len(raw_field)
            raw_span = [start + pos, start + pos + raw]
            origin_span = [start + pos, start + pos + 1]
            pos += raw
            boundary_cell = raw_field
            b_lo, b_hi = _literal_interval(raw_field)
            ideal_origin = 1.0
            model = "raw_literal"
        elif mode == "zero":
            boundary = [0] * BOUNDARY_SYMBOLS
            model = "zero_selector"
        point = _PointDecoder(tail[pos:])
        if mode == "persistent":
            model = "persistent_order0"
            local_before = {"fair_origin": [1, 1], "differences": boundary_weights[:]}
            boundary = [point.take([1, 1], False)]
            boundary.extend(point.take(boundary_weights) for _ in range(2 * SIDE - 2))
            _require(any(boundary), "persistent mode requires a nonzero boundary")
            local_after = {"fair_origin": [1, 1], "differences": boundary_weights[:]}
        elif mode == "chain":
            model = "local_order1"
            boundary = []
            local_before = []
            local_after = []
            for length in (SIDE, SIDE - 1):
                previous = point.take([1, 1], False)
                boundary.append(previous)
                pair_by_previous = [[1, 1], [1, 1]]
                local_before.append({"fair_first": [1, 1],
                                     "transition_pairs": _copy_pairs(pair_by_previous)})
                for _ in range(length - 1):
                    previous = point.take(pair_by_previous[previous])
                    boundary.append(previous)
                local_after.append({"fair_first": [1, 1],
                                    "transition_pairs": _copy_pairs(pair_by_previous)})
        if mode in ("persistent", "chain"):
            b_lo, b_hi = point.lo, point.hi
            boundary_cell = point.cell()
            ideal_origin = 1.0
        if mode != "persistent":
            # In recheck this is an actual persistent boundary counter.  In
            # the original indexed branch it is a diagnostic shadow replay,
            # unused in the local-chain probabilities.  Zero escapes train
            # the pair from their known differences, flat parity does not.
            for bit in boundary[1:]:
                boundary_weights[bit] += 2
        g = _grid_from_border(boundary)
        defects = []
        before_interior = point.width()
        for i in range(1, SIDE):
            previous_d = 0
            for j in range(1, SIDE):
                c = _context(g, i, j, previous_d, force_single)
                d = point.take(contexts[c])
                defects.append(d)
                g[i][j] = g[i-1][j] ^ g[i][j-1] ^ g[i-1][j-1] ^ d
                previous_d = d
        code = point.cell()
        _require(bool(code), "empty arithmetic cell")
        _require(pos + len(code) <= MAX_RECORD_BITS, "arithmetic record exceeds format limit")
        _require(tail[pos:pos + len(code)] == code, "noncanonical arithmetic prefix or truncated record")
        joint = len(code)
        cell_span = [start + pos, start + pos + joint]
        pos += joint
        joint_ideal = _cost(point.width())
        ideal_interior = _cost(point.width() / before_interior)
        interior_interval = _interval(point.lo, point.hi)
    _require(pos <= MAX_RECORD_BITS, "record exceeds format limit")
    if framed_end is not None:
        _require(start + pos == framed_end, "record length mismatch")
    if _transform(g) != (boundary, defects):
        raise AssertionError("decoded transform disagrees with reconstructed grid")
    boundary_attribution = len(boundary_cell)
    interior_attribution = joint - (boundary_attribution if mode in ("persistent", "chain") else 0)
    if interior_attribution < 0:
        raise AssertionError("negative incremental interior width")
    boundary_ideal = _cost(b_hi - b_lo)
    if pos != len(tag_string) + flags + boundary_attribution + interior_attribution:
        raise AssertionError("record charge mismatch")
    if pos != len(tag_string) + flags + raw + joint:
        raise AssertionError("physical wire span mismatch")
    boundary_symbol_string = "".join(map(str, boundary))
    selector_string = tail[len(tag_string):len(tag_string) + flags]
    component = {
        "mode": mode,
        "mode_tag_bitstring": tag_string,
        "selector_bitstring": selector_string,
        "boundary_symbol_bitstring": boundary_symbol_string,
        "boundary_cell_bitstring": boundary_cell,
        "boundary_interval": _interval(b_lo, b_hi),
        "boundary_probability": _fraction(b_hi - b_lo),
        "boundary_attributed_bits": boundary_attribution,
        "boundary_ideal_bits": boundary_ideal,
        "boundary_weights_before": boundary_weights_before,
        "boundary_weights_after": boundary_weights[:],
        "boundary_model": model,
        "boundary_model_weights_before": local_before,
        "boundary_model_weights_after": local_after,
        "raw_boundary_bitstring": boundary_symbol_string if raw else "",
    }
    row = {
        "slot": slots_index, "mode": mode,
        "start_bit": start, "end_bit_exclusive": start + pos,
        "record_bitstring": tail[:pos],
        "mode_tag_bits": len(tag_string), "selector_bits": flags,
        "raw_boundary_bits": raw, "joint_cell_bits": joint, "record_bits": pos,
        "origin_ideal_bits": ideal_origin,
        "difference_ideal_bits": boundary_ideal - ideal_origin,
        "boundary_ideal_bits": boundary_ideal,
        "boundary_attributed_bits": boundary_attribution,
        "boundary_containment_attribution": boundary_attribution - boundary_ideal,
        "interior_ideal_bits": ideal_interior,
        "interior_attributed_bits": interior_attribution,
        "interior_containment_attribution": interior_attribution - ideal_interior,
        "record_ideal_bits": len(tag_string) + flags + boundary_ideal + ideal_interior,
        "joint_containment_excess": joint - joint_ideal,
        "origin": boundary[0], "top_ones": sum(boundary[1:SIDE]),
        "left_ones": sum(boundary[SIDE:]), "D_ones": sum(defects),
        "tag_span": [start, start + len(tag_string)], "selector_span": selector_span,
        "raw_boundary_span": raw_span, "raw_origin_span": origin_span,
        "joint_cell_span": cell_span, "grid": g, "boundary": boundary,
        "interior_defect_bitstring": "".join(map(str, defects)),
        "interior_weights_before": interior_weights_before,
        "interior_weights_after": _copy_pairs(contexts),
        "joint_interval": interior_interval,
        "boundary_component": component,
        **{k: component[k] for k in (
            "boundary_symbol_bitstring", "boundary_cell_bitstring", "boundary_interval",
            "boundary_probability", "boundary_weights_before", "boundary_weights_after",
            "boundary_model", "boundary_model_weights_before", "boundary_model_weights_after")},
    }
    spans = [s for s in (row["tag_span"], selector_span, raw_span, cell_span) if s is not None]
    if spans[0][0] != start or spans[-1][1] != start + pos or any(
            a[1] != b[0] for a, b in zip(spans, spans[1:])):
        raise AssertionError("noncontiguous record wire spans")
    return row, start + pos


def _initial():
    return [[1, 1] for _ in range(24)], [1, 1]


def _summarize(data, records, framing, contexts, boundary_weights, force_single, version):
    # Replay adaptive counts independently using decoded grids, not wire
    # parsing's transient state.  Only selected counting slots train models.
    counts = [[0, 0] for _ in range(24)]
    bc = [0, 0]
    for row in records:
        if row["mode"] == "flat":
            continue
        g = row["grid"]
        for bit in row["boundary"][1:]:
            bc[bit] += 1
        for i in range(1, SIDE):
            previous_d = 0
            for j in range(1, SIDE):
                c = _context(g, i, j, previous_d, force_single)
                d = g[i][j] ^ g[i-1][j] ^ g[i][j-1] ^ g[i-1][j-1]
                counts[c][d] += 1
                previous_d = d
    if counts != [[(w - 1) // 2 for w in p] for p in contexts] or bc != [
            (w - 1) // 2 for w in boundary_weights]:
        raise AssertionError("independent adaptive count replay disagrees")
    integer_cols = ("mode_tag_bits", "selector_bits", "raw_boundary_bits", "joint_cell_bits",
                    "record_bits", "boundary_attributed_bits", "interior_attributed_bits")
    float_cols = ("origin_ideal_bits", "difference_ideal_bits", "boundary_ideal_bits",
                  "boundary_containment_attribution", "interior_ideal_bits",
                  "interior_containment_attribution", "record_ideal_bits", "joint_containment_excess")

    def summ(rows):
        return {"n": len(rows), "modes": dict(Counter(r["mode"] for r in rows)),
                **{k: sum(r[k] for r in rows) for k in integer_cols},
                **{k: math.fsum(r[k] for r in rows) for k in float_cols}}

    totals = summ(records)
    flat = summ([r for r in records if r["mode"] == "flat"])
    counting = summ([r for r in records if r["mode"] != "flat"])
    framing_bits = sum(framing[k] for k in ("header", "directory", "terminator", "padding"))
    if totals["record_bits"] + framing_bits != 8 * len(data):
        raise AssertionError("physical charge mismatch")
    if totals["record_bits"] != sum(totals[k] for k in (
            "mode_tag_bits", "selector_bits", "boundary_attributed_bits", "interior_attributed_bits")):
        raise AssertionError("attributed record charge mismatch")
    return {"version": version, "force_single": force_single,
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "physical_bits": 8 * len(data), "indexed_bits": totals["record_bits"],
            "framing": framing, "totals": totals, "flat": flat, "counting": counting,
            "ideal_plus_actual_framing": totals["record_ideal_bits"] + framing_bits,
            "interior_counts_zero_one": counts, "boundary_counts_zero_one": bc,
            "records": records}


def decode_indexed(data, *, force_single=False, slots=32):
    """Decode the declared no-table indexed alphabet; slot lengths are on wire.

    ``slots`` and ``force_single`` are explicit external decoder parameters.
    No grid values, mode list, encoded lengths or learned counts are supplied.
    ``boundary_weights`` on old chain-only logs is the diagnostic shadow of
    the persistent difference pair, not a probability source for old chains.
    """
    _require(type(data) is bytes and type(slots) is int and slots > 0 and
             type(force_single) is bool, "expected immutable bytes, positive slots, bool force_single")
    _require(len(data) > slots, "truncated indexed directory or record data")
    lengths = [x + MIN_RECORD_BITS for x in data[:slots]]
    bits = _bits(data)
    pos = 8 * slots
    ctx, bw = _initial()
    rows = []
    for length in lengths:
        row, pos = _decode_record(bits, pos, len(rows), ctx, bw, force_single,
                                  framed_end=pos + length)
        rows.append(row)
    pad = -pos % 8
    _require(len(bits) == pos + pad and bits[pos:] == "0" * pad,
             "unexpected table, truncated record or noncanonical padding")
    return _summarize(data, rows, {"header": 0, "directory": 8 * slots,
                                  "terminator": 0, "padding": pad, "record_end": pos},
                      ctx, bw, force_single, "indexed")


def decode_sequential(data):
    """Decode B1 (24 contexts) or B2 (single-rate ablation), from bytes alone."""
    _require(type(data) is bytes and len(data) > 1 and
             data[0] in (CONTEXT_VERSION, POOLED_VERSION), "invalid sequential version or data")
    force_single = data[0] == POOLED_VERSION
    bits = _bits(data)
    ctx, bw = _initial()
    rows, pos = [], 8
    while pos < len(bits) and bits[pos] != "1":
        row, pos = _decode_record(bits, pos, len(rows), ctx, bw, force_single)
        rows.append(row)
    _require(bool(rows) and pos < len(bits) and bits[pos] == "1", "missing records or terminator")
    end = pos + 1
    pad = -end % 8
    _require(len(bits) == end + pad and bits[end:] == "0" * pad, "invalid sequential padding")
    return _summarize(data, rows, {"header": 8, "directory": 0, "terminator": 1,
                                  "padding": pad, "record_end": pos}, ctx, bw,
                      force_single, f"B{2 if force_single else 1}")
