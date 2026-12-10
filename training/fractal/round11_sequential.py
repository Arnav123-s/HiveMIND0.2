"""Self-delimiting sequential log for the recheck's full-retention alphabet.

The version byte B1 specifies side 16, five complete scales, no fitted
tables, and three allowed record types: flat plaquette (0010), StreamKT24
(0000111, any of its existing escapes), and the persistent boundary version.
Experimental B2 has the identical layout, but uses context 0 for every
interior D. The version byte, not an uncharged external setting, identifies
the control to a sequential decoder. The historical B1 wire is unchanged.
Their original indexed record bitstrings are concatenated *unchanged*.
All start with 0; a 1 at a record boundary terminates the log, followed by
only the zero bits necessary to pad the final byte. The decoder needs
neither the slot count nor any per-record lengths.

For an arithmetic record, a shortest contained dyadic cell is prefix-free
given the causal state and known number of symbols. An earlier prefix could
be valid only if its bigger cell were contained in some final interval.
That interval would overlap the true final interval, and therefore would
be the same interval, contradicting the shortest-cell rule. The inverse
tries successively longer prefixes, independently verifies containment,
then checks the canonical shortest cell. This is a deliberately simple
reference reader, not a streaming-throughput optimization.

Other indexed modes (lossy fallback, hybrid/Rice, frozen tables, etc.) are
outside this standalone alphabet. No savings are claimed for those modes.
"""
from __future__ import annotations

from hashlib import sha256

from . import round7_codec as transform
from . import round9_codec as legacy
from . import round10_codec as interior
from . import round11_codec as codec
from .round10_stream import DecodedRecord, DecodedStream, MAX_RECORD_BITS, SIDE, SCALES

HEADER = b"\xb1"
SINGLE_HEADER = b"\xb2"
TERMINATOR = "1"
FLAT_TAG = "0010"
FLAT_BITS = len(FLAT_TAG) + 2 * SIDE - 1


def _mode(record):
    if not isinstance(record, str) or any(b not in "01" for b in record):
        raise ValueError("invalid sequential record bits")
    if record.startswith(FLAT_TAG):
        return "plaquette"
    if record.startswith(codec.TAGS["StreamKT24"]):
        return "StreamKT24"
    if record.startswith(codec.PERSISTENT_TAG):
        return codec.PERSISTENT_MODE
    raise ValueError("unsupported sequential record mode")


def _decode_arithmetic(record, mode, weights, boundary_weights, *, force_single=False):
    """Decode transactionally into fresh copies; caller owns the old state."""
    w = [pair[:] for pair in weights]
    b = boundary_weights[:]
    if mode == codec.PERSISTENT_MODE:
        grid = codec.decode_persistent(record, w, b, size=SIDE, force_single=force_single)
    else:
        grid = codec.decode(record, weights=w, size=SIDE, force_single=force_single)
        codec.advance_boundary(b, transform.transform(grid)[0])
    return grid, w, b


def _check_canonical(record, mode, grid, weights, boundary_weights, *, force_single=False):
    w = [pair[:] for pair in weights]
    if mode == codec.PERSISTENT_MODE:
        expected = codec.encode_persistent(grid, w, boundary_weights[:], force_single=force_single)
    else:
        expected = codec.encode(grid, mode, weights=w, boundary_mode=codec.boundary_mode(record),
                                force_single=force_single)
    if expected != record:
        raise ValueError("noncanonical sequential arithmetic cell")


def _take_record(bits, offset, weights, boundary_weights, *, force_single=False):
    """Recover a record from the log's next bit; no end offset is supplied."""
    mode = _mode(bits[offset:offset + MAX_RECORD_BITS])
    if mode == "plaquette":
        record = bits[offset:offset + FLAT_BITS]
        grid = legacy.decode_lossless(record, SIDE)
        return DecodedRecord(mode, record, grid, None, tuple(range(SCALES)))

    # Include the known prefix/selector and raw boundary field if present;
    # there must be at least one bit of arithmetic payload after them.
    if mode == codec.PERSISTENT_MODE:
        start = len(codec.PERSISTENT_TAG) + 1
    else:
        choice, header = codec._escape(bits[offset:], mode)
        start = header + (2 * SIDE - 1 if choice == "raw" else 0) + 1
    remaining = len(bits) - offset
    for length in range(start, min(MAX_RECORD_BITS, remaining) + 1):
        record = bits[offset:offset + length]
        try:
            grid, w, b = _decode_arithmetic(record, mode, weights, boundary_weights, force_single=force_single)
        except ValueError:
            continue
        _check_canonical(record, mode, grid, weights, boundary_weights, force_single=force_single)
        weights[:] = w
        boundary_weights[:] = b
        return DecodedRecord(mode, record, grid, None, tuple(range(SCALES)))
    raise ValueError("truncated or invalid sequential arithmetic record")


def encode_stream(options, *, force_single=False):
    """Emit a byte log of canonical, valid records, preserving every bit."""
    records = tuple(o if isinstance(o, str) else o.record for o in options)
    if not records:
        raise ValueError("empty sequential stream")
    weights, boundary_weights = codec.fresh_weights(), codec.fresh_boundary_weights()
    for record in records:
        mode = _mode(record)
        if mode == "plaquette":
            legacy.decode_lossless(record, SIDE)
        else:
            if len(record) > MAX_RECORD_BITS:
                raise ValueError("record exceeds sequential alphabet's maximum length")
            grid, w, b = _decode_arithmetic(record, mode, weights, boundary_weights, force_single=force_single)
            _check_canonical(record, mode, grid, weights, boundary_weights, force_single=force_single)
            weights, boundary_weights = w, b
    payload = "".join(records) + TERMINATOR
    pad = -len(payload) % 8
    payload += "0" * pad
    return (SINGLE_HEADER if force_single else HEADER) + int(payload, 2).to_bytes(len(payload) // 8, "big")


def decode_stream(data):
    """Read the standalone bytes with no count, family, or length metadata."""
    if type(data) is not bytes or data[:1] not in (HEADER, SINGLE_HEADER):
        raise ValueError("invalid sequential container header")
    force_single = data[:1] == SINGLE_HEADER
    bits = "".join(format(b, "08b") for b in data[len(HEADER):])
    offset = 0
    weights = codec.fresh_weights()
    boundary_weights = codec.fresh_boundary_weights()
    records = []
    while offset < len(bits) and bits[offset] != TERMINATOR:
        rec = _take_record(bits, offset, weights, boundary_weights, force_single=force_single)
        records.append(rec)
        offset += rec.bits
    if not records:
        raise ValueError("empty sequential stream")
    if offset >= len(bits):
        raise ValueError("missing sequential terminator")
    record_bits = offset
    offset += len(TERMINATOR)
    pad = -offset % 8
    if len(bits) != offset + pad or any(b != "0" for b in bits[offset:]):
        raise ValueError("invalid sequential byte padding")

    # Reconcile adaptive state independently from the byte-derived grids.
    visits = [[0, 0] for _ in weights]
    boundary_visits = [0, 0]
    for rec in records:
        if rec.mode != "plaquette":
            for c, d in interior.context_symbols(rec.grid, 24, force_single=force_single):
                visits[c][d] += 1
            for d in transform.transform(rec.grid)[0][1:]:
                boundary_visits[d] += 1
    if [[(w - 1) // 2 for w in pair] for pair in weights] != visits:
        raise AssertionError("sequential interior counter mismatch")
    if [(w - 1) // 2 for w in boundary_weights] != boundary_visits:
        raise AssertionError("sequential boundary counter mismatch")

    physical = 8 * len(data)
    header_bits = 8 * len(HEADER)
    if header_bits + record_bits + len(TERMINATOR) + pad != physical:
        raise AssertionError("sequential charge mismatch")
    accounting = {
        "header_bits": header_bits,
        "record_bits": record_bits,
        "table_bits": 0,
        "indexed_bits": record_bits,
        "frame_directory_bits": 0,
        "terminator_bits": len(TERMINATOR),
        "byte_padding_bits": pad,
        "physical_bits": physical,
        "physical_bytes": len(data),
        "sha256": sha256(data).hexdigest(),
        "hex": data.hex(),
        "record_lengths": [rec.bits for rec in records],
        "interior_counts_zero_one": visits,
        "boundary_counts_zero_one": boundary_visits,
    }
    return DecodedStream(tuple(records), {}, accounting)
