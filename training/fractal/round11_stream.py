"""Round-11 extension of the unchanged round-10 indexed-slot byte envelope.

The reserved 00001 namespace adds contextual records.  A single 24-context
KT state is initialized before the first slot and updated only by StreamKT24
records, in physical stream order.  Neither fitted records nor fallbacks
train it; their selection is already evident from the wire.  All table
requirements likewise follow from parsed prefixes, not allocator metadata.
The recheck's extra record variant shares the same interior state and uses
a boundary KT pair advanced from all selected counting records; old record
bits and old-only accounting are unchanged.
"""
from __future__ import annotations

from hashlib import sha256

from . import round10_codec as r10_codec, round11_codec as codec
from . import round9_codec as legacy
from .round7_codec import transform
from .round10_stream import (
    COUNT, SIDE, SCALES, MIN_RECORD_BITS, MAX_RECORD_BITS,
    DIRECTORY_BITS_PER_SLOT, TABLE_WIDTHS, PREFIXES, DecodedRecord,
    DecodedStream, _table_payload, record_mode as old_record_mode, evaluate,
)


def record_mode(record):
    if isinstance(record, str) and record.startswith(codec.PERSISTENT_TAG):
        if any(b not in "01" for b in record):
            raise ValueError("invalid record bits")
        return codec.PERSISTENT_MODE
    if isinstance(record, str) and record.startswith("00001"):
        return codec.mode(record)
    return old_record_mode(record)


def table_mode(mode):
    return codec.TABLE_MODE.get(mode, mode if mode in TABLE_WIDTHS else None)


def _selected_tables(modes):
    needed = {table_mode(m) for m in modes}
    return tuple(m for m in TABLE_WIDTHS if m in needed)


def encode_stream(options, tables=None):
    """Frame real bit strings and only the required shared fitted tables."""
    records = tuple(o if isinstance(o, str) else o.record for o in options)
    if not records or any(not MIN_RECORD_BITS <= len(r) <= MAX_RECORD_BITS for r in records):
        raise ValueError("invalid indexed record lengths")
    required = _selected_tables(record_mode(r) for r in records)
    tables = {} if tables is None else tables
    if any(m not in tables for m in required):
        raise ValueError("missing selected frozen table")
    directory = "".join(format(len(r) - MIN_RECORD_BITS, "08b") for r in records)
    payload = directory + "".join(records)
    payload += "".join(_table_payload(tables[m], TABLE_WIDTHS[m]) for m in required)
    padded = payload + "0" * (-len(payload) % 8)
    return int(padded, 2).to_bytes(len(padded) // 8, "big")


def decode_stream(data, count=COUNT, *, force_single=False):
    """Recover grids/counts and persistent visits using the chosen configuration."""
    if type(data) is not bytes or type(count) is not int or count <= 0:
        raise ValueError("expected immutable bytes and a positive slot count")
    if len(data) < count:
        raise ValueError("truncated frame directory")
    lengths = tuple(d + MIN_RECORD_BITS for d in data[:count])
    bits = "".join(format(b, "08b") for b in data[count:])
    if len(bits) < sum(lengths):
        raise ValueError("truncated framed records")
    offset = 0
    records = []
    for length in lengths:
        records.append(bits[offset:offset+length])
        offset += length
    modes = tuple(record_mode(r) for r in records)
    tables = {}
    for mode in _selected_tables(modes):
        end = offset + 5 * TABLE_WIDTHS[mode]
        if end > len(bits):
            raise ValueError("truncated selected frozen table")
        tables[mode] = tuple(int(bits[i:i+5], 2) for i in range(offset, end, 5))
        offset = end
    pad = -offset % 8
    if len(bits) != offset + pad or any(b != "0" for b in bits[offset:]):
        raise ValueError("invalid trailing byte padding")
    decoded = []
    weights = codec.fresh_weights()
    counting_slots = []
    boundary_weights = codec.fresh_boundary_weights()
    for i, (mode, record) in enumerate(zip(modes, records)):
        if mode == codec.PERSISTENT_MODE:
            grid = codec.decode_persistent(record, weights, boundary_weights, size=SIDE,
                                           force_single=force_single)
            counting_slots.append(i)
            decoded.append(DecodedRecord(mode, record, grid, None, tuple(range(SCALES))))
        elif record.startswith("00001"):
            table = tables.get(table_mode(mode))
            if mode == "StreamKT24":
                grid = codec.decode(record, table=table, weights=weights, size=SIDE,
                                    force_single=force_single)
                counting_slots.append(i)
                codec.advance_boundary(boundary_weights, transform(grid)[0])
            else:
                grid = codec.decode(record, table=table, size=SIDE, force_single=force_single)
            decoded.append(DecodedRecord(mode, record, grid, None, tuple(range(SCALES))))
        elif mode in PREFIXES.values():
            grid = r10_codec.decode(record, table=tables.get(mode), size=SIDE,
                                    force_single=force_single)
            decoded.append(DecodedRecord(mode, record, grid, None, tuple(range(SCALES))))
        elif mode.startswith("fallback"):
            scale, fallback = legacy.decode_fallback(record, SIDE)
            decoded.append(DecodedRecord(mode, record, None, fallback, tuple(range(scale+1))))
        else:
            grid = legacy.decode_lossless(record, SIDE)
            decoded.append(DecodedRecord(mode, record, grid, None, tuple(range(SCALES))))

    counter_counts = [[(w - 1) // 2 for w in pair] for pair in weights]
    # Independent check from the decoded grids, not source or fitter.
    check = [[0, 0] for _ in weights]
    for i in counting_slots:
        for c, d in r10_codec.context_symbols(decoded[i].grid, 24, force_single=force_single):
            check[c][d] += 1
    if check != counter_counts:
        raise AssertionError("decoded KT counts disagree with independent replay")
    visits = [sum(pair) for pair in counter_counts]
    table_bits = sum(5 * len(t) for t in tables.values())
    indexed = sum(lengths) + table_bits
    directory = count * DIRECTORY_BITS_PER_SLOT
    if indexed + directory + pad != 8 * len(data):
        raise AssertionError("byte envelope charge mismatch")
    accounting = {
        "record_bits": sum(lengths), "table_bits": table_bits,
        "table_bits_by_mode": {m: 5 * len(t) for m, t in tables.items()},
        "indexed_bits": indexed, "frame_directory_bits": directory,
        "byte_padding_bits": pad, "physical_bits": 8 * len(data),
        "physical_bytes": len(data), "sha256": sha256(data).hexdigest(),
        "hex": data.hex(), "record_lengths": list(lengths),
        "counting": {"slots": counting_slots, "context_pairs": len(weights),
                     "scalar_counts": 2 * len(weights),
                     "visited_contexts": sum(n > 0 for n in visits),
                     "counts_zero_one": counter_counts, "visits": visits,
                     "total_visits": sum(visits), "transmitted_parameter_bits": 0},
    }
    if codec.PERSISTENT_MODE in modes:
        boundary_counts = [(w - 1) // 2 for w in boundary_weights]
        independently_counted = [0, 0]
        for i in counting_slots:
            for bit in transform(decoded[i].grid)[0][1:]:
                independently_counted[bit] += 1
        assert boundary_counts == independently_counted
        accounting["counting"]["boundary_counts_zero_one"] = boundary_counts
        accounting["counting"]["boundary_transmitted_parameter_bits"] = 0
    return DecodedStream(tuple(decoded), tables, accounting)
