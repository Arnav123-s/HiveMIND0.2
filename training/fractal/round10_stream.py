"""Byte envelope and independent decoded scoring for round 10.

Round 9 gives each slot an externally supplied exact bit length. Preserve
that indexed-slot accounting, including all the legacy record bits and new
tags and probability tables. For a physical serialization, supply the
framing explicitly: one byte per slot (length minus 3), then the concatenated
records, then selected frozen tables in fixed mode order, then zero padding
to the final byte. The known side (16) and slot count (32 by default) are the
fixture contract, not hidden per-pattern metadata. No table-presence or mode
side channel is needed: both are determined by the record prefixes.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from . import round9_codec as legacy
from . import round2_sieve as repo

SIDE = 16
COUNT = 32
SCALES = 5
TABLE_WIDTHS = {"Frozen3": 3, "Frozen24": 24}
PREFIXES = {"00000": "KT3", "00010": "Frozen3", "00011": "Frozen24"}
MIN_RECORD_BITS = 3
MAX_RECORD_BITS = 258
DIRECTORY_BITS_PER_SLOT = 8


@dataclass(frozen=True)
class DecodedRecord:
    mode: str
    record: str
    grid: tuple[tuple[int, ...], ...] | None
    fallback: repo.FlatCountArray | None
    nominal_scales: tuple[int, ...]

    @property
    def bits(self) -> int:
        return len(self.record)

    @property
    def score(self) -> int:
        return len(self.nominal_scales)


@dataclass(frozen=True)
class DecodedStream:
    records: tuple[DecodedRecord, ...]
    tables: dict[str, tuple[int, ...]]
    accounting: dict


def record_mode(record: str) -> str:
    """Recognize the reserved round-9 prefixes without allocation metadata."""
    if not isinstance(record, str) or not record or any(b not in "01" for b in record):
        raise ValueError("invalid record bits")
    for prefix, mode in PREFIXES.items():
        if record.startswith(prefix):
            return mode
    if record.startswith("000"):
        raise ValueError("invalid or reserved contextual mode")
    return legacy.mode(record, SIDE)


def _selected_table_modes(modes):
    selected = set(modes)
    return tuple(name for name in TABLE_WIDTHS if name in selected)


def _table_payload(table, width: int) -> str:
    table = tuple(table)
    if len(table) != width or any(type(q) is not int or not 0 <= q < 32 for q in table):
        raise ValueError("frozen table must contain the declared number of 5-bit integers")
    return "".join(format(q, "05b") for q in table)


def encode_stream(options, tables=None) -> bytes:
    """Emit MSB-first physical bytes; only tables referenced by records are sent.

    Options may be actual bit strings or Option objects. The Option's name,
    advertised score, and other metadata have no representation in the wire.
    Data longer than 258 record bits is unnecessary on the offered menu:
    raw has the same full score at 258 bits and strictly dominates it.
    """
    records = tuple(o if isinstance(o, str) else o.record for o in options)
    if not records:
        raise ValueError("empty stream")
    for record in records:
        if not MIN_RECORD_BITS <= len(record) <= MAX_RECORD_BITS:
            raise ValueError("record length outside physical frame range (3..258)")
    modes = tuple(record_mode(record) for record in records)
    tables = {} if tables is None else tables
    required = _selected_table_modes(modes)
    if any(mode not in tables for mode in required):
        raise ValueError("missing selected frozen table")
    directory = "".join(format(len(r) - MIN_RECORD_BITS, "08b") for r in records)
    payload = directory + "".join(records)
    payload += "".join(_table_payload(tables[mode], TABLE_WIDTHS[mode])
                       for mode in required)
    padded = payload + "0" * (-len(payload) % 8)
    return int(padded, 2).to_bytes(len(padded) // 8, "big")


def decode_stream(data: bytes, count: int = COUNT, force_single: bool = False) -> DecodedStream:
    """Parse only bytes, then independently decode each framed record.

    Count and grid side are the sole geometry known to the decoder. The
    probability table(s) are read from the bytes, not passed in by the
    fitter. The force_single flag is only the externally configured
    context-removed experimental codec (not a data-dependent choice).
    """
    if type(data) is not bytes or type(count) is not int or count <= 0:
        raise ValueError("expected an immutable byte stream and a positive slot count")
    if len(data) < count:
        raise ValueError("truncated frame length directory")
    # The directory is exactly byte-aligned. Its bytes are unsigned offsets.
    lengths = tuple(d + MIN_RECORD_BITS for d in data[:count])
    bits = "".join(format(b, "08b") for b in data[count:])
    record_bits = sum(lengths)
    if len(bits) < record_bits:
        raise ValueError("truncated framed records")
    offset = 0
    records = []
    for n in lengths:
        record = bits[offset:offset+n]
        records.append(record)
        offset += n
    modes = tuple(record_mode(r) for r in records)
    tables = {}
    for mode in _selected_table_modes(modes):
        width = TABLE_WIDTHS[mode]
        if offset + 5 * width > len(bits):
            raise ValueError("truncated selected frozen probability table")
        tables[mode] = tuple(int(bits[p:p+5], 2) for p in range(offset, offset+5*width, 5))
        offset += 5 * width
    padding = -offset % 8
    if len(bits) != offset + padding or any(b != "0" for b in bits[offset:]):
        raise ValueError("invalid trailing physical byte padding")

    decoded = []
    for mode, record in zip(modes, records):
        if mode in PREFIXES.values():
            # Separate context decoder reconstructs the source from preceding
            # decoded symbols, not the encoder's original-grid context list.
            from . import round10_codec as contextual
            grid = contextual.decode(record, table=tables.get(mode), force_single=force_single)
            decoded.append(DecodedRecord(mode, record, grid, None, tuple(range(SCALES))))
        elif mode.startswith("fallback"):
            scale, state = legacy.decode_fallback(record, SIDE)
            decoded.append(DecodedRecord(mode, record, None, state, tuple(range(scale+1))))
        else:
            grid = legacy.decode_lossless(record, SIDE)
            decoded.append(DecodedRecord(mode, record, grid, None, tuple(range(SCALES))))

    table_bits = sum(5 * len(t) for t in tables.values())
    indexed = record_bits + table_bits
    directory_bits = count * DIRECTORY_BITS_PER_SLOT
    accounting = {
        "record_bits": record_bits,
        "table_bits": table_bits,
        "table_bits_by_mode": {name: 5 * len(q) for name, q in tables.items()},
        "indexed_bits": indexed,
        "frame_directory_bits": directory_bits,
        "byte_padding_bits": padding,
        "physical_bits": 8 * len(data),
        "physical_bytes": len(data),
        "sha256": sha256(data).hexdigest(),
        "hex": data.hex(),
        "record_lengths": list(lengths),
    }
    if indexed + directory_bits + padding != 8 * len(data):
        raise AssertionError("inconsistent physical frame accounting")
    return DecodedStream(tuple(decoded), tables, accounting)


def evaluate(decoded: DecodedStream, stream) -> dict:
    """Verify all known counts against source and score decoded data alone.

    Round 9's nominal score is retained: a valid decoded fallback record
    contributes its nominal complete levels, even if saturation proves
    extra finer levels. Partial credit separately counts exactly inferable
    blocks at each scale (no guesses), all blocks weighted equally within
    each pattern/scale. Equal-area blocks make it the same as area-weighted
    coverage. Source grids are used solely to check decoded correctness.
    """
    stream = tuple(stream)
    if len(stream) != len(decoded.records):
        raise ValueError("source stream length mismatch")
    per_pattern = []
    noisy_full = 0
    for index, ((family, source), record) in enumerate(zip(stream, decoded.records)):
        source = tuple(tuple(row) for row in source)
        if len(source) != SIDE or any(len(row) != SIDE or any(x not in (0, 1) for x in row)
                                     for row in source):
            raise ValueError("expected binary grids of side 16")
        if record.grid is not None and record.grid != source:
            raise AssertionError(f"wrong lossless decoded grid at slot {index}")
        known_counts = []
        scale_fractions = []
        for scale in range(SCALES):
            side = SIDE >> scale
            nblocks = (SIDE // side) ** 2
            known = 0
            for i in range(0, SIDE, side):
                for j in range(0, SIDE, side):
                    if record.grid is not None:
                        value = repo.direct_count(record.grid, i, j, side)
                    else:
                        value, _ = repo.recover_query(record.fallback, i, j, side)
                    if value is not None:
                        if value != repo.direct_count(source, i, j, side):
                            raise AssertionError(f"wrong decoded count at slot {index}, scale {scale}, ({i},{j})")
                        known += 1
            if scale in record.nominal_scales and known != nblocks:
                raise AssertionError(f"incomplete nominal decoded scale at slot {index}")
            known_counts.append(known)
            scale_fractions.append(known/nblocks)
        complete = tuple(s for s, coverage in enumerate(scale_fractions) if coverage == 1)
        score = sum(s in complete for s in record.nominal_scales)
        noisy_full += int(family == "noisy_parity" and score == SCALES)
        per_pattern.append({
            "index": index,
            "family": family,
            "mode": record.mode,
            "bits": record.bits,
            "score": score,
            "nominal_scales": list(record.nominal_scales),
            "actual_complete_scales": list(complete),
            "known_counts_by_scale": known_counts,
            "partial_by_scale": scale_fractions,
            "partial_credit": sum(scale_fractions)/SCALES,
        })
    n = len(per_pattern)
    score = sum(p["score"] for p in per_pattern)
    means = [sum(p["partial_by_scale"][s] for p in per_pattern)/n for s in range(SCALES)]
    return {
        "exact_pattern_scales": score,
        "total_pattern_scales": n * SCALES,
        "noisy_full": noisy_full,
        "partial_credit": sum(means)/SCALES,
        "partial_by_scale": means,
        "actual_complete_scales": sum(len(p["actual_complete_scales"]) for p in per_pattern),
        "bits_per_exact_scale": decoded.accounting["indexed_bits"]/score,
        "physical_bits_per_exact_scale": decoded.accounting["physical_bits"]/score,
        "patterns": per_pattern,
    }
