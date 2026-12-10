"""Round 9 wire format: enumerative hybrid positions and exact count ladder.

Logical bit strings use the same externally framed slots and known grid side
as rounds 6--8. Pure and raw keep their two-bit mode tags. The hybrid base
keeps round 6's flat/nonflat prefix and boundary flag, then uses one bit to
select Rice or enumerative coding for a nonempty defect list. Enumerative
defects also need their cardinality, stored in the minimum fixed-width field
for 1..(side-1)**2. Exception cardinality is Elias gamma as in round 8, and
the exception payload is exactly ceil(log2 binomial(side**2, |F|)) bits.

Scale 0 retains the original one-bit fallback tag: a count in 0..256 needs
nine bits, so a two-bit tag cannot meet the requested ten-bit charge. Its
first bit is 1 and its externally framed length disambiguates it from other
fallbacks and raw, while pure/hybrid both begin with 0. All other modes use
round 8's two-bit tags. Fallbacks do not guess ambiguous finer counts.
"""
from __future__ import annotations

from functools import lru_cache
from math import comb

from . import round2_sieve as repo
from . import round7_codec as old
from . import round8_codec as r8
from .round6_part_b import _check_record, gaps, rice_cost, rice_encode

MODE_TAGS = {"plaquette": "00", "hybrid": "01", "fallback": "10", "raw": "11"}
FALLBACK_SCALES = (0, 1, 2, 3)
SIDE = 16


def _bitfield(value: int, width: int) -> str:
    if not 0 <= value < 1 << width:
        raise ValueError("value outside bit field")
    return format(value, f"0{width}b") if width else ""


def gamma_bits(value: int) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("gamma requires a positive integer")
    return 2 * value.bit_length() - 1


@lru_cache(maxsize=16)
def _widths(n: int) -> tuple[int, ...]:
    return tuple((comb(n, k) - 1).bit_length() for k in range(n + 1))


def entropy_bits(n: int, k: int) -> int:
    """Exact integer ceil(log2 C(n,k)); C=1 has zero payload bits."""
    if not isinstance(n, int) or not isinstance(k, int) or not 0 <= k <= n:
        raise ValueError("invalid subset cardinality")
    return _widths(n)[k]


def encode_subset(positions, n: int) -> str:
    """Combinatorial number system (colex): rank = sum C(p_i, i+1)."""
    positions = tuple(positions)
    if type(n) is not int or n < 0:
        raise ValueError("invalid subset universe")
    if any(type(p) is not int or not 0 <= p < n for p in positions):
        raise ValueError("position outside subset universe")
    if any(a >= b for a, b in zip(positions, positions[1:])):
        raise ValueError("subset positions must be strictly increasing")
    rank = sum(comb(p, i) for i, p in enumerate(positions, 1))
    return _bitfield(rank, entropy_bits(n, len(positions)))


def decode_subset(payload: str, n: int, count: int) -> tuple[int, ...]:
    """Unrank a fixed-cardinality sorted subset; reject unused binary ranks."""
    width = entropy_bits(n, count)
    if not isinstance(payload, str) or len(payload) != width or any(b not in "01" for b in payload):
        raise ValueError("invalid enumerative payload or length")
    rank = int(payload, 2) if payload else 0
    if rank >= comb(n, count):
        raise ValueError("enumerative rank outside cardinality range")
    positions = []
    p = n - 1
    for k in range(count, 0, -1):
        while comb(p, k) > rank:
            p -= 1
        rank -= comb(p, k)
        positions.append(p)
        p -= 1
    assert rank == 0
    return tuple(reversed(positions))


def _defect_encoding(boundary, positions, size: int) -> tuple[str, dict]:
    """Return the actual framed base and its independently itemized charge."""
    boundary = tuple(boundary)
    positions = tuple(positions)
    boundary_payload = "".join(map(str, boundary))
    n = (size - 1) ** 2
    if not positions:
        base = "10" + boundary_payload
        return base, {
            "base_prefix_bits": 2, "boundary_flag_bits": 0, "boundary_bits": 2 * size - 1,
            "defect_mode": "flat", "defect_selector_bits": 0, "defect_count": 0,
            "defect_count_bits": 0, "rice_parameter_bits": 0, "defect_payload_bits": 0,
            "rice_gap_payload_bits": 0, "enumerative_payload_bits": 0,
            "base_bits": len(base),
        }
    head = "11" + ("1" + boundary_payload if any(boundary) else "0")
    values = gaps(positions)
    rice_len, k = min((rice_cost(values, k), k) for k in range(8))
    enum_len = entropy_bits(n, len(positions))
    count_width = n.bit_length()
    # Comparison includes required branch metadata. Ties keep Rice, as in
    # round 6's minimum-parameter convention.
    rice = 3 + rice_len <= count_width + enum_len
    if rice:
        body = "0" + _bitfield(k, 3) + rice_encode(values, k)
    else:
        body = "1" + _bitfield(len(positions), count_width) + encode_subset(positions, n)
    base = head + body
    return base, {
        "base_prefix_bits": 2, "boundary_flag_bits": 1, "boundary_bits": len(head) - 3,
        "defect_mode": "rice" if rice else "enumerative", "defect_selector_bits": 1,
        "defect_count": len(positions), "defect_count_bits": 0 if rice else count_width,
        "rice_parameter_bits": 3 if rice else 0, "defect_payload_bits": rice_len if rice else enum_len,
        "rice_gap_payload_bits": rice_len, "enumerative_payload_bits": enum_len,
        "base_bits": len(base),
    }


def encode_hybrid_base(grid) -> str:
    grid = old._binary_grid(grid)
    boundary, positions = old.transform(grid)
    return _defect_encoding(boundary, positions, len(grid))[0]


def decode_hybrid_base(record: str, size: int):
    old._check_size(size)
    _check_record(record)
    boundary_width = 2 * size - 1
    if record[:2] == "10":
        if len(record) != 2 + boundary_width:
            raise ValueError("invalid flat hybrid base length")
        return old.reconstruct(map(int, record[2:]), (), size)
    if record[:2] != "11" or len(record) < 4:
        raise ValueError("invalid nonflat hybrid base header")
    offset = 3
    if record[2] == "1":
        boundary = tuple(map(int, record[offset:offset + boundary_width]))
        if len(boundary) != boundary_width or not any(boundary):
            raise ValueError("invalid nonzero boundary payload")
        offset += boundary_width
    else:
        boundary = (0,) * boundary_width
    if len(record) <= offset:
        raise ValueError("missing defect selector")
    selector = record[offset]
    offset += 1
    n = (size - 1) ** 2
    if selector == "0":
        if len(record) <= offset + 3:
            raise ValueError("missing Rice parameter or positions")
        k = int(record[offset:offset + 3], 2)
        positions = old.rice_decode_positions(record[offset + 3:], k, size)
    else:
        width = n.bit_length()
        if len(record) < offset + width:
            raise ValueError("truncated enumerative cardinality")
        count = int(record[offset:offset + width], 2)
        if not 1 <= count <= n:
            raise ValueError("invalid nonflat defect cardinality")
        positions = decode_subset(record[offset + width:], n, count)
    if not positions:
        raise ValueError("nonflat hybrid base has no defects")
    return old.reconstruct(boundary, positions, size)


def _hybrid_parts(grid, flips):
    grid = old._binary_grid(grid)
    size = len(grid)
    flips = r8._validated_flips(flips, size)
    base_grid = r8.toggle_cells(grid, flips)
    boundary, positions = old.transform(base_grid)
    base, ledger = _defect_encoding(boundary, positions, size)
    count = r8._gamma(len(flips) + 1)
    payload = encode_subset(flips, size * size)
    record = MODE_TAGS["hybrid"] + count + base + payload
    ledger = {
        "mode_tag_bits": 2, "flip_count": len(flips), "flip_count_bits": len(count),
        "exception_payload_bits": len(payload), **ledger, "total_bits": len(record),
    }
    return record, ledger


def encode_hybrid(grid, flips) -> str:
    """Encode a real sorted exception subset; neither list uses fractional bits."""
    return _hybrid_parts(grid, flips)[0]


def hybrid_cost_ledger(grid, flips) -> dict:
    return _hybrid_parts(grid, flips)[1]


def decode_hybrid(record: str, size: int):
    _require_mode(record, "hybrid", size)
    count_plus_one, start = r8._read_gamma(record, 2)
    count = count_plus_one - 1
    n = size * size
    if count > n:
        raise ValueError("too many exceptions")
    width = entropy_bits(n, count)
    end = len(record) - width
    if end <= start:
        raise ValueError("missing base or truncated exceptions")
    base = decode_hybrid_base(record[start:end], size)
    flips = decode_subset(record[end:], n, count)
    return r8.toggle_cells(base, flips)


@lru_cache(maxsize=131_072)
def _hybrid_position_field_bits(defects: int, size: int) -> int:
    """Minimum nonempty position field, including mode-specific metadata.

    Rice's lower bound is used only to avoid expensive scans when enum is
    already no dearer. See round 8 bounds: with count n and last+1=M,
    Rice payload >= k*n + max(n, ceil(M/2**k)).
    """
    count = defects.bit_count()
    end = defects.bit_length()
    n = (size - 1) ** 2
    enum = n.bit_length() + entropy_bits(n, count)
    rice_lb = min(k * count + max(count, (end + (1 << k) - 1) >> k)
                  for k in range(8))
    if enum <= 3 + rice_lb:
        return enum + 1
    return 1 + min(enum, 3 + r8._rice_payload_bits(defects))


def hybrid_base_bits(boundary_mask: int, defects_mask: int, size: int) -> int:
    """Exact nonserializing hybrid base price, used by flip search."""
    if not defects_mask:
        return 2 * size + 1
    return (3 + (2 * size - 1 if boundary_mask else 0)
            + _hybrid_position_field_bits(defects_mask, size))


def hybrid_bits(boundary_mask: int, defects_mask: int, flip_count: int, size: int) -> int:
    return (2 + gamma_bits(flip_count + 1) + entropy_bits(size * size, flip_count)
            + hybrid_base_bits(boundary_mask, defects_mask, size))


def _check_scale(size: int, scale: int) -> None:
    old._check_size(size)
    if type(scale) is not int or scale not in FALLBACK_SCALES or 1 << scale > size:
        raise ValueError("invalid fallback scale")


def fallback_bits(size: int, scale: int) -> int:
    """Total framed charges including tags, not uncharged padding or floats."""
    _check_scale(size, scale)
    radix = (size >> scale) ** 2 + 1
    packed_width = (radix ** (4 ** scale) - 1).bit_length()
    if scale == 0:
        return 1 + packed_width
    if scale == 3:
        return 2 + packed_width
    # Preserve the old 29/81-bit charges at side 16. Radix packing makes
    # room for our two-bit tag in the existing fixed length.
    return max(old.fallback_bits(size, scale), 2 + packed_width)


def mode(record: str, size: int = SIDE) -> str:
    old._check_size(size)
    _check_record(record)
    if len(record) == fallback_bits(size, 0) and record[0] == "1":
        return "fallback0"
    if len(record) < 2:
        raise ValueError("missing mode tag")
    prefix = record[:2]
    if prefix == MODE_TAGS["fallback"]:
        for scale in FALLBACK_SCALES[1:]:
            if 1 << scale <= size and len(record) == fallback_bits(size, scale):
                return f"fallback{scale}"
        raise ValueError("invalid framed fallback length")
    return {tag: name for name, tag in MODE_TAGS.items()}[prefix]


def _require_mode(record, expected: str, size: int) -> None:
    if mode(record, size) != expected:
        raise ValueError(f"expected {expected} record")


def encode_plaquette(grid) -> str:
    return r8.encode_plaquette(grid)


def decode_plaquette(record: str, size: int):
    _require_mode(record, "plaquette", size)
    return old.decode_plaquette(record[2:], size)


def encode_raw(grid) -> str:
    return r8.encode_raw(grid)


def decode_raw(record: str, size: int):
    _require_mode(record, "raw", size)
    return r8.decode_raw(record, size)


def decode_lossless(record: str, size: int):
    name = mode(record, size)
    if name.startswith("fallback"):
        raise ValueError("fallback is not a lossless grid record")
    return {"plaquette": decode_plaquette, "hybrid": decode_hybrid, "raw": decode_raw}[name](record, size)


def encode_fallback(grid, scale: int) -> str:
    grid = old._binary_grid(grid)
    size = len(grid)
    _check_scale(size, scale)
    side = size >> scale
    radix = side ** 2 + 1
    tag = "1" if scale == 0 else MODE_TAGS["fallback"]
    packed, factor = 0, 1
    for i in range(0, size, side):
        for j in range(0, size, side):
            packed += factor * repo.direct_count(grid, i, j, side)
            factor *= radix
    return tag + _bitfield(packed, fallback_bits(size, scale) - len(tag))


def decode_fallback(record: str, size: int) -> tuple[int, repo.FlatCountArray]:
    name = mode(record, size)
    if not name.startswith("fallback"):
        raise ValueError("expected fallback record")
    scale = int(name[-1])
    level = size.bit_length() - 1 - scale
    side = 1 << level
    radix = side ** 2 + 1
    count = 4 ** scale
    packed = int(record[1 if scale == 0 else 2:], 2)
    if packed >= radix ** count:
        raise ValueError("fallback count payload outside range")
    width = (radix - 1).bit_length()
    payload = 0
    for i in range(count):
        packed, value = divmod(packed, radix)
        payload |= value << (i * width)
    return scale, repo.FlatCountArray(size, level, payload)


def verify_fallback(grid, record: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Check every identifiable count; award only nominal retained scales."""
    grid = old._binary_grid(grid)
    size = len(grid)
    scale, state = decode_fallback(record, size)
    nominal = tuple(range(scale + 1))
    exact = []
    for s in range(size.bit_length()):
        side = size >> s
        complete = True
        for i in range(0, size, side):
            for j in range(0, size, side):
                value, _ = repo.recover_query(state, i, j, side)
                if value is None:
                    complete = False
                elif value != repo.direct_count(grid, i, j, side):
                    raise AssertionError("incorrect recovered fallback count")
        if complete:
            exact.append(s)
    if not all(s in exact for s in nominal):
        raise AssertionError("missing nominal retained fallback scale")
    return nominal, tuple(s for s in exact if s not in nominal)
