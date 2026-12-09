"""Round 7: size-generalized round-6 plaquette records and allocation.

All charges are logical bit-string lengths in externally framed pattern slots.
The grid side is known to the decoder. Keep round 6's three complete-level
fallback points, two plaquette prefixes, and 3-bit Rice-parameter field.
"""
from __future__ import annotations

from . import round2_sieve as repo
from .round6_part_b import (
    FALLBACK_SCALES,
    GRID,
    Option,
    _check_record,
    allocate,
    gaps,
    rice_cost,
    rice_encode,
)


def _check_size(size: int) -> None:
    if not isinstance(size, int) or size < 4 or size & (size - 1):
        raise ValueError("expected a power-of-two side of at least 4")


def _binary_grid(grid) -> GRID:
    size = len(grid)
    _check_size(size)
    if any(len(row) != size or any(x not in (0, 1) for x in row) for row in grid):
        raise ValueError("expected a square binary grid")
    return tuple(tuple(map(int, row)) for row in grid)


def transform(grid) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the 2*size-1 boundary differences and sorted row-major D ones."""
    grid = _binary_grid(grid)
    size = len(grid)
    boundary = (
        (grid[0][0],)
        + tuple(grid[0][j] ^ grid[0][j - 1] for j in range(1, size))
        + tuple(grid[i][0] ^ grid[i - 1][0] for i in range(1, size))
    )
    ones = tuple(
        (i - 1) * (size - 1) + j - 1
        for i in range(1, size)
        for j in range(1, size)
        if grid[i][j] ^ grid[i - 1][j] ^ grid[i][j - 1] ^ grid[i - 1][j - 1]
    )
    return boundary, ones


def reconstruct(boundary, ones, size: int) -> GRID:
    """Invert the transform using no source grid or source-derived metadata."""
    _check_size(size)
    boundary, ones = tuple(boundary), tuple(ones)
    if len(boundary) != 2 * size - 1 or any(b not in (0, 1) for b in boundary):
        raise ValueError("invalid boundary")
    if (
        any(not isinstance(p, int) or not 0 <= p < (size - 1) ** 2 for p in ones)
        or any(a >= b for a, b in zip(ones, ones[1:]))
    ):
        raise ValueError("invalid plaquette positions")
    present = set(ones)
    grid = [[0] * size for _ in range(size)]
    grid[0][0] = int(boundary[0])
    for j in range(1, size):
        grid[0][j] = grid[0][j - 1] ^ int(boundary[j])
    for i in range(1, size):
        grid[i][0] = grid[i - 1][0] ^ int(boundary[size - 1 + i])
    for i in range(1, size):
        for j in range(1, size):
            d = int((i - 1) * (size - 1) + j - 1 in present)
            grid[i][j] = grid[i - 1][j] ^ grid[i][j - 1] ^ grid[i - 1][j - 1] ^ d
    return tuple(map(tuple, grid))


def rice_decode_positions(payload: str, k: int, size: int) -> tuple[int, ...]:
    """Decode complete Rice words up to the supplied frame end."""
    _check_size(size)
    if not isinstance(k, int) or not 0 <= k <= 7:
        raise ValueError("invalid Rice parameter")
    _check_record(payload)
    positions = []
    offset = 0
    previous = -1
    while offset < len(payload):
        zero = payload.find("0", offset)
        if zero < 0:
            raise ValueError("unterminated Rice quotient")
        q = zero - offset
        offset = zero + 1
        if offset + k > len(payload):
            raise ValueError("incomplete Rice remainder")
        remainder = int(payload[offset:offset + k], 2) if k else 0
        offset += k
        position = previous + 1 + (q << k) + remainder
        if position >= (size - 1) ** 2:
            raise ValueError("Rice position outside interior")
        positions.append(position)
        previous = position
    return tuple(positions)


def encode_plaquette(grid) -> str:
    """Keep precisely the round-6 coding and tie-break for every grid size."""
    boundary, ones = transform(grid)
    boundary_payload = "".join(map(str, boundary))
    if not ones:
        return "10" + boundary_payload
    values = gaps(ones)
    k = min(range(8), key=lambda k: (rice_cost(values, k), k))
    return (
        "11"
        + ("1" + boundary_payload if any(boundary) else "0")
        + format(k, "03b")
        + rice_encode(values, k)
    )


def decode_plaquette(record: str, size: int) -> GRID:
    _check_size(size)
    _check_record(record)
    boundary_bits = 2 * size - 1
    prefix = record[:2]
    if prefix == "10":
        if len(record) != 2 + boundary_bits:
            raise ValueError("incorrect flat plaquette record length")
        return reconstruct(map(int, record[2:]), (), size)
    if prefix != "11" or len(record) < 7:
        raise ValueError("invalid low-curvature mode or too-short record")
    offset = 3
    if record[2] == "1":
        boundary = tuple(map(int, record[offset:offset + boundary_bits]))
        offset += boundary_bits
        if len(boundary) != boundary_bits or not any(boundary):
            raise ValueError("invalid nonzero boundary flag/payload")
    else:
        boundary = (0,) * boundary_bits
    if offset + 3 >= len(record):
        raise ValueError("missing Rice parameter or gap payload")
    k = int(record[offset:offset + 3], 2)
    ones = rice_decode_positions(record[offset + 3:], k, size)
    return reconstruct(boundary, ones, size)


def verified_plaquette(grid) -> tuple[str, tuple[int, ...], tuple[int, ...]]:
    """Encode, verify both inverse paths, and check every aligned count.

    Raise immediately on any discrepancy, irrespective of the option later
    selected by the allocator; mismatches are never reported as measurements.
    """
    grid = _binary_grid(grid)
    size = len(grid)
    boundary, ones = transform(grid)
    if reconstruct(boundary, ones, size) != grid:
        raise AssertionError("boundary/plaquette transform is not invertible")
    record = encode_plaquette(grid)
    decoded = decode_plaquette(record, size)
    if decoded != grid:
        raise AssertionError("plaquette bitstream failed exact reconstruction")
    for level in range(size.bit_length()):
        side = 1 << level
        for i in range(0, size, side):
            for j in range(0, size, side):
                if repo.direct_count(decoded, i, j, side) != repo.direct_count(grid, i, j, side):
                    raise AssertionError("incorrect reconstructed scale count")
    return record, boundary, ones


def fallback_bits(size: int, scale: int) -> int:
    """Payload of one complete count array plus the round-6 one-bit mode tag."""
    _check_size(size)
    if scale not in FALLBACK_SCALES:
        raise ValueError("invalid fallback scale")
    return repo.flat_cost(size, size.bit_length() - 1 - scale) + 1


def encode_fallback(grid, scale: int) -> str:
    grid = _binary_grid(grid)
    size = len(grid)
    width = fallback_bits(size, scale) - 1
    packed = repo.FlatCountArray.from_grid(grid, size.bit_length() - 1 - scale)
    return "0" + format(packed.payload, f"0{width}b")


def decode_fallback(record: str, size: int) -> tuple[int, repo.FlatCountArray]:
    _check_size(size)
    _check_record(record)
    if record[0] != "0":
        raise ValueError("invalid fallback mode")
    scale = next((s for s in FALLBACK_SCALES if fallback_bits(size, s) == len(record)), None)
    if scale is None:
        raise ValueError("incorrect fallback record length")
    level = size.bit_length() - 1 - scale
    state = repo.FlatCountArray(size, level, int(record[1:], 2))
    # A malformed field can exceed the maximum count for its block.
    side = 1 << level
    for i in range(0, size, side):
        for j in range(0, size, side):
            if state.query(i, j, side)[0] > side ** 2:
                raise ValueError("fallback block count exceeds capacity")
    return scale, state


def verify_fallback(grid, record: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Verify each exact count; report nominal and additional complete scales.

    Ambiguous finer counts must remain unknown, never filled with guesses.
    Round 6 awards only the nominal complete-level points (not extra scales).
    """
    grid = _binary_grid(grid)
    size = len(grid)
    scale_count = size.bit_length()
    scale, state = decode_fallback(record, size)
    nominal = tuple(range(scale + 1))
    exact = []
    for s in range(scale_count):
        side = 1 << (scale_count - 1 - s)
        complete = True
        for i in range(0, size, side):
            for j in range(0, size, side):
                value, _bits_read = repo.recover_query(state, i, j, side)
                if value is None:
                    complete = False
                elif value != repo.direct_count(grid, i, j, side):
                    raise AssertionError("incorrect recovered flat count")
        if complete:
            exact.append(s)
    if not all(s in exact for s in nominal):
        raise AssertionError("missing complete retained fallback scale")
    return nominal, tuple(s for s in exact if s not in nominal)


def measure_stream(stream, size: int, budget: int) -> dict:
    """Enumerate the unchanged round-6 options and run the whole-budget DP."""
    _check_size(size)
    stream = tuple(stream)
    scale_count = size.bit_length()
    options_by_pattern = []
    metadata = []
    clumped_D = []
    reconstructed_count = 0
    clumped_labels = {"clumped", "jagged"}
    for index, (label, grid) in enumerate(stream):
        if len(grid) != size:
            raise ValueError("stream grid side does not match the specified size")
        plaquette, boundary, ones = verified_plaquette(grid)
        reconstructed_count += 1
        k_offset = 3 + (2 * size - 1) * any(boundary)
        k = None if not ones else int(plaquette[k_offset:k_offset + 3], 2)
        if label in clumped_labels:
            clumped_D.append(len(ones))
        mode = "plaquette_flat" if not ones else "plaquette_low_curvature"
        options = [Option(mode, plaquette, tuple(range(scale_count)))]
        for scale in FALLBACK_SCALES:
            record = encode_fallback(grid, scale)
            retained, extra = verify_fallback(grid, record)
            options.append(Option(f"fallback_scale_{scale}", record, retained, extra))
        options_by_pattern.append(tuple(options))
        metadata.append({
            "index": index, "family": label, "D_ones": len(ones),
            "boundary_nonzero": any(boundary), "rice_parameter": k,
            "plaquette_bits": len(plaquette),
            "plaquette_candidate": {
                "option": mode, "bits": options[0].bits,
                "scored_complete_scales": list(options[0].exact_scales),
            },
            "fallback_candidates": [
                {"option": o.name, "bits": o.bits,
                 "scored_complete_scales": list(o.exact_scales),
                 "repo_extra_complete_scales": list(o.fallback_repo_extra_complete_scales)}
                for o in options[1:]
            ],
        })
    allocation = allocate(options_by_pattern, budget)
    rows = [
        {**row, "option": option.name, "bits": option.bits,
         "exact_scales": list(option.exact_scales),
         "fallback_repo_extra_complete_scales": list(option.fallback_repo_extra_complete_scales)}
        for row, option in zip(metadata, allocation)
    ]
    total_bits = sum(o.bits for o in allocation)
    exact_scales = sum(o.score for o in allocation)
    if total_bits > budget or len(rows) != len(stream):
        raise AssertionError("invalid whole-budget allocation")
    return {
        "size": size,
        "scale_count": scale_count,
        "exact_pattern_scales": exact_scales,
        "total_pattern_scales": scale_count * len(stream),
        "clumped_exact_pattern_scales": sum(
            o.score for (label, _), o in zip(stream, allocation) if label in clumped_labels
        ),
        "total_bits": total_bits,
        "budget_bits": budget,
        "unused_bits": budget - total_bits,
        "mean_D_clumped": sum(clumped_D) / len(clumped_D) if clumped_D else None,
        "clumped_D_values": clumped_D,
        "round_trip_exact": reconstructed_count,
        "round_trip_candidates": len(stream),
        "allocation": rows,
    }
