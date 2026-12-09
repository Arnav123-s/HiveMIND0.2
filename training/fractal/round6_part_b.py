"""Round 6B — exact boundary/plaquette codec and offline allocation.

Logical bit strings are real records here, including leading zeroes. As in
round 2, an indexed slot externally supplies the record length; it is not
necessary to store a Rice sequence length or an uncharged end marker.
"""
from __future__ import annotations

from dataclasses import dataclass
from random import Random

from . import round2_sieve as repo


SIDE = 16
INTERIOR_SIDE = SIDE - 1
INTERIOR_CELLS = INTERIOR_SIDE ** 2
BOUNDARY_BITS = 2 * SIDE - 1
BUDGET = 2560
OVERLAY_SEED = 20261214
FALLBACK_SCALES = (0, 1, 2)  # coarsest-first numbering, as in the task
GRID = tuple[tuple[int, ...], ...]


def _check_grid(grid) -> None:
    if len(grid) != SIDE or any(
        len(row) != SIDE or any(x not in (0, 1) for x in row) for row in grid
    ):
        raise ValueError("expected a 16x16 binary grid")


def transform(grid) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the 31 boundary differences and the sorted 0-based D positions."""
    _check_grid(grid)
    grid = tuple(tuple(map(int, row)) for row in grid)
    boundary = (
        (grid[0][0],)
        + tuple(grid[0][j] ^ grid[0][j - 1] for j in range(1, SIDE))
        + tuple(grid[i][0] ^ grid[i - 1][0] for i in range(1, SIDE))
    )
    ones = tuple(
        (i - 1) * INTERIOR_SIDE + j - 1
        for i in range(1, SIDE)
        for j in range(1, SIDE)
        if grid[i][j] ^ grid[i - 1][j] ^ grid[i][j - 1] ^ grid[i - 1][j - 1]
    )
    return boundary, ones


def reconstruct(boundary, ones) -> GRID:
    """Invert the transform using only boundary and plaquette bits."""
    boundary, ones = tuple(boundary), tuple(ones)
    if len(boundary) != BOUNDARY_BITS or any(b not in (0, 1) for b in boundary):
        raise ValueError("invalid boundary")
    boundary = tuple(map(int, boundary))
    if (
        any(not isinstance(p, int) or not 0 <= p < INTERIOR_CELLS for p in ones)
        or any(a >= b for a, b in zip(ones, ones[1:]))
    ):
        raise ValueError("invalid plaquette positions")
    present = set(ones)
    grid = [[0] * SIDE for _ in range(SIDE)]
    grid[0][0] = boundary[0]
    for j in range(1, SIDE):
        grid[0][j] = grid[0][j - 1] ^ boundary[j]
    for i in range(1, SIDE):
        grid[i][0] = grid[i - 1][0] ^ boundary[INTERIOR_SIDE + i]
    for i in range(1, SIDE):
        for j in range(1, SIDE):
            d = int((i - 1) * INTERIOR_SIDE + j - 1 in present)
            grid[i][j] = grid[i - 1][j] ^ grid[i][j - 1] ^ grid[i - 1][j - 1] ^ d
    return tuple(map(tuple, grid))


def gaps(positions) -> tuple[int, ...]:
    """Number of zeros before each one, including before the first one."""
    positions = tuple(positions)
    return tuple(b - a - 1 for a, b in zip((-1, *positions), positions))


def rice_cost(values, k: int) -> int:
    values = tuple(values)
    if not isinstance(k, int) or not 0 <= k <= 7 or any(
        not isinstance(x, int) or x < 0 for x in values
    ):
        raise ValueError("invalid Rice parameter or gap")
    return sum((x >> k) + 1 + k for x in values)


def rice_encode(values, k: int) -> str:
    values = tuple(values)
    rice_cost(values, k)
    mask = (1 << k) - 1
    return "".join(
        "1" * (x >> k) + "0" + (format(x & mask, f"0{k}b") if k else "")
        for x in values
    )


def _check_record(record: str) -> None:
    if not isinstance(record, str) or not record or any(bit not in "01" for bit in record):
        raise ValueError("expected a nonempty binary record")


def rice_decode_positions(payload: str, k: int) -> tuple[int, ...]:
    """Decode complete Rice words until the externally framed end of record."""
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
        if position >= INTERIOR_CELLS:
            raise ValueError("Rice position outside 225-cell interior")
        positions.append(position)
        previous = position
    return tuple(positions)


def encode_plaquette(grid) -> str:
    boundary, ones = transform(grid)
    boundary_payload = "".join(map(str, boundary))
    if not ones:
        # Prefix 10: 2-bit mode, full 31-bit boundary.
        return "10" + boundary_payload
    # Prefix 11: 2-bit mode, 1 flag bit, optional boundary, 3 Rice bits.
    values = gaps(ones)
    k = min(range(8), key=lambda k: (rice_cost(values, k), k))
    return (
        "11"
        + ("1" + boundary_payload if any(boundary) else "0")
        + format(k, "03b")
        + rice_encode(values, k)
    )


def decode_plaquette(record: str) -> GRID:
    _check_record(record)
    prefix = record[:2]
    if prefix == "10":
        if len(record) != 2 + BOUNDARY_BITS:
            raise ValueError("incorrect flat plaquette record length")
        return reconstruct(map(int, record[2:]), ())
    if prefix != "11" or len(record) < 7:  # header + at least one gap bit
        raise ValueError("invalid low-curvature mode or too-short record")
    offset = 3
    if record[2] == "1":
        boundary = tuple(map(int, record[offset:offset + BOUNDARY_BITS]))
        offset += BOUNDARY_BITS
        if len(boundary) != BOUNDARY_BITS or not any(boundary):
            raise ValueError("invalid nonzero boundary flag/payload")
    else:
        boundary = (0,) * BOUNDARY_BITS
    if offset + 3 >= len(record):
        raise ValueError("missing Rice parameter or gap payload")
    k = int(record[offset:offset + 3], 2)
    ones = rice_decode_positions(record[offset + 3:], k)
    return reconstruct(boundary, ones)


def fallback_bits(scale: int) -> int:
    """Use one repo flat count array, not cumulative redundant arrays."""
    if scale not in FALLBACK_SCALES:
        raise ValueError("invalid fallback scale")
    return repo.flat_cost(SIDE, 4 - scale) + 1


def encode_fallback(grid, scale: int) -> str:
    _check_grid(grid)
    width = fallback_bits(scale) - 1
    packed = repo.FlatCountArray.from_grid(grid, 4 - scale)
    return "0" + format(packed.payload, f"0{width}b")


def decode_fallback(record: str) -> tuple[int, repo.FlatCountArray]:
    _check_record(record)
    if record[0] != "0":
        raise ValueError("invalid fallback mode")
    scale = next((s for s in FALLBACK_SCALES if fallback_bits(s) == len(record)), None)
    if scale is None:
        raise ValueError("incorrect fallback record length")
    return scale, repo.FlatCountArray(SIDE, 4 - scale, int(record[1:], 2))


def _verify_fallback(grid, record: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Verify complete retained scales and separately note forced finer ones."""
    scale, state = decode_fallback(record)
    nominal = tuple(range(scale + 1))
    exact = []
    for s in range(5):
        side = 1 << (4 - s)
        complete = True
        for i in range(0, SIDE, side):
            for j in range(0, SIDE, side):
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


@dataclass(frozen=True)
class Option:
    name: str
    record: str
    exact_scales: tuple[int, ...]
    fallback_repo_extra_complete_scales: tuple[int, ...] = ()

    @property
    def bits(self) -> int:
        return len(self.record)

    @property
    def score(self) -> int:
        return len(self.exact_scales)


def allocate(options_by_pattern, budget: int = BUDGET) -> tuple[Option, ...]:
    """One multiple-choice DP over all slots, indexed by exact bits used.

    At equal bits retain max score (then lexicographically first option
    indices); final tie-break among maxima is minimum bits then indices.
    """
    options_by_pattern = tuple(tuple(row) for row in options_by_pattern)
    if budget < 0:
        raise ValueError("negative budget")
    dp = {0: (0, ())}  # bits -> (score, option indices)
    for options in options_by_pattern:
        nxt = {}
        for used, (score, choices) in dp.items():
            for index, option in enumerate(options):
                bits = used + option.bits
                if bits > budget:
                    continue
                candidate = score + option.score, choices + (index,)
                old = nxt.get(bits)
                if old is None or (-candidate[0], candidate[1]) < (-old[0], old[1]):
                    nxt[bits] = candidate
        dp = nxt
    if not dp:
        raise ValueError("budget cannot retain every pattern")
    final_bits = min(dp, key=lambda bits: (-dp[bits][0], bits, dp[bits][1]))
    return tuple(
        options[index] for options, index in zip(options_by_pattern, dp[final_bits][1])
    )


def overlay_stream(standard, seed: int = OVERLAY_SEED):
    """Replace only parity slots with independently sampled parity XOR rectangle.

    Sample two endpoints per axis until the area is 20..80 inclusive. This is
    uniform over all eligible nonempty axis-aligned rectangles. Keep each
    clumped grid and its index unchanged. Bounds are half-open.
    """
    rng = Random(seed)
    stream, rectangles = [], {}
    for index, (label, grid) in enumerate(standard):
        if label == "clumped":
            stream.append((label, grid))
            continue
        base = repo.parity_grid(rng)
        while True:
            i0, i1 = sorted(rng.sample(range(SIDE + 1), 2))
            j0, j1 = sorted(rng.sample(range(SIDE + 1), 2))
            area = (i1 - i0) * (j1 - j0)
            if 20 <= area <= 80:
                break
        overlaid = tuple(
            tuple(
                base[i][j] ^ int(i0 <= i < i1 and j0 <= j < j1)
                for j in range(SIDE)
            )
            for i in range(SIDE)
        )
        stream.append(("overlay", overlaid))
        rectangles[index] = {
            "row_start": i0, "row_stop": i1, "col_start": j0, "col_stop": j1, "area": area,
        }
    return stream, rectangles


def _measure(stream, seed: int, rectangles=None) -> dict:
    options_by_pattern = []
    metadata = []
    clumped_D = []
    reconstructed_count = 0
    for index, (label, grid) in enumerate(stream):
        boundary, ones = transform(grid)
        if reconstruct(boundary, ones) != grid:
            raise AssertionError("boundary/plaquette transform is not invertible")
        plaquette = encode_plaquette(grid)
        decoded = decode_plaquette(plaquette)
        if decoded != grid:
            raise AssertionError("plaquette bitstream failed exact reconstruction")
        # Independent aligned direct counts against the source verify each scale.
        for s in range(5):
            side = 1 << (4 - s)
            for i in range(0, SIDE, side):
                for j in range(0, SIDE, side):
                    if repo.direct_count(decoded, i, j, side) != repo.direct_count(grid, i, j, side):
                        raise AssertionError("incorrect reconstructed scale count")
        reconstructed_count += 1
        k_offset = 3 + BOUNDARY_BITS * any(boundary)
        k = None if not ones else int(plaquette[k_offset:k_offset + 3], 2)
        if label == "clumped":
            clumped_D.append(len(ones))
        mode = "plaquette_flat" if not ones else "plaquette_low_curvature"
        options = [Option(mode, plaquette, tuple(range(5)))]
        for scale in FALLBACK_SCALES:
            record = encode_fallback(grid, scale)
            retained, extra = _verify_fallback(grid, record)
            options.append(Option(f"fallback_scale_{scale}", record, retained, extra))
        options_by_pattern.append(tuple(options))
        row = {
            "index": index, "family": label, "D_ones": len(ones),
            "boundary_nonzero": any(boundary), "rice_parameter": k,
            "plaquette_bits": len(plaquette),
            "fallback_candidates": [
                {"option": o.name, "bits": o.bits,
                 "scored_complete_scales": list(o.exact_scales),
                 "repo_extra_complete_scales": list(o.fallback_repo_extra_complete_scales)}
                for o in options[1:]
            ],
        }
        if rectangles is not None and index in rectangles:
            row["rectangle"] = rectangles[index]
        metadata.append(row)

    allocation = allocate(options_by_pattern)
    rows = []
    for row, option in zip(metadata, allocation):
        rows.append({
            **row, "option": option.name, "bits": option.bits,
            "exact_scales": list(option.exact_scales),
            "fallback_repo_extra_complete_scales": list(option.fallback_repo_extra_complete_scales),
        })
    total_bits = sum(o.bits for o in allocation)
    exact_scales = sum(o.score for o in allocation)
    return {
        "seed": seed,
        "exact_pattern_scales": exact_scales,
        "total_pattern_scales": 5 * len(stream),
        "clumped_exact_pattern_scales": sum(
            o.score for (label, _), o in zip(stream, allocation) if label == "clumped"
        ),
        "total_bits": total_bits,
        "budget_bits": BUDGET,
        "unused_bits": BUDGET - total_bits,
        "mean_D_clumped": sum(clumped_D) / len(clumped_D),
        "clumped_D_values": clumped_D,
        "round_trip_exact": reconstructed_count,
        "round_trip_candidates": len(stream),
        "allocation": rows,
    }


def run_part_b() -> dict:
    standard_stream = repo.generate_stream()
    overlays, rectangles = overlay_stream(standard_stream)
    standard = _measure(standard_stream, repo.STREAM_SEED)
    overlay = _measure(overlays, OVERLAY_SEED, rectangles)
    if standard["clumped_D_values"] != overlay["clumped_D_values"]:
        raise AssertionError("overlay stream changed the clumped fixture")
    pass_lines = {
        "standard_at_least_148": standard["exact_pattern_scales"] >= 148,
        "mean_D_at_most_28": standard["mean_D_clumped"] <= 28,
        "overlay_at_least_140": overlay["exact_pattern_scales"] >= 140,
        "standard_at_most_138": standard["exact_pattern_scales"] <= 138,
        "mean_D_at_least_40": standard["mean_D_clumped"] >= 40,
    }
    strong = all(pass_lines[k] for k in (
        "standard_at_least_148", "mean_D_at_most_28", "overlay_at_least_140"
    ))
    kill = pass_lines["standard_at_most_138"] or pass_lines["mean_D_at_least_40"]
    return {
        "budget_bits": BUDGET,
        "fallback_options": [
            {"option": f"fallback_scale_{s}", "bits": fallback_bits(s),
             "retained_scales": list(range(s + 1))}
            for s in FALLBACK_SCALES
        ],
        "overlay_seed": OVERLAY_SEED,
        "overlay_rectangle_policy": (
            "Independent parity grids from the round-2 generator; uniform rectangle endpoints "
            "sampled until area 20..80 inclusive, then XOR. Clumped grids/arrival indices unchanged."
        ),
        "coding": {
            "scale_numbering": "0=16x16 count; 1=8x8 blocks; 2=4x4; 3=2x2; 4=raw",
            "mode_prefixes": {"fallback": "0", "plaquette_flat": "10", "plaquette_low_curvature": "11"},
            "flat_bits": 33,
            "boundary_bits": 31,
            "boundary_flag_bits": 1,
            "rice_parameter_bits": 3,
            "gap_definition": "zero-based row-major positions; gap = current - previous - 1; previous=-1 initially",
            "rice_word": "q unary 1 bits then 0, followed by k-bit remainder; k=0..7, ties choose smallest k",
            "record_framing": "exact logical record length externally supplied by indexed slots, as in round 2; no Rice count or terminator",
            "fallback_scoring": (
                "Scored at the requested retained complete-level points only; any extra "
                "complete levels forced by saturated counts are verified and recorded separately."
            ),
            "allocation": "one bits-indexed multiple-choice DP over every slot; maximize score, then minimize bits, then lexicographic option indices",
        },
        "standard": standard,
        "overlay": overlay,
        "pass_lines": pass_lines,
        "verdict": "STRONG PASS" if strong else ("KILL" if kill else "INCONCLUSIVE"),
    }
