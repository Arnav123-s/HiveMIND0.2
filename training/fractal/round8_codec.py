"""Round 8: framed lossless plaquette/hybrid/raw records and exact counts.

The outer mode is always two bits; pure and hybrid embed the *unchanged*
round-7 plaquette string. Hybrid stores gamma(|F|+1) before its base and a
sorted, fixed-width address-only list at the end. The external frame and
known side allow the decoder to find the end of the base without a header.
"""
from __future__ import annotations

from functools import lru_cache

from . import round2_sieve as repo
from . import round7_codec as old
from .round6_part_b import _check_record

MODE_TAGS = {"plaquette": "00", "hybrid": "01", "fallback": "10", "raw": "11"}
_TAG_MODES = {tag: name for name, tag in MODE_TAGS.items()}


def _require_mode(record: str, expected: str) -> None:
    if mode(record) != expected:
        raise ValueError(f"expected {expected} record")


def mode(record: str) -> str:
    _check_record(record)
    if len(record) < 2:
        raise ValueError("missing mode tag")
    return _TAG_MODES[record[:2]]


def address_bits(size: int) -> int:
    old._check_size(size)
    return (size * size - 1).bit_length()


def encode_plaquette(grid) -> str:
    return MODE_TAGS["plaquette"] + old.encode_plaquette(grid)


def decode_plaquette(record: str, size: int):
    _require_mode(record, "plaquette")
    return old.decode_plaquette(record[2:], size)


def _gamma(value: int) -> str:
    bits = format(value, "b")
    return "0" * (len(bits) - 1) + bits


def _read_gamma(record: str, offset: int) -> tuple[int, int]:
    first_one = record.find("1", offset)
    if first_one == -1:
        raise ValueError("unterminated gamma count")
    end = first_one + (first_one - offset) + 1
    if end > len(record):
        raise ValueError("incomplete gamma count")
    return int(record[first_one:end], 2), end


def _validated_flips(flips, size: int) -> tuple[int, ...]:
    flips = tuple(flips)
    if any(type(p) is not int or p < 0 or p >= size * size for p in flips):
        raise ValueError("exception index outside grid")
    if len(set(flips)) != len(flips):
        raise ValueError("duplicate exception address")
    return tuple(sorted(flips))


def toggle_cells(grid, flips):
    grid = old._binary_grid(grid)
    size = len(grid)
    flats = [bit for row in grid for bit in row]
    for p in _validated_flips(flips, size):
        flats[p] ^= 1
    return tuple(tuple(flats[i:i + size]) for i in range(0, size * size, size))


def encode_hybrid(grid, flips=None) -> str:
    grid = old._binary_grid(grid)
    size = len(grid)
    flips = select_flips(grid) if flips is None else _validated_flips(flips, size)
    width = address_bits(size)
    base = old.encode_plaquette(toggle_cells(grid, flips))
    return MODE_TAGS["hybrid"] + _gamma(len(flips) + 1) + base + "".join(
        format(p, f"0{width}b") for p in flips
    )


def decode_hybrid(record: str, size: int):
    _require_mode(record, "hybrid")
    width = address_bits(size)
    count_plus_one, start = _read_gamma(record, 2)
    count = count_plus_one - 1
    if count > size * size:
        raise ValueError("too many exception addresses")
    end = len(record) - count * width
    if end <= start:
        raise ValueError("missing base plaquette record or truncated exceptions")
    base = old.decode_plaquette(record[start:end], size)
    flips = tuple(int(record[i:i + width], 2) for i in range(end, len(record), width))
    if any(a >= b for a, b in zip(flips, flips[1:])):
        raise ValueError("exception addresses must be strictly increasing")
    return toggle_cells(base, flips)


def _fallback_radix(size: int) -> int:
    old._check_size(size)
    return (size // 4) ** 2 + 1


def fallback_bits(size: int) -> int:
    """Keep round-7 Scale-2 charge by radix-packing its exact block counts.

    Sixteen counts from 0 through (L/4)^2 need fewer than the old separate
    fixed-width fields at L>=8, leaving room for the required two-bit tag.
    At L=4 there is no spare bit (sixteen binary counts), so use 18 bits.
    """
    radix = _fallback_radix(size)
    return max(old.fallback_bits(size, 2), 2 + (radix ** 16 - 1).bit_length())


def encode_fallback(grid) -> str:
    grid = old._binary_grid(grid)
    size = len(grid)
    radix = _fallback_radix(size)
    side = size // 4
    packed = 0
    # First row-major count is the least significant digit, as in round 2.
    factor = 1
    for i in range(0, size, side):
        for j in range(0, size, side):
            packed += factor * repo.direct_count(grid, i, j, side)
            factor *= radix
    width = fallback_bits(size) - 2
    return MODE_TAGS["fallback"] + format(packed, f"0{width}b")


def decode_fallback(record: str, size: int) -> repo.FlatCountArray:
    _require_mode(record, "fallback")
    radix = _fallback_radix(size)
    if len(record) != fallback_bits(size):
        raise ValueError("incorrect Scale-2 fallback length")
    packed = int(record[2:], 2)
    if packed >= radix ** 16:
        raise ValueError("fallback count payload outside range")
    width = (radix - 1).bit_length()
    payload = 0
    for i in range(16):
        packed, count = divmod(packed, radix)
        payload |= count << (i * width)
    return repo.FlatCountArray(size, size.bit_length() - 3, payload)


def verify_fallback(grid, record: str):
    """Check every identifiable count; never guess an omitted fine count."""
    grid = old._binary_grid(grid)
    size = len(grid)
    state = decode_fallback(record, size)
    extra = []
    nominal = (0, 1, 2)
    for scale in range(size.bit_length()):
        side = size >> scale
        complete = True
        for i in range(0, size, side):
            for j in range(0, size, side):
                value, _ = repo.recover_query(state, i, j, side)
                if value is None:
                    complete = False
                elif value != repo.direct_count(grid, i, j, side):
                    raise AssertionError("incorrect recovered fallback count")
        if scale in nominal and not complete:
            raise AssertionError("missing nominal retained fallback scale")
        if scale not in nominal and complete:
            extra.append(scale)
    return nominal, tuple(extra)


def encode_raw(grid) -> str:
    grid = old._binary_grid(grid)
    return MODE_TAGS["raw"] + "".join(str(bit) for row in grid for bit in row)


def decode_raw(record: str, size: int):
    _require_mode(record, "raw")
    old._check_size(size)
    if len(record) != 2 + size * size:
        raise ValueError("incorrect raw record length")
    return tuple(tuple(map(int, record[i:i + size])) for i in range(2, len(record), size))


def decode_lossless(record: str, size: int):
    name = mode(record)
    if name == "fallback":
        raise ValueError("fallback is not a lossless grid record")
    return {"plaquette": decode_plaquette, "hybrid": decode_hybrid, "raw": decode_raw}[name](record, size)


def _positions(mask: int):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


@lru_cache(maxsize=16_384)
def _rice_payload_bits(defects: int) -> int:
    """Exactly min over round-7's eight Rice parameters (no serialization)."""
    positions = tuple(_positions(defects))
    gaps = tuple(b - a - 1 for a, b in zip((-1, *positions), positions))
    count = len(positions)
    best = positions[-1] + 1  # k=0 telescopes.
    for k in range(1, 8):
        fixed = count * (k + 1)
        if fixed >= best:
            break
        best = min(best, fixed + sum(g >> k for g in gaps))
    return best


@lru_cache(maxsize=16)
def _move_masks(size: int):
    """Precompute the linear effects of each cell flip on (boundary, D)."""
    cells = []
    for i in range(size):
        for j in range(size):
            b = d = 0
            if i == 0:
                b ^= 1 << j
                if j + 1 < size:
                    b ^= 1 << (j + 1)
            if j == 0:
                if i != 0:
                    b ^= 1 << (size - 1 + i)
                if i + 1 < size:
                    b ^= 1 << (size + i)
            for a in (i, i + 1):
                for c in (j, j + 1):
                    if 1 <= a < size and 1 <= c < size:
                        d ^= 1 << ((a - 1) * (size - 1) + c - 1)
            cells.append((1 << (i * size + j), b, d))
    singles = tuple(cells)
    groups = []
    # Adjacent dominoes, length-three line segments and 2x2 squares. Testing
    # these on stalls can cross a local minimum caused by coupled defects.
    for height, width in ((1, 2), (2, 1), (1, 3), (3, 1), (2, 2)):
        for i in range(size - height + 1):
            for j in range(size - width + 1):
                f = b = d = 0
                for a in range(i, i + height):
                    for c in range(j, j + width):
                        cf, cb, cd = cells[a * size + c]
                        f ^= cf
                        b ^= cb
                        d ^= cd
                groups.append((f, b, d))
    return singles, tuple(groups)


def _inner_bits(boundary: int, defects: int, size: int) -> int:
    if not defects:
        return 2 * size + 1
    return 6 + (2 * size - 1 if boundary else 0) + _rice_payload_bits(defects)


def _hybrid_bits(boundary: int, defects: int, flip_count: int, size: int) -> int:
    return 2 + 2 * (flip_count + 1).bit_length() - 1 + flip_count * (size * size - 1).bit_length() + _inner_bits(boundary, defects, size)


def _mask_state(grid):
    boundary, positions = old.transform(grid)
    return sum(bit << i for i, bit in enumerate(boundary)), sum(1 << p for p in positions)


def _parity_seed(grid) -> int:
    """Fit nearest row-XOR-column candidates by alternating majority votes.

    For each source row as the initial column vector, update row votes and
    then column votes until no strict Hamming improvement (deterministic tie
    keeps the previous value). This seed is selected only from the grid, not
    from its family, generator, source noise list, or report fixture.
    """
    size = len(grid)
    best = None
    for initial in grid:
        columns = list(initial)
        rows = [0] * size
        previous = size * size + 1
        while True:
            for i, row in enumerate(grid):
                mismatches = sum(a ^ b for a, b in zip(row, columns))
                if 2 * mismatches != size:
                    rows[i] = int(2 * mismatches > size)
            for j in range(size):
                mismatches = sum(grid[i][j] ^ rows[i] for i in range(size))
                if 2 * mismatches != size:
                    columns[j] = int(2 * mismatches > size)
            mask = sum(1 << (i * size + j) for i in range(size) for j in range(size)
                       if grid[i][j] ^ rows[i] ^ columns[j])
            count = mask.bit_count()
            candidate = (count, mask)
            if best is None or candidate < best:
                best = candidate
            if count >= previous:
                break
            previous = count
    assert best is not None
    return best[1]



def _smoothing_seeds(grid):
    """One- and two-pass clipped majority masks, with ties retaining cells."""
    size = len(grid)
    for offsets in (((-1, 0), (1, 0), (0, -1), (0, 1)),
                    tuple((di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1))):
        base = grid
        for _ in range(2):
            smoothed = []
            for i in range(size):
                row = []
                for j in range(size):
                    votes = [base[i + di][j + dj] for di, dj in offsets
                             if 0 <= i + di < size and 0 <= j + dj < size]
                    yes = sum(votes)
                    row.append(base[i][j] if 2 * yes == len(votes) else int(2 * yes > len(votes)))
                smoothed.append(tuple(row))
            base = tuple(smoothed)
            yield sum(1 << (i * size + j) for i in range(size) for j in range(size)
                      if base[i][j] != grid[i][j])


def select_flips(grid) -> tuple[int, ...]:
    """Deterministic multi-start bit-cost greedy extraction, not global search.

    Start from empty F, a fitted row/column parity base, a zero-boundary
    base, and local majority-smoothed bases. At each step test adding or
    removing one exception; on a singleton stall test local domino/line/
    square moves. Only strict improvements of the search objective are
    accepted, ties prefer fewer flips and then the smaller integer mask.

    Besides actual charged-cost descent, follow discounted-address (half
    and three-quarter price) descents from empty F to cross local barriers;
    EVERY prefix is evaluated with the real, undiscounted encoded length,
    and the best prefix is then descended using the full charge again.
    Starts farther than 64 bits from the initial real empty-F cost are
    skipped to bound unproductive work on dense grids. The final choice
    always minimizes real cost among the visited candidates; discounts
    are a search aid, never a change to the charged address ledger.
    """
    grid = old._binary_grid(grid)
    size = len(grid)
    width = address_bits(size)
    singles, groups = _move_masks(size)
    original_b, original_d = _mask_state(grid)
    zero_boundary = sum(1 << j for j, bit in enumerate(grid[0]) if bit) | sum(
        1 << (i * size) for i in range(1, size) if grid[i][0]
    )
    initial_cost = _hybrid_bits(original_b, original_d, 0, size)
    best = (initial_cost, 0, 0)

    def start_state(mask):
        b, d = original_b, original_d
        for p in _positions(mask):
            _, cb, cd = singles[p]
            b ^= cb
            d ^= cd
        return (_hybrid_bits(b, d, mask.bit_count(), size), mask.bit_count(), mask), b, d

    def descend(start, penalty):
        state, b, d = start_state(start)
        best_path = state
        discount = width - penalty
        while True:
            previous_objective = state[0] - discount * state[1]
            chosen = None
            for moves in (singles, groups):
                for mf, mb, md in moves:
                    next_mask = state[2] ^ mf
                    count = next_mask.bit_count()
                    real = _hybrid_bits(b ^ mb, d ^ md, count, size)
                    objective = real - discount * count
                    next_state = (objective, count, next_mask)
                    if objective < previous_objective and (chosen is None or next_state < chosen[0]):
                        chosen = (next_state, b ^ mb, d ^ md, real)
                if chosen is not None:
                    break
            if chosen is None:
                return best_path
            next_state, b, d, real = chosen
            state = (real, next_state[1], next_state[2])
            best_path = min(best_path, state)

    starts = (0, _parity_seed(grid), zero_boundary, *_smoothing_seeds(grid))
    for mask in dict.fromkeys(starts):
        state, _, _ = start_state(mask)
        if state[0] <= initial_cost + 64:
            best = min(best, descend(mask, width))
    for penalty in sorted({max(1, width // 2), max(1, 3 * width // 4)}):
        path_best = descend(0, penalty)
        best = min(best, path_best, descend(path_best[2], width))
    result = tuple(_positions(best[2]))
    # The optimized evaluator must price every selected candidate exactly.
    if len(encode_hybrid(grid, result)) != best[0]:
        raise AssertionError("hybrid search and serialized bit cost disagree")
    return result
