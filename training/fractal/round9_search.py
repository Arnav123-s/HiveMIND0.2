"""Grid-only round-9 hybrid candidate search.

This is a deterministic extension of the round-8 multi-start selector, not an
exhaustive minimization over all 2**(size*size) exception sets. The returned
record has the smallest true encoded cost of every set priced by this search.
Discounted paths are search aids only; they never alter the wire cost.
"""
from __future__ import annotations

from functools import lru_cache

from . import round7_codec as previous
from . import round8_codec as r8
from . import round9_codec as codec


def _geometry_seeds(grid):
    """Block votes and small components, with no source-family metadata."""
    size = len(grid)
    # Multiple clipped origins avoid privileging only one aligned lattice.
    for width in (2, 4):
        for di in (0, width // 2):
            for dj in (0, width // 2):
                mask = 0
                for i in range(-di, size, width):
                    for j in range(-dj, size, width):
                        cells = tuple((a, b) for a in range(max(0, i), min(size, i + width))
                                      for b in range(max(0, j), min(size, j + width)))
                        yes = sum(grid[a][b] for a, b in cells)
                        if 2 * yes != len(cells):
                            value = int(2 * yes > len(cells))
                            mask |= sum(1 << (a * size + b) for a, b in cells if grid[a][b] != value)
                yield mask
    # Flip only whole connected components of one color below several
    # increasing size cutoffs (small islands/holes or narrow fragments).
    seen = set()
    components = [[], []]
    for i in range(size):
        for j in range(size):
            if (i, j) in seen:
                continue
            value = grid[i][j]
            stack = [(i, j)]
            seen.add((i, j))
            component = 0
            while stack:
                a, b = stack.pop()
                component |= 1 << (a * size + b)
                for x, y in ((a - 1, b), (a + 1, b), (a, b - 1), (a, b + 1)):
                    if 0 <= x < size and 0 <= y < size and (x, y) not in seen and grid[x][y] == value:
                        seen.add((x, y))
                        stack.append((x, y))
            components[value].append(component)
    for color in components:
        for cutoff in (2, 4, 8, 16):
            yield sum(mask for mask in color if mask.bit_count() <= cutoff)


@lru_cache(maxsize=16)
def _rectangular_moves(size):
    """Additional local rectangle toggles, up to sixteen cells."""
    singles, _ = r8._move_masks(size)
    groups = []
    for h in range(1, size + 1):
        for w in range(1, size + 1):
            if not 4 <= h * w <= 16 or (h == w == 2):
                continue
            for i in range(size - h + 1):
                for j in range(size - w + 1):
                    f = b = d = 0
                    for a in range(i, i + h):
                        for c in range(j, j + w):
                            cf, cb, cd = singles[a * size + c]
                            f ^= cf
                            b ^= cb
                            d ^= cd
                    groups.append((f, b, d))
    return tuple(groups)


def select_flips(grid) -> tuple[int, ...]:
    """Generate a single hybrid candidate using actual round-9 bit prices.

    Starts: empty exceptions, fitted row-XOR-column parity, zero boundary,
    and one-/two-pass majorities (cross and square neighborhoods). From
    each start descend first on single flips, then on local domino, line
    and square flips when singles stall. Also try 25% and 50% discounts of
    the enumerative exception-list *payload* from the empty start, followed
    by true-cost descent from each path's best true-cost state. For a
    nonflat source also price block-majority seeds at multiple origins and
    connected-component flips; descend the four cheapest additional seeds.
    Try up to three improving passes of rectangular moves and arbitrary
    one-in/one-out exchanges, then a depth-four, width-six singleton beam
    that allows neutral/uphill moves. True-cost descent from promising beam
    states follows. These bounded searches trade time against coverage.

    Both a mask and its complement are evaluated. They have equal plaquette
    positions and exception entropy width but can differ in boundary flag
    and gamma-count length. Each pair is represented by the cheaper record,
    with fewer flips then smaller row-major integer mask breaking ties.
    A strict decrease of the integer objective (four times true cost minus
    the discount in quarters) is required for every descent step.
    """
    grid = previous._binary_grid(grid)
    size = len(grid)
    n = size * size
    all_cells = (1 << n) - 1
    singles, groups = r8._move_masks(size)
    original_b, original_d = r8._mask_state(grid)
    zero_boundary = sum(1 << j for j, bit in enumerate(grid[0]) if bit) | sum(
        1 << (i * size) for i in range(1, size) if grid[i][0]
    )
    entropy_widths = tuple(codec.entropy_bits(n, f) for f in range(n + 1))

    def cost_state(mask, b, d):
        count = mask.bit_count()
        complement = all_cells ^ mask
        # Complementing every cell leaves D unchanged and toggles only the
        # corner boundary-difference bit. If both boundaries have the same
        # status (or D=0) both lists have equal entropy and the smaller gamma
        # cardinality wins; ties choose the smaller integer mask.
        if not d or b > 1:
            if (n - count, complement) < (count, mask):
                mask, b, count = complement, b ^ 1, n - count
            return (codec.hybrid_bits(b, d, count, size), count, mask), b, d
        state = (codec.hybrid_bits(b, d, count, size), count, mask)
        alternate = (codec.hybrid_bits(b ^ 1, d, n - count, size), n - count, complement)
        if alternate < state:
            return alternate, b ^ 1, d
        return state, b, d

    def start_state(mask):
        b, d = original_b, original_d
        for p in r8._positions(mask):
            _, cb, cd = singles[p]
            b ^= cb
            d ^= cd
        return cost_state(mask, b, d)

    best, _, _ = start_state(0)
    initial_cost = best[0]

    def descend(start, discount_quarters):
        nonlocal best
        state, b, d = start_state(start)
        best_path = state
        best = min(best, state)

        def key(state):
            bits, count, mask = state
            return (4 * bits - discount_quarters * entropy_widths[count], count, mask)

        while True:
            previous_objective = key(state)[0]
            chosen = None
            for moves in (singles, groups):
                for mf, mb, md in moves:
                    next_state, nb, nd = cost_state(state[2] ^ mf, b ^ mb, d ^ md)
                    # Keep all true-cost observations, not just moves chosen
                    # by a discounted objective or selected on a tie.
                    best_path = min(best_path, next_state)
                    best = min(best, next_state)
                    objective = key(next_state)
                    if objective[0] < previous_objective and (chosen is None or objective < chosen[0]):
                        chosen = (objective, next_state, nb, nd)
                if chosen is not None:
                    break
            if chosen is None:
                return best_path
            _, state, b, d = chosen

    # If the unmodified base is plaquette-flat, pure round 6 strictly beats
    # the empty hybrid, but a hybrid might still have a cheap zero boundary
    # nonflat base. The basic descent still runs even for flat sources.
    starts = (0, r8._parity_seed(grid), zero_boundary, *r8._smoothing_seeds(grid))
    for mask in dict.fromkeys(starts):
        state, _, _ = start_state(mask)
        best = min(best, state)
        if state[0] <= initial_cost + 64:
            descend(state[2], 0)
    # Price all generic geometry seeds; descend from the four cheapest
    # distinct ones, independent of family, occupancy or stream score.
    if original_d:
        extra = sorted({start_state(mask)[0] for mask in _geometry_seeds(grid)})
        if extra:
            best = min(best, extra[0])
        known = {start_state(mask)[0] for mask in starts}
        for state in [state for state in extra if state not in known][:4]:
            if state[0] <= initial_cost + 64:
                descend(state[2], 0)
    for discount in (1, 2):
        path_best = descend(0, discount)
        descend(path_best[2], 0)
    # Re-run actual bit-cost descent from the best visited state too: it
    # might have been an unchosen neighboring mask on a discounted path.
    descend(best[2], 0)
    # Supplement the small-move descent with a bounded larger neighborhood:
    # arbitrary exchanges of one chosen and one unchosen cell, plus local
    # rectangles. Evaluate the retained moves at exact cost, then descend from an improved
    # state with the original local moves. Three passes bound report time.
    if original_d:
        for _ in range(3):
            state, b, d = start_state(best[2])
            for f, mb, md in _rectangular_moves(size):
                # Replacing a rectangle toggles at most four plaquettes.
                # Heuristic pruning: omit rectangles increasing both counts
                # without changing the boundary. This is not a rigorous
                # cost bound (entropy is nonmonotone in cardinality).
                # Keep equal-cardinality moves, including shifts of D.
                if (state[2] ^ f).bit_count() > state[1] and (d ^ md).bit_count() > d.bit_count() and not mb:
                    continue
                next_state, _, _ = cost_state(state[2] ^ f, b ^ mb, d ^ md)
                best = min(best, next_state)
            for a in r8._positions(state[2]):
                fa, ba, da = singles[a]
                for c in r8._positions(all_cells ^ state[2]):
                    fc, bc, dc = singles[c]
                    next_state, _, _ = cost_state(state[2] ^ fa ^ fc, b ^ ba ^ bc, d ^ da ^ dc)
                    best = min(best, next_state)
            if best == state:
                break
            descend(best[2], 0)
    if original_d:
        # A small, fixed-width beam traverses equal-price or uphill
        # singleton moves; don't let a local plateau finish the search.
        initial = best
        start = start_state(best[2])
        beam = [start]
        visited = {start[0][2]}
        for _ in range(4):
            frontier = []
            for state, b, d in beam:
                for mf, mb, md in singles:
                    trial = cost_state(state[2] ^ mf, b ^ mb, d ^ md)
                    if trial[0][2] in visited:
                        continue
                    visited.add(trial[0][2])
                    frontier.append(trial)
                    best = min(best, trial[0])
            if not frontier:
                break
            beam = sorted(frontier)[:6]
        if best < initial:
            descend(best[2], 0)
        # Price each finalist with true-cost descent as well; candidates
        # displaced by an uphill plateau may converge to a different basin.
        for state, _, _ in beam[:3]:
            descend(state[2], 0)
    result = tuple(r8._positions(best[2]))
    if len(codec.encode_hybrid(grid, result)) != best[0]:
        raise AssertionError("round-9 search and serialized bit cost disagree")
    return result
