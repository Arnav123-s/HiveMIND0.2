"""Independent certificates for round 9's full-budget retention experiment.

The exact candidate certificate is outcome-indexed, unlike the deployed
bit-indexed DP.  The all-flip-set certificate is a relaxation; its costs
are lower bounds, not candidate encodings and never enter allocation.
"""
from __future__ import annotations

from functools import lru_cache
from math import comb

from . import round7_codec as old
from .round8_bounds import _cell_incidence, _coverage_bounds


def _outcome_costs(outcome_options):
    """Map (total exact scales, noisy fully retained) to minimum total bits."""
    dp = {(0, 0): 0}
    for choices in outcome_options:
        if not choices:
            raise ValueError("each pattern needs at least one record")
        nxt = {}
        for score, noisy in dp:
            used = dp[score, noisy]
            for more_score, more_noisy, bits in choices:
                key = score + more_score, noisy + more_noisy
                cost = used + bits
                if key not in nxt or cost < nxt[key]:
                    nxt[key] = cost
        dp = nxt
    return dp


def _summary(dp, budget, minimum_score, minimum_noisy_full):
    feasible = [(score, noisy, cost) for (score, noisy), cost in dp.items()
                if cost <= budget]
    optimum = max((score for score, _, _ in feasible), default=None)
    max_noisy = max((noisy for score, noisy, _ in feasible if score == optimum), default=None)
    optimum_bits = min((cost for score, noisy, cost in feasible
                        if score == optimum and noisy == max_noisy), default=None)
    # For S2 the qualification must hold at the score optimum, not merely
    # in a cheaper allocation that loses more scales than necessary.
    threshold = optimum if minimum_score is None else minimum_score
    pass_bits = min((cost for (score, noisy), cost in dp.items()
                     if threshold is not None and score >= threshold
                     and noisy >= minimum_noisy_full), default=None)
    next_score_bits = min((cost for (score, _), cost in dp.items()
                           if optimum is not None and score > optimum), default=None)
    max_noisy_any = max((noisy for _, noisy, _ in feasible), default=None)
    score_costs = {}
    for (score, _), cost in dp.items():
        score_costs[score] = min(score_costs.get(score, cost), cost)
    return {
        "budget_bits": budget,
        "minimum_score": threshold,
        "minimum_noisy_full": minimum_noisy_full,
        "optimum_score": optimum,
        "max_noisy_full_at_optimum": max_noisy,
        "minimum_bits_at_score_and_noisy_optimum": optimum_bits,
        "maximum_noisy_full_at_any_feasible_score": max_noisy_any,
        "minimum_pass_bits": pass_bits,
        "minimum_next_score_bits": next_score_bits,
        "pass_line_feasible": pass_bits is not None and pass_bits <= budget,
        "minimum_bits_by_exact_score": [
            {"score": score, "bits": cost} for score, cost in sorted(score_costs.items())],
        "outcome_states": len(dp),
    }


def candidate_certificate(options_by_pattern, labels, *, budget=2560,
                          minimum_score=0, minimum_noisy_full=0, full_score=5):
    """Exact optimality proof over the supplied, serialized record options.

    ``minimum_score=None`` ties the target to the optimum achievable score
    instead of a fixed score threshold. Fully retained noisy patterns include
    *all* full-score record modes, including raw, as required in round 9.
    ``minimum_full_bits`` is the sum of independent per-slot full-score
    minimum record lengths. This is exact over these candidates, not an
    assertion that the hybrid search visits all 2**256 flip sets.
    """
    options = tuple(tuple(row) for row in options_by_pattern)
    labels = tuple(labels)
    if len(options) != len(labels):
        raise ValueError("one label required per pattern")
    if budget < 0 or full_score < 1 or minimum_noisy_full < 0:
        raise ValueError("invalid certificate arguments")
    outcomes, full_costs = [], []
    for label, row in zip(labels, options):
        full_costs.append(min((o.bits for o in row if o.score == full_score), default=None))
        if any(not 1 <= o.score <= full_score for o in row):
            raise ValueError("invalid retained scale score")
        outcomes.append(tuple((o.score, int(label == "noisy_parity" and o.score == full_score),
                               o.bits) for o in row))
    if any(cost is None for cost in full_costs):
        raise ValueError("each pattern needs at least one full-retention record")
    dp = _outcome_costs(outcomes)
    return {
        "scope": "exact over serialized per-pattern candidates",
        "minimum_full_bits": sum(full_costs),
        "per_pattern_minimum_full_bits": full_costs,
        **_summary(dp, budget, minimum_score, minimum_noisy_full),
    }


@lru_cache(maxsize=4096)
def _entropy_width(n, k):
    return (comb(n, k) - 1).bit_length()


def _min_remaining_count(defects, masks):
    """Optimistically remove at most the f largest per-cell incidences."""
    count = defects.bit_count()
    result = [count]
    for degree in sorted(((defects & m).bit_count() for m in masks), reverse=True):
        result.append(max(0, result[-1] - degree))
    return result


def _residual_bounds(defects, masks, n_positions):
    lower_ones_end = _coverage_bounds(defects, masks)
    lower_zeros = _min_remaining_count(defects ^ ((1 << n_positions) - 1), masks)
    return [(ones, end, n_positions - zeros)
            for (ones, end), zeros in zip(lower_ones_end, lower_zeros)]


def _residual_inner_bound(size, nonzero_boundary, n_lb, end_lb, n_ub):
    """Round-9 hybrid inner bit bound from residual cardinality/last-position.

    For nonempty residuals the Rice bound is the round-8 relaxation:
      sum of gap Rice words >= k*n + max(n, ceil(last_plus_one / 2**k)).
    Enumerative rank width is unimodal in n, hence the minimum on the
    relaxed cardinality interval occurs at either end (including dense
    complements). The bound includes the 1-bit Rice/enum selector and the
    decoder metadata (3-bit Rice parameter or cardinality field).
    """
    costs = [2 * size + 1] if n_lb == 0 else []
    n = max(1, n_lb)
    if n <= n_ub:
        n_positions = (size - 1) ** 2
        rice = min(k * n + max(n, (end_lb + (1 << k) - 1) >> k) for k in range(8))
        entropy = min(_entropy_width(n_positions, n), _entropy_width(n_positions, n_ub))
        costs.append(4 + (2 * size - 1 if nonzero_boundary else 0)
                     + min(3 + rice, n_positions.bit_length() + entropy))
    return min(costs, default=float("inf"))


def lossless_lower_bounds(grid):
    """Sound per-pattern lower bound covering every possible hybrid flip set.

    Flipping every cell preserves D. Thus, for cardinality f, apply the
    original defect coverage bounds at q=min(f,N-f). For zero boundary use
    the forced first-row/first-column flips in the normal or complemented
    source and relax only its remaining interior flips. Entropy is
    symmetric in cardinality; gamma-count cost still uses the actual f.
    """
    grid = old._binary_grid(grid)
    size = len(grid)
    n = size * size
    d_space = (size - 1) ** 2
    _, positions = old.transform(grid)
    defects = sum(1 << p for p in positions)
    masks = _cell_incidence(size)
    nonzero = _residual_bounds(defects, masks, d_space)
    boundary = [p for p in range(n) if p < size or p % size == 0]
    interior = [m for p, m in enumerate(masks) if p not in boundary]
    zero_bounds = []
    for complement in (0, 1):
        forced = [p for p in boundary if grid[p // size][p % size] ^ complement]
        residual = defects
        for p in forced:
            residual ^= masks[p]
        zero_bounds.append((len(forced), _residual_bounds(residual, interior, d_space)))
    # Also price f=0 and all-flip f=N. The relaxed boundary can overcredit a
    # nonzero case, but never overcharge a realizable record.
    hybrid = float("inf")
    best_flip_count = None
    for f in range(n + 1):
        complement = int(f > n // 2)
        q = n - f if complement else f
        overhead = 2 + 2 * (f + 1).bit_length() - 1 + _entropy_width(n, f)
        choices = [(True, nonzero[q])]
        forced, zero = zero_bounds[complement]
        if 0 <= q - forced < len(zero):
            choices.append((False, zero[q - forced]))
        for flag, (lo, end, hi) in choices:
            bound = overhead + _residual_inner_bound(size, flag, lo, end, hi)
            if bound < hybrid:
                hybrid, best_flip_count = bound, f
    pure = 2 + len(old.encode_plaquette(grid))
    raw = n + 2
    return {
        "D_ones": len(positions),
        "plaquette_bits": pure,
        "hybrid_bits_lower_bound": hybrid,
        "raw_bits": raw,
        "minimum_full_bits_lower_bound": min(pure, hybrid, raw),
        "minimizing_relaxed_hybrid_flip_count": best_flip_count,
    }


@lru_cache(maxsize=4)
def _row_derivative_states(size):
    """Every horizontal derivative of a row; representative starts at zero."""
    import numpy as np

    states = np.arange(1 << (size - 1), dtype=np.int32)
    weights = np.zeros(len(states), dtype=np.int16)
    cell = weights.copy()
    for j in range(size - 1):
        cell ^= (states >> j) & 1
        weights += cell
    return states, weights, np.minimum(weights, size - weights)


def _hamming_min_transform(cost, size):
    """In-place min-plus Hamming cube transform, independently per budget.

    Each butterfly relaxes walking one hypercube edge at cost 1. After all
    dimensions, output[h,f] = min_p(input[p,f] + popcount(h xor p)).
    """
    import numpy as np

    for k in range(size - 1):
        view = cost.reshape(-1, 2, 1 << k, cost.shape[-1])
        a, b = view[:, 0, :, :], view[:, 1, :, :]
        x, y = np.minimum(a, b + 1), np.minimum(b, a + 1)
        a[:], b[:] = x, y


def _charge_weights(cost, weights, budgets, inf):
    """Charge one derivative-dependent number of flips to the budget."""
    import numpy as np

    remaining = budgets[None, :] - weights[:, None]
    shifted = np.take_along_axis(cost, np.maximum(remaining, 0), axis=1)
    shifted[remaining < 0] = inf
    return shifted


def _joint_residual_frontier(grid, max_flips, zero_boundary=False, complement=False):
    """Exact min D cardinality for each at-most F count and last-row cutoff.

    State h is the horizontal derivative of a flip row. There are exactly
    two complementary source rows for each h: choose its minimum weight or
    the orientation forced by a zero base boundary. In the latter case
    the first flip row is entirely fixed. For complement=True exchange
    F with its complement and work in the complemented source.

    For adjacent flip derivatives p,h, the residual D row is
    original_D_row XOR p XOR h. Min-plus Hamming transforms compute the
    minimum number of defects in a prefix of rows at each flip budget.
    To enforce zero D after row r, every subsequent derivative is uniquely
    forced by XOR with the original D row; suffix[r,h] is its minimum
    total flip weight. Combining the prefix and suffix gives the frontier.
    The result's [r,f] entry minimizes |D| over <=f flips with all residual
    positions >=r*(size-1) required zero. r=0 allows only empty D.
    """
    import numpy as np

    size = len(grid)
    # The proof is for the requested 16x16 format (small sizes are also
    # useful for exhaustive tests); exponential row-state count is explicit.
    if size > 16:
        raise ValueError("joint proof supports sides at most 16")
    states, row_weights, minimum_weights = _row_derivative_states(size)
    inf = 1000  # > maximum feasible count and weight at side <=16
    budgets = np.arange(max_flips + 1, dtype=np.int16)
    _, positions = old.transform(grid)
    original = set(positions)
    defects = [sum(1 << j for j in range(size - 1)
                   if (i - 1) * (size - 1) + j in original)
               for i in range(1, size)]
    weights = [
        (row_weights if not (grid[i][0] ^ complement) else size - row_weights)
        if zero_boundary else minimum_weights
        for i in range(size)
    ]
    if zero_boundary:
        first = [b ^ complement for b in grid[0]]
        derivative = sum((a ^ b) << j for j, (a, b) in enumerate(zip(first, first[1:])))
        weights[0] = weights[0].copy()
        weights[0][states != derivative] = inf
    suffix = [None] * size
    suffix[-1] = np.zeros(len(states), dtype=np.int16)
    for i in range(size - 2, -1, -1):
        suffix[i] = (weights[i + 1] + suffix[i + 1])[states ^ defects[i]]
    dp = np.where(weights[0][:, None] <= budgets, 0, inf).astype(np.int16)
    frontier = [_charge_weights(dp, suffix[0], budgets, inf).min(axis=0)]
    for i in range(1, size):
        _hamming_min_transform(dp, size)
        dp = _charge_weights(dp[states ^ defects[i - 1]], weights[i], budgets, inf)
        frontier.append(_charge_weights(dp, suffix[i], budgets, inf).min(axis=0))
    return np.array(frontier)


def joint_full_bits_lower_bound(grid, known_cost):
    """Stronger all-F lossless bound using coupled D weight and final row.

    This relaxation counts all possible F, not merely selector paths. A
    record with more expensive outer/exception overhead than the known pure
    or raw charge cannot win. The enum charge is symmetric about N/2; for
    nonzero base boundary allow either flip polarity at the smaller gamma
    count cost. For zero boundary, analyze each polarity separately.
    """
    grid = old._binary_grid(grid)
    size = len(grid)
    n = size * size
    d_space = (size - 1) ** 2
    _, positions = old.transform(grid)
    masks = _cell_incidence(size)
    defects = sum(1 << p for p in positions)
    relaxed = _residual_bounds(defects, masks, d_space)
    # Every hybrid base has at least four bits; for f>N/2 its gamma
    # header is no cheaper than at q=N-f. Thus pruning in q is safe.
    eligible = [q for q in range(n // 2 + 1)
                if 2 + 2 * (q + 1).bit_length() - 1 + _entropy_width(n, q) + 4 <= known_cost]
    if not eligible:
        return known_cost
    max_flips = max(eligible)
    best = known_cost
    for zero_boundary, complement in ((False, False), (True, False), (True, True)):
        frontier = _joint_residual_frontier(grid, max_flips, zero_boundary, complement)
        for q in eligible:
            f = n - q if complement else q
            overhead = 2 + 2 * (f + 1).bit_length() - 1 + _entropy_width(n, f)
            if overhead + 4 >= best:
                continue
            lo0, end0, hi0 = relaxed[q]
            # Empty D uses the special flat base with 31-bit boundary.
            if frontier[0, q] == 0:
                best = min(best, overhead + 2 * size + 1)
            for row in range(1, size):
                # If the actual last defect is in this row, there is a
                # lower bound on its final position and an upper bound on
                # the total D cardinality, AND frontier[row,q] jointly
                # constrains D cardinality for this last-position cutoff.
                lo = max(1, lo0, int(frontier[row, q]))
                end = max(end0, (row - 1) * (size - 1) + 1)
                hi = min(hi0, row * (size - 1))
                if lo <= hi and end <= row * (size - 1):
                    best = min(best, overhead + _residual_inner_bound(size, not zero_boundary,
                                                                      lo, end, hi))
    return best


def all_flip_set_certificate(stream, *, budget=2560, minimum_score=0, minimum_noisy_full=0, joint=True):
    """Optimistic all-F relaxation with the real round-9 fallback ladder.

    If the target costs more than budget even here, the threshold is provably
    unobtainable under the format. Otherwise the relaxation is inconclusive.
    The exact candidate certificate remains independent and authoritative for
    the optimum over the deployed candidate set.
    """
    from . import round9_codec as codec

    stream = tuple(stream)
    if not stream:
        raise ValueError("empty stream")
    size = len(stream[0][1])
    full_score = size.bit_length()
    outcomes, patterns = [], []
    for label, grid in stream:
        if len(grid) != size:
            raise ValueError("stream grid side mismatch")
        bound = lossless_lower_bounds(grid)
        if joint and size <= 16:
            known = min(bound["plaquette_bits"], bound["raw_bits"])
            # If simple incidence already reaches the known pure/raw
            # upper bound, no expensive coupled computation is necessary.
            coupled = (known if bound["minimum_full_bits_lower_bound"] == known
                       else joint_full_bits_lower_bound(grid, known))
            bound["incidence_only_full_bits_lower_bound"] = bound["minimum_full_bits_lower_bound"]
            bound["joint_residual_full_bits_lower_bound"] = coupled
            bound["minimum_full_bits_lower_bound"] = max(bound["minimum_full_bits_lower_bound"], coupled)
        patterns.append({"family": label, **bound})
        outcomes.append(tuple((scale + 1, 0, codec.fallback_bits(size, scale))
                              for scale in range(full_score - 1))
                        + ((full_score, int(label == "noisy_parity"),
                            bound["minimum_full_bits_lower_bound"]),))
    rel = _summary(_outcome_costs(outcomes), budget, minimum_score, minimum_noisy_full)
    return {
        "scope": "optimistic all-F cost relaxation, not actual encodings",
        "joint_residual_frontier": joint and size <= 16,
        "budget_bits": budget,
        "minimum_score": rel["minimum_score"],
        "minimum_noisy_full": minimum_noisy_full,
        "minimum_full_bits_lower_bound": sum(p["minimum_full_bits_lower_bound"] for p in patterns),
        "maximum_score_upper_bound": rel["optimum_score"],
        "maximum_noisy_full_upper_bound_any_score": rel["maximum_noisy_full_at_any_feasible_score"],
        "minimum_pass_bits_lower_bound": rel["minimum_pass_bits"],
        "pass_line_impossible_under_format": not rel["pass_line_feasible"],
        "patterns": patterns,
    }
