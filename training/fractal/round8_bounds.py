"""Proof-only lower bounds for the round-8 record format.

The relaxation deliberately allows unrealizable residual plaquette patterns.
Its optimistic costs bound *every* exception set, not only the greedy
selector. It is never used to select a deployed record.
"""
from __future__ import annotations

from functools import lru_cache

from . import round7_codec as previous
from . import round8_codec as codec


@lru_cache(maxsize=16)
def _cell_incidence(size):
    """Mask of plaquettes that toggle when a given source cell toggles."""
    return tuple(
        sum(1 << ((i - 1) * (size - 1) + j - 1)
            for i in range(1, size) for j in range(1, size)
            if row in (i - 1, i) and col in (j - 1, j))
        for row in range(size) for col in range(size)
    )


def _coverage_bounds(defects, masks):
    """For each f, optimistic lower bounds on remaining count and last+1.

    To remove a defect in the original set, at least one selected cell must
    be incident to it. Even ignoring overlap and newly created defects,
    at most the sum of the f largest original-defect incidences can vanish.
    Apply the same inequality to each suffix: when its count exceeds this
    optimistic coverage, some one in that suffix must be left.
    """
    positions = [p for p in range(defects.bit_length()) if defects >> p & 1]
    count = len(positions)
    totals = [0]
    for value in sorted(((defects & m).bit_count() for m in masks), reverse=True):
        totals.append(totals[-1] + value)
    last = [0] * len(totals)
    for i, p in enumerate(positions):
        suffix = defects & ~((1 << p) - 1)
        suffix_count = count - i
        total = 0
        for f, value in enumerate([0] + sorted(
            ((suffix & m).bit_count() for m in masks), reverse=True
        )):
            total += value
            if total >= suffix_count:
                break
            last[f] = p + 1
    return [(max(0, count - coverage), end) for coverage, end in zip(totals, last)]


def _residual_inner_bound(size, nonzero_boundary, n_lb, end_lb):
    """Optimistic exact-round-7 inner plaquette bit length.

    For n>0 residual ones and last+1=M, sum of gaps is M-n. For Rice k,
    sum floor(gap / 2**k) >= max(0, ceil(M/2**k)-n), since each remainder
    is <= 2**k-1. Consequently Rice payload >= k*n + max(n, ceil(M/2**k)).
    This expression is monotone in n and M, so their lower bounds suffice.
    Also allow an empty residual whenever the count bound permits it.
    """
    n = max(1, n_lb)
    rice = min(k * n + max(n, (end_lb + (1 << k) - 1) >> k) for k in range(8))
    nonflat = 6 + (2 * size - 1 if nonzero_boundary else 0) + rice
    return min(nonflat, 2 * size + 1) if n_lb == 0 else nonflat


def lossless_lower_bounds(grid) -> dict:
    """Lower bounds for all three lossless record types on one input grid."""
    grid = previous._binary_grid(grid)
    size = len(grid)
    width = codec.address_bits(size)
    _, positions = previous.transform(grid)
    defects = sum(1 << p for p in positions)
    masks = _cell_incidence(size)
    # A zero boundary-difference vector iff all first-row/first-column
    # source cells of the hybrid base are zero. Therefore their original
    # one-valued cells MUST be flipped and no zero-valued boundary cell can
    # be flipped. Account for these forced flips exactly.
    forced = [p for p in range(size * size)
              if (p < size or p % size == 0) and grid[p // size][p % size]]
    zero_defects = defects
    for p in forced:
        zero_defects ^= masks[p]
    interior = [m for p, m in enumerate(masks) if p >= size and p % size != 0]
    nonzero_bounds = _coverage_bounds(defects, masks)
    zero_bounds = _coverage_bounds(zero_defects, interior)
    pure = 2 + len(previous.encode_plaquette(grid))
    # F=empty exact; gamma(1) is one bit.
    hybrid = pure + 1
    best_relaxed_flip_count = 0
    best_relaxed_boundary = "source"
    for f in range(1, size * size + 1):
        overhead = 2 + 2 * (f + 1).bit_length() - 1 + f * width
        # Nonzero base boundary allowed regardless of whether it is actually
        # achievable for this f. Relaxing possible boundary values can only
        # under-estimate the true cost.
        choices = [(True, nonzero_bounds[f])]
        residual_flips = f - len(forced)
        if 0 <= residual_flips < len(zero_bounds):
            choices.append((False, zero_bounds[residual_flips]))
        for flag, (n_lb, end_lb) in choices:
            cost = overhead + _residual_inner_bound(size, flag, n_lb, end_lb)
            if cost < hybrid:
                hybrid = cost
                best_relaxed_flip_count = f
                best_relaxed_boundary = "nonzero" if flag else "zero"
    raw = size * size + 2
    return {
        "D_ones": len(positions),
        "boundary_forced_flips_for_zero": len(forced),
        "plaquette_bits": pure,
        "hybrid_bits_lower_bound": hybrid,
        "raw_bits": raw,
        "fallback_bits": codec.fallback_bits(size),
        "lossless_bits_lower_bound": min(pure, hybrid, raw),
        "plaquette_or_hybrid_bits_lower_bound": min(pure, hybrid),
        "minimizing_relaxed_hybrid_flip_count": best_relaxed_flip_count,
        "minimizing_relaxed_hybrid_boundary": best_relaxed_boundary,
    }


def stream_certificate(stream, minimum_score: int, minimum_noisy_qualifying: int = 0,
                       budget: int = 2560) -> dict:
    """Optimistic cost certificate for the original fixed pass constraints.

    Compute the cheapest possible relaxed record total for every pair
    (score, number of noisy P/H full records). This is an independent
    proof-only DP indexed by outcomes, not the deployed bit-indexed
    allocation; lower-bound costs are not actual encoding candidates.
    """
    stream = tuple(stream)
    if not stream:
        raise ValueError("empty stream")
    side = len(stream[0][1])
    full_score = side.bit_length()
    dp = {(0, 0): 0}
    rows = []
    for index, (label, grid) in enumerate(stream):
        if len(grid) != side:
            raise ValueError("stream grid side mismatch")
        bounds = lossless_lower_bounds(grid)
        rows.append({"index": index, "family": label, **bounds})
        noisy = int(label == "noisy_parity")
        options = (
            (full_score, noisy, bounds["plaquette_or_hybrid_bits_lower_bound"]),
            (3, 0, bounds["fallback_bits"]),
            (full_score, 0, bounds["raw_bits"]),
        )
        nxt = {}
        for (score, qualifying), used in dp.items():
            for new_score, new_qualifying, bits in options:
                key = score + new_score, qualifying + new_qualifying
                nxt[key] = min(nxt.get(key, float("inf")), used + bits)
        dp = nxt
    feasible = [(score, qualifying, bits) for (score, qualifying), bits in dp.items()
                if bits <= budget]
    upper_score = max((score for score, _, _ in feasible), default=None)
    upper_qualifying = max((q for _, q, _ in feasible), default=None)
    pass_bits_lb = min((bits for (score, q), bits in dp.items()
                        if score >= minimum_score and q >= minimum_noisy_qualifying), default=None)
    return {
        "budget_bits": budget,
        "minimum_score": minimum_score,
        "minimum_noisy_qualifying": minimum_noisy_qualifying,
        "minimum_bits_for_both_pass_lines_lower_bound": pass_bits_lb,
        "all_lossless_bits_lower_bound": sum(r["lossless_bits_lower_bound"] for r in rows),
        "maximum_score_upper_bound_within_budget": upper_score,
        "maximum_noisy_qualifying_upper_bound_within_budget": upper_qualifying,
        "pass_lines_impossible_under_record_format": pass_bits_lb is None or pass_bits_lb > budget,
        "patterns": rows,
    }
