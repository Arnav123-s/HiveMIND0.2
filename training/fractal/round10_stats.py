"""Round-10 causal plaquette diagnostics and fixed-count shuffle null.

This module is deliberately independent of the arithmetic coder and decoder:
its empirical contexts come directly from 2x2 grid corners, and its shuffle
reconstruction uses its own raster recurrence. Ideal costs are analytical
log-probabilities, never record prices used for allocation.
"""
from __future__ import annotations

from math import lgamma, log, log2, pi
from random import Random

from . import round9_codec

EVENT_NAMES = (
    "uniform", "opening_corner", "straight_passage", "single_edge_turn",
    "checkerboard_saddle", "closing_corner",
)
CONTEXT_SIZES = {"KT1": 1, "KT3": 3, "KT4": 4, "Frozen24": 24}
KT_MASKS = ("KT1", "KT3", "KT4")
SHUFFLE_SEED = 10_147_160
SHUFFLES = 999


def _boundary_and_defects(grid):
    """Direct transform matching round 9's difference-coded boundary order."""
    n = len(grid)
    if n < 2 or any(len(row) != n or any(bit not in (0, 1) for bit in row) for row in grid):
        raise ValueError("expected a square binary grid")
    return (
        (grid[0][0],) + tuple(grid[0][j] ^ grid[0][j - 1] for j in range(1, n))
        + tuple(grid[i][0] ^ grid[i - 1][0] for i in range(1, n)),
        tuple((i - 1) * (n - 1) + j - 1 for i in range(1, n) for j in range(1, n)
              if grid[i - 1][j - 1] ^ grid[i - 1][j] ^ grid[i][j - 1] ^ grid[i][j]),
    )


def _reconstruct(boundary, defects, n):
    """Independent shuffle reconstruction with prescribed boundary and D set."""
    grid = [bytearray(n) for _ in range(n)]
    grid[0][0] = boundary[0]
    for j in range(1, n):
        grid[0][j] = grid[0][j - 1] ^ boundary[j]
    for i in range(1, n):
        grid[i][0] = grid[i - 1][0] ^ boundary[n - 1 + i]
    present = bytearray((n - 1) ** 2)
    for pos in defects:
        present[pos] = 1
    for i in range(1, n):
        previous, row = grid[i - 1], grid[i]
        k = (i - 1) * (n - 1)
        for j in range(1, n):
            row[j] = previous[j - 1] ^ previous[j] ^ row[j - 1] ^ present[k + j - 1]
    return grid


def context_counts(grid, contexts=None):
    """Four separately indexed models' counts, ordered by context then D.

    KT4 index 2*h+v; KT3 index h+v. Frozen24 index
    8*(h+v)+4*upper_right+2*nw+previous_D. Missing neighbour flags are zero.
    Six plaquette events are exactly (2*(h+v)+D).
    """
    count1, count3, count4, count24 = ([0, 0], [0] * 6, [0] * 8, [0] * 48)
    n = len(grid)
    for i in range(1, n):
        prev, row = grid[i - 1], grid[i]
        prev_d = 0
        for j in range(1, n):
            nw, ne, sw, se = prev[j - 1], prev[j], row[j - 1], row[j]
            h, v = ne ^ nw, sw ^ nw
            d = h ^ sw ^ se
            upper_right = ne ^ prev[j + 1] if j + 1 < n else 0
            c3 = h + v
            c4 = 2 * h + v
            c24 = 8 * c3 + 4 * upper_right + 2 * nw + prev_d
            count1[d] += 1
            count3[2 * c3 + d] += 1
            count4[2 * c4 + d] += 1
            count24[2 * c24 + d] += 1
            prev_d = d
    result = {name: tuple((v[i], v[i + 1]) for i in range(0, len(v), 2))
              for name, v in zip(CONTEXT_SIZES, (count1, count3, count4, count24))}
    if contexts is None:
        return result
    name = {1: "KT1", 3: "KT3", 4: "KT4", 24: "Frozen24"}.get(contexts, contexts)
    if name == "Frozen3":
        name = "KT3"
    return result[name]


def kt_ideal_bits(counts):
    """Exact KT negative log2 marginal likelihood (evaluated in double precision)."""
    return sum((lgamma(n0 + n1 + 1) - lgamma(n0 + 0.5) - lgamma(n1 + 0.5)
                + log(pi)) / log(2)
               for n0, n1 in counts if n0 + n1)


def _context_summary(counts):
    return [{"context": i, "n0": n0, "n1": n1, "total": n0 + n1,
             "p_D0": n0 / (n0 + n1) if n0 + n1 else None,
             "p_D1": n1 / (n0 + n1) if n0 + n1 else None}
            for i, (n0, n1) in enumerate(counts)]


def _summary(counts):
    events = tuple(x for pair in counts["KT3"] for x in pair)
    return {
        "event_counts": dict(zip(EVENT_NAMES, events)),
        "contexts": {name: _context_summary(counts[name]) for name in CONTEXT_SIZES},
    }


def _pattern_summary(grid, counts):
    plaquette_bits = len(round9_codec.encode_plaquette(grid))
    hybrid_bits = len(round9_codec.encode_hybrid(grid, ()))
    return {
        **_summary(counts),
        "ideal_kt_bits": {name: kt_ideal_bits(counts[name]) for name in KT_MASKS},
        "D_ones": counts["KT1"][0][1],
        # The old pure plaquette record is Rice/external-frame priced; the
        # no-exception hybrid is the actual round-9 entropy-capable position
        # format (and includes all old prefix/count/selector metadata).
        "round9_plaquette_bits": plaquette_bits,
        "round9_flat_hybrid_zero_exceptions_bits": hybrid_bits,
        "round9_flat_best_bits": min(plaquette_bits, hybrid_bits),
    }


def stats(grid):
    """Public single-pattern diagnostic mapping."""
    return _pattern_summary(grid, context_counts(grid))


def _pool(counts_by_pattern):
    return {name: tuple((sum(c[name][i][0] for c in counts_by_pattern),
                         sum(c[name][i][1] for c in counts_by_pattern))
                        for i in range(size))
            for name, size in CONTEXT_SIZES.items()}


# Quantized symmetric, non-degenerate table probability.  The null below is
# a separate ideal-price pooled-table statistic, not the adaptive allocator's
# outer optimized score nor its serialized cost; it refits every null sample.
_Q_PROBS = tuple((2 * q + 1) / 64 for q in range(32))
_Q_COSTS = tuple((-log2(1 - p), -log2(p)) for p in _Q_PROBS)


def fit_table(count_rows, contexts):
    """Fit a shared table by exact search over 32 quantized probabilities.

    count_rows is an iterable of context_counts(grid) mappings or context
    tuples indexed as context_counts(grid, contexts). Empty contexts use 15,
    all other ties use the smallest q to make fits deterministic.
    """
    name = {1: "KT1", 3: "KT3", 4: "KT4", 24: "Frozen24"}.get(contexts, contexts)
    if name == "Frozen3":
        name = "KT3"
    rows = tuple(row[name] if isinstance(row, dict) else tuple(row) for row in count_rows)
    width = CONTEXT_SIZES[name]
    if any(len(row) != width for row in rows):
        raise ValueError("context count width mismatch")
    pooled = tuple((sum(row[i][0] for row in rows), sum(row[i][1] for row in rows))
                   for i in range(width))
    return tuple(_best_q(n0, n1) for n0, n1 in pooled)


def _best_q(n0, n1):
    if n0 + n1 == 0:
        return 15
    return min(range(32), key=lambda q: n0 * _Q_COSTS[q][0] + n1 * _Q_COSTS[q][1])


def _frozen_price(counts):
    return sum(n0 * _Q_COSTS[q][0] + n1 * _Q_COSTS[q][1] + 5
               for n0, n1 in counts for q in (_best_q(n0, n1),))


def _gains(counts_by_pattern):
    pool = _pool(counts_by_pattern)
    k1 = sum(kt_ideal_bits(c["KT1"]) for c in counts_by_pattern)
    k3 = sum(kt_ideal_bits(c["KT3"]) for c in counts_by_pattern)
    f1 = _frozen_price(pool["KT1"])
    f3 = _frozen_price(pool["KT3"])
    f24 = _frozen_price(pool["Frozen24"])
    # The winning S1 frozen table is fitted to nonzero-D patterns. That
    # population is invariant under this null because cardinalities are
    # fixed. Independently refit and evaluate it as a supplemental test.
    nonzero = _pool([row for row in counts_by_pattern if row["KT1"][0][1]])
    nz1 = _frozen_price(nonzero["KT1"])
    nz3 = _frozen_price(nonzero["KT3"])
    nz24 = _frozen_price(nonzero["Frozen24"])
    return {"KT1_minus_KT3": k1 - k3,
            "pooled_Frozen1_minus_Frozen3": f1 - f3,
            "pooled_Frozen3_minus_Frozen24": f3 - f24,
            "pooled_Frozen1_minus_Frozen24": f1 - f24,
            "nonzero_D_Frozen1_minus_Frozen3": nz1 - nz3,
            "nonzero_D_Frozen3_minus_Frozen24": nz3 - nz24,
            "nonzero_D_Frozen1_minus_Frozen24": nz1 - nz24}


def _shuffle_null(grids, real, seed, trials):
    rng = Random(seed)
    transforms = [(*_boundary_and_defects(grid), len(grid)) for grid in grids]
    gains = _gains(real)
    null = {key: [] for key in gains}
    for _ in range(trials):
        shuffled_count_rows = []
        for boundary, defects, n in transforms:
            new_defects = rng.sample(range((n - 1) ** 2), len(defects))
            shuffled = _reconstruct(boundary, new_defects, n)
            shuffled_count_rows.append(context_counts(shuffled))
        for key, g in _gains(shuffled_count_rows).items():
            null[key].append(g)
    tests = {}
    for key, actual in gains.items():
        values = null[key]
        exceed = sum(v >= actual for v in values)
        tests[key] = {
            "actual_gain_bits": actual,
            "greater_or_equal_count": exceed,
            "p_value": (1 + exceed) / (trials + 1),
            "null_min_bits": min(values) if values else None,
            "null_max_bits": max(values) if values else None,
            "null_mean_bits": sum(values) / len(values) if values else None,
            "null_gains_bits": values,
        }
    return {
        "seed": seed, "trials": trials,
        "method": "Independent uniform positions without replacement for each pattern; same boundary and D count; reconstruct raster from scratch; refit both all-pattern and nonzero-D frozen tables for every shuffle. One-sided (1 + # G_null >= G_real)/(trials+1).",
        "frozen_statistic_scope": "Descriptive ideal-price gain for all-pattern and nonzero-D populations (p=(2q+1)/64, fitted by quantized likelihood, 5 bits per entry included); nonzero-D membership is invariant under the null. Not a p-value for the allocator, outer population-search procedure, or serialized cost gain.",
        "tests": tests,
    }


def measure(stream, *, shuffle_seed=SHUFFLE_SEED, shuffle_trials=SHUFFLES):
    """Deterministic pattern and pooled diagnostics plus fixed-count null tests."""
    stream = tuple(stream)
    if not stream or type(shuffle_trials) is not int or shuffle_trials < 0:
        raise ValueError("expected nonempty stream and nonnegative shuffle count")
    grids = tuple(grid for _, grid in stream)
    rows = [context_counts(grid) for grid in grids]
    patterns = [{"index": i, "family": family, **_pattern_summary(grid, counts)}
                for i, ((family, grid), counts) in enumerate(zip(stream, rows))]
    pooled = _summary(_pool(rows))
    pooled["D_ones"] = sum(p["D_ones"] for p in patterns)
    populations = {"all_patterns": rows,
                   "nonzero_D_patterns": [c for c in rows if c["KT1"][0][1]]}
    pooled["frozen_fit_tables"] = {
        population: {"patterns": len(population_rows),
                     **{name: list(fit_table(population_rows, name))
                        for name in ("Frozen3", "Frozen24")}}
        for population, population_rows in populations.items()}
    pooled["sum_pattern_ideal_kt_bits"] = {
        name: sum(p["ideal_kt_bits"][name] for p in patterns) for name in KT_MASKS}
    pooled["sum_round9_flat_bits"] = {
        name: sum(p[name] for p in patterns) for name in (
            "round9_plaquette_bits", "round9_flat_hybrid_zero_exceptions_bits", "round9_flat_best_bits")}
    return {
        "event_mapping": {name: {"h_plus_v": i // 2, "D": i % 2}
                          for i, name in enumerate(EVENT_NAMES)},
        "context_mapping": {"KT1": "0", "KT3": "h+v", "KT4": "2*h+v",
                            "Frozen24": "8*(h+v)+4*upper_right+2*NW+previous_D"},
        "ideal_price_definition": "Sum of -log2(B(n0+1/2,n1+1/2)/B(1/2,1/2)) independently per context and pattern, exact analytical KT marginal likelihood evaluated in floating point; not serialized bits.",
        "patterns": patterns, "pooled": pooled,
        "shuffle": _shuffle_null(grids, rows, shuffle_seed, shuffle_trials),
    }
