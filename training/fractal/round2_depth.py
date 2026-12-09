"""Part B: streamed depth diagnostic against an exact mixed-level flat oracle.

The count accuracy score here differs from Part A's guaranteed exact-scale
score: a query is a hit whenever its predicted integer count equals truth.
"""

from dataclasses import dataclass
from fractions import Fraction
from random import Random

from .round2_pyramid import CountPyramid2D, pyramid2d_bits


# No matching memory experiment was present in the checked round-1 materials.
# Fix the fallback protocol before producing measurements.
PATTERNS = 32
SEEDS_32 = tuple(range(20261220, 20261230))
SEEDS_64 = SEEDS_32[:5]
BUDGET_FRACTIONS = (Fraction(85, 100), Fraction(1), Fraction(115, 100))
BASE_BITS_PER_PATTERN = 10


def clumped_grid(size: int, max_side: int, rng: Random) -> list[list[int]]:
    """1..3 rectangles; width and height independently uniform in 2..max_side.

    Conditional on the sampled dimensions, the top-left corner is uniform
    among all fitting placements. Overlapping rectangles form a binary union.
    """
    grid = [[0] * size for _ in range(size)]
    for _ in range(rng.randint(1, 3)):
        height, width = rng.randint(2, max_side), rng.randint(2, max_side)
        top, left = rng.randrange(size - height + 1), rng.randrange(size - width + 1)
        for row in range(top, top + height):
            grid[row][left:left + width] = [1] * width
    return grid


def aligned_counts(grid: list[list[int]]) -> list[list[list[int]]]:
    """Truth/evaluator counts at all levels (level k has block side 2**k)."""
    levels = [grid]
    while len(levels[-1]) > 1:
        lower = levels[-1]
        n = len(lower)
        levels.append([
            [lower[r][c] + lower[r][c + 1]
             + lower[r + 1][c] + lower[r + 1][c + 1]
             for c in range(0, n, 2)]
            for r in range(0, n, 2)
        ])
    return levels


def flat_bits(size: int, level: int) -> int:
    """Fixed-width counts at just one scale; an empty final option costs 0."""
    if level == size.bit_length():
        return 0
    side = 1 << level
    if side > size:
        raise ValueError("invalid level")
    # Counts range from 0 through side**2 inclusive.
    return (size // side) ** 2 * (side * side).bit_length()


@dataclass(frozen=True)
class FlatCounts:
    """An actual packed flat count array, with its logical depth supplied by slot."""

    size: int
    level: int
    payload: int

    @classmethod
    def from_counts(cls, size: int, level: int, counts: list[list[int]]):
        width = (4 ** level).bit_length()
        payload = 0
        offset = 0
        for row in counts:
            for count in row:
                payload |= count << offset
                offset += width
        assert offset == flat_bits(size, level)
        return cls(size, level, payload)

    @property
    def bits(self) -> int:
        return flat_bits(self.size, self.level)

    def level_grid(self) -> list[list[int]]:
        n = self.size >> self.level
        width = (4 ** self.level).bit_length()
        mask = (1 << width) - 1
        return [
            [(self.payload >> ((r * n + c) * width)) & mask for c in range(n)]
            for r in range(n)
        ]


def query_hits(
    truth: list[list[list[int]]],
    retained_level: int,
    retained: list[list[int]] | None,
) -> list[int]:
    """Evaluate only predictions available from the retained count matrix.

    Coarser counts sum exactly. Finer sub-block counts are predicted as the
    rounded uniform share of the containing retained block, ties round up.
    Without any state the default prediction is zero at every scale.
    """
    if retained is None:
        return [sum(count == 0 for row in level for count in row) for level in truth]
    # Aggregates of retained counts give exact predictions at/coarser levels.
    coarse = aligned_counts(retained)
    hits = []
    for level, expected in enumerate(truth):
        if level >= retained_level:
            predicted = coarse[level - retained_level]
            hits.append(sum(
                actual == pred
                for expected_row, predicted_row in zip(expected, predicted)
                for actual, pred in zip(expected_row, predicted_row)
            ))
        else:
            ratio = 1 << (retained_level - level)
            divisor = ratio ** 2
            predictions = [
                [(count + divisor // 2) // divisor for count in row]
                for row in retained
            ]
            hits.append(sum(
                actual == predictions[r // ratio][c // ratio]
                for r, row in enumerate(expected)
                for c, actual in enumerate(row)
            ))
    return hits


def score_units(hits: list[int]) -> int:
    """Integer numerator for equal-scale weighting, denominator L² * scales."""
    return sum(hit * 4 ** level for level, hit in enumerate(hits))


def flat_oracle(
    profiles: list[list[int]], costs: list[int], budget: int
) -> tuple[int, list[int]]:
    """Exact multiple-choice knapsack; one level (including empty) per pattern.

    Scores are integer equal-scale hit units. The predictive accuracy of each
    possible level is observed by the external evaluator. Spending less is the
    tie-break between equal final scores; within an exact cost, first encountered
    in ascending predecessor cost and ascending level order wins.
    """
    dp = {0: 0}
    choices = []
    for profile in profiles:
        next_dp = {}
        parents = {}
        for spent in sorted(dp):
            for level, (cost, units) in enumerate(zip(costs, profile)):
                total = spent + cost
                score = dp[spent] + units
                if total <= budget and score > next_dp.get(total, -1):
                    next_dp[total] = score
                    parents[total] = spent, level
        dp = next_dp
        choices.append(parents)
    spent = max(dp, key=lambda b: (dp[b], -b))
    optimum = dp[spent]
    levels = []
    for parents in reversed(choices):
        spent, level = parents[spent]
        levels.append(level)
    return optimum, levels[::-1]


def stream_pyramid(
    grids: list[list[list[int]]], budget: int
) -> tuple[list[CountPyramid2D | None], int, list[int]]:
    """Finest-first, oldest-tie streaming admission; empty is a valid final slot.

    The arriving source and its transient encoding are scratch. Make room before
    adding the new persistent slot, coarsening either an old slot or the pending
    new one. Previously discarded counts are never restored.
    """
    size = len(grids[0])
    empty = size.bit_length()
    states = []
    occupancy = []
    spent = 0
    for grid in grids:
        pending = CountPyramid2D.from_grid(grid)
        candidates = states + [pending]
        pending_bits = pending.bits
        while spent + pending_bits > budget:
            index = min(
                (i for i, state in enumerate(candidates) if state is not None),
                key=lambda i: (candidates[i].level, i),
            )
            state = candidates[index]
            replacement = None if state.level == empty - 1 else state.coarsen()
            new_bits = replacement.bits if replacement is not None else 0
            candidates[index] = replacement
            if index == len(states):
                pending = replacement
                pending_bits = new_bits
            else:
                states[index] = replacement
                spent -= state.bits - new_bits
                assert spent <= budget
        states.append(pending)
        spent += pending_bits
        assert spent == sum(state.bits for state in states if state is not None)
        assert spent <= budget
        occupancy.append(spent)
    return states, max(occupancy, default=0), occupancy


def _arm_record(
    truths: list[list[list[list[int]]]],
    states: list[CountPyramid2D | FlatCounts | None],
    budget: int,
    occupancy: list[int],
) -> dict:
    size = len(truths[0][0])
    scales = size.bit_length()
    levels = [state.level if state is not None else scales for state in states]
    costs = [state.bits if state is not None else 0 for state in states]
    aggregate_hits = [0] * scales
    for truth, level, state in zip(truths, levels, states):
        hits = query_hits(truth, level, state.level_grid() if state is not None else None)
        aggregate_hits = [a + b for a, b in zip(aggregate_hits, hits)]
    units = score_units(aggregate_hits)
    denominator = len(states) * size ** 2 * scales
    final_bits = sum(costs)
    assert final_bits <= budget
    assert max(occupancy, default=0) <= budget
    return {
        "score_units": units,
        "score_denominator": denominator,
        "accuracy_percent": float(Fraction(100 * units, denominator)),
        "scale_hits": aggregate_hits,
        "scale_queries": [len(states) * (size >> k) ** 2 for k in range(scales)],
        "levels": levels,
        "level_histogram": {str(k): levels.count(k) for k in range(scales + 1)},
        "bits_by_pattern": costs,
        "final_bits": final_bits,
        "peak_persistent_bits": max(occupancy, default=0),
        "bits_after_each_arrival": occupancy,
    }


def run_seed(size: int, max_side: int, seed: int, budget: int) -> dict:
    rng = Random(seed)
    grids = [clumped_grid(size, max_side, rng) for _ in range(PATTERNS)]
    truths = [aligned_counts(grid) for grid in grids]  # outside either machine
    scales = size.bit_length()

    pyramid_states, _, occupancy = stream_pyramid(grids, budget)
    pyramid = _arm_record(truths, pyramid_states, budget, occupancy)

    # Oracle scores all levels on truth, but only the chosen packed counts
    # survive in the flat machine. The allocation is allowed perfect hindsight.
    costs = [flat_bits(size, level) for level in range(scales + 1)]
    profiles = [
        [score_units(query_hits(truth, level, truth[level]))
         for level in range(scales)] + [score_units(query_hits(truth, scales, None))]
        for truth in truths
    ]
    optimum, allocation = flat_oracle(profiles, costs, budget)
    flat_states = []
    flat_occupancy = []
    spent = 0
    for truth, level in zip(truths, allocation):
        state = FlatCounts.from_counts(size, level, truth[level]) if level < scales else None
        flat_states.append(state)
        spent += state.bits if state is not None else 0
        flat_occupancy.append(spent)
        assert spent <= budget
    flat = _arm_record(truths, flat_states, budget, flat_occupancy)
    assert flat["score_units"] == optimum  # independently re-score stored state
    # Any pyramid allocation is feasible for flat at the same retained levels:
    # a single flat count matrix carries identical count information at or
    # above that resolution for no greater field cost. This is an invariant of
    # this decoder/cost model, not a pass threshold inferred from measurements.
    assert all(flat_bits(size, level) <= pyramid2d_bits(size, level)
               for level in range(scales))
    assert flat["score_units"] >= pyramid["score_units"]
    delta_units = pyramid["score_units"] - flat["score_units"]
    return {
        "seed": seed,
        "pyramid": pyramid,
        "flat_oracle": flat,
        "delta_units": delta_units,
        "delta_points": float(Fraction(100 * delta_units, pyramid["score_denominator"])),
    }


def run_condition(size: int, max_side: int, fraction: Fraction, seeds: tuple[int, ...]) -> dict:
    bits_per_pattern = BASE_BITS_PER_PATTERN * size ** 2 // 32 ** 2
    budget = int(fraction * bits_per_pattern * PATTERNS)
    trials = [run_seed(size, max_side, seed, budget) for seed in seeds]
    denominator = sum(t["pyramid"]["score_denominator"] for t in trials)
    pyramid_units = sum(t["pyramid"]["score_units"] for t in trials)
    flat_units = sum(t["flat_oracle"]["score_units"] for t in trials)
    delta = Fraction(100 * (pyramid_units - flat_units), denominator)
    return {
        "size": size,
        "rectangle_side_min": 2,
        "rectangle_side_max": max_side,
        "budget_fraction": float(fraction),
        "budget_bits": budget,
        "budget_bits_per_cell": float(Fraction(budget, PATTERNS * size ** 2)),
        "pyramid_level_costs": [pyramid2d_bits(size, l) for l in range(size.bit_length())] + [0],
        "flat_level_costs": [flat_bits(size, l) for l in range(size.bit_length() + 1)],
        "patterns_per_seed": PATTERNS,
        "seeds": list(seeds),
        "mean_pyramid_percent": float(Fraction(100 * pyramid_units, denominator)),
        "mean_flat_oracle_percent": float(Fraction(100 * flat_units, denominator)),
        "mean_delta_points": float(delta),
        "delta_points_fraction": [delta.numerator, delta.denominator],
        "trials": trials,
    }


def run() -> dict:
    b1 = [run_condition(32, 16, fraction, SEEDS_32) for fraction in BUDGET_FRACTIONS]
    b2 = {
        "scaled": run_condition(64, 32, Fraction(1), SEEDS_64),
        "fixed_pixel": run_condition(64, 16, Fraction(1), SEEDS_64),
    }
    m1 = [Fraction(*row["delta_points_fraction"]) for row in b1]
    scaled = Fraction(*b2["scaled"]["delta_points_fraction"])
    fixed = Fraction(*b2["fixed_pixel"]["delta_points_fraction"])
    cliff = m1[0] < Fraction(8, 10) or m1[2] < Fraction(8, 10)
    real = all(m > Fraction(12, 10) for m in m1)
    mechanism = scaled >= 2 and fixed < 2
    return {
        "protocol": {
            "round1_parameters_found": False,
            "fallback": "1-3 rectangles; dimensions independently uniform in 2..max_side; "
                        "uniform fitting origin; union; 10 bits per pattern at L=32 scaled by area",
            "pyramid_tie_break": "finest level first, then earliest arrival; drop root if necessary",
            "score": "Actual exact integer count hits, equal weight per scale and pattern; "
                     "round-half-up uniform density below retained resolution; zero without state",
            "empty_level": "log2(L)+1; 0 bits; default count prediction zero",
            "budget_accounting": "Packed count fields plus pyramid's specified extra reserved bit; "
                                 "pattern identity and level known from fixed indexed slots and their "
                                 "widths; no mode tags or Python object/directory overhead charged",
            "oracle": "Offline exact multiple-choice knapsack over all levels including empty; "
                      "scores measured by external evaluator; re-score actual selected packed arrays",
            "oracle_dominance": "With this decoder, flat at a given level retains the same count "
                                "information as a pyramid and costs no more. Thus the exact mixed-level "
                                "oracle cannot be outscored by the streaming pyramid.",
            "nonmonotone_prediction_scores": "The zero-state default may get more hits than some "
                                             "retained-level uniform density estimates, so a larger "
                                             "budget need not improve the streaming arm's score.",
        },
        "B1": b1,
        "B2": b2,
        "readings": {
            "B1_side_budget_below_0_8": cliff,
            "B1_all_budgets_above_1_2": real,
            "B1_interpretation": (
                "budget-cliff criterion triggered" if cliff else
                "real-mechanism criterion met" if real else "inconclusive"
            ),
            "B2_scaled_at_least_2_and_fixed_below_2": mechanism,
        },
    }
