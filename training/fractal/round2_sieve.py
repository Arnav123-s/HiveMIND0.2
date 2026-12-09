"""Round 2A: budgeted, parity-sieve-routed exact count memories.

State costs are logical fixed-width payload bits, not Python heap sizes.
Pattern slots are ordered by arrival and framed by their allocated lengths.
The source grids/labels are held only by the experimental verifier. An
incoming candidate can be coarsened before admission; resident payloads
never exceed the budget.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from random import Random

from .round2_pyramid import (
    CountPyramid2D,
    FactoredParityPyramid,
    parity_generators,
)


L = 16
BUDGET = 2_560
SCALES = (1, 2, 4, 8, 16)
STREAM_SEED = 20261212
NEGATIVE_SEED = 20261213
TAG_BITS = 1


def clumped_grid(rng: Random, size: int = L) -> tuple[tuple[int, ...], ...]:
    """Uniformly draw 1..3 rectangles, each uniform over all nonempty rectangles."""
    grid = [[0] * size for _ in range(size)]
    for _ in range(rng.randint(1, 3)):
        a, b = sorted(rng.sample(range(size + 1), 2))
        c, d = sorted(rng.sample(range(size + 1), 2))
        for i in range(a, b):
            for j in range(c, d):
                grid[i][j] = 1
    return tuple(map(tuple, grid))


def parity_grid(rng: Random, size: int = L) -> tuple[tuple[int, ...], ...]:
    # Fix the redundant gauge; each of 2**(2*size-1) grids then occurs equally.
    r = (0,) + tuple(rng.getrandbits(1) for _ in range(size - 1))
    c = tuple(rng.getrandbits(1) for _ in range(size))
    return tuple(tuple(x ^ y for y in c) for x in r)


def random_grid(rng: Random, size: int = L) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(rng.getrandbits(1) for _ in range(size)) for _ in range(size))


def independent_parity(grid) -> bool:
    """Independent ground truth for negative sampling (anchor identity)."""
    return all(
        grid[i][j] == (grid[i][0] ^ grid[0][j] ^ grid[0][0])
        for i in range(len(grid))
        for j in range(len(grid))
    )


def generate_stream(seed: int = STREAM_SEED):
    rng = Random(seed)
    labels = ["parity"] * 16 + ["clumped"] * 16
    rng.shuffle(labels)
    return [
        (label, (parity_grid if label == "parity" else clumped_grid)(rng))
        for label in labels
    ]


def flat_cost(size: int, level: int) -> int:
    """Fixed array width: (size / side)^2 * ceil(log2(side^2 + 1))."""
    side = 1 << level
    return (size // side) ** 2 * (side * side).bit_length()


def direct_count(grid, row: int, col: int, side: int) -> int:
    return sum(sum(grid[i][col:col + side]) for i in range(row, row + side))


@dataclass(frozen=True)
class FlatCountArray:
    """Exactly one retained scale; bit-packed row-major unsigned counts."""

    size: int
    level: int
    payload: int

    @property
    def bits(self) -> int:
        return flat_cost(self.size, self.level)

    @classmethod
    def from_grid(cls, grid, level: int = 0):
        side = 1 << level
        width = (side * side).bit_length()
        payload = 0
        offset = 0
        for i in range(0, len(grid), side):
            for j in range(0, len(grid), side):
                payload |= direct_count(grid, i, j, side) << offset
                offset += width
        return cls(len(grid), level, payload)

    def query(self, row: int, col: int, side: int):
        stored = 1 << self.level
        if side < stored:
            raise ValueError("query finer than retained counts")
        width = (stored * stored).bit_length()
        mask = (1 << width) - 1
        n = self.size // stored
        i, j = row // stored, col // stored
        blocks = side // stored
        count = sum(
            (self.payload >> ((a * n + b) * width)) & mask
            for a in range(i, i + blocks)
            for b in range(j, j + blocks)
        )
        return count, width * blocks * blocks

    def coarsen(self):
        """Sum groups of four retained counts, without the original grid."""
        side = 1 << (self.level + 1)
        if side > self.size:
            raise ValueError("already at coarsest level")
        width = (side * side).bit_length()
        payload = offset = 0
        for row in range(0, self.size, side):
            for col in range(0, self.size, side):
                count, _ = self.query(row, col, side)
                payload |= count << offset
                offset += width
        return type(self)(self.size, self.level + 1, payload)


def _subcount_range(total: int, available: int, subset: int) -> tuple[int, int]:
    """Tight integer range given only the parent sum and subset capacity."""
    return max(0, total - (available - subset)), min(subset, total)


def recover_query(state, row: int, col: int, side: int) -> tuple[int | None, int]:
    """Return the exactly identifiable count, or None, and payload bits read.

    Omitted fields are not guesses: if all compatible underlying states agree
    we recover the count. Query bounds are tight because hidden descendants of
    each retained count are unconstrained, apart from the factored gauge bit.
    """
    stored = 1 << state.level
    if side >= stored:
        return state.query(row, col, side)
    a, b = (row // stored) * stored, (col // stored) * stored
    if not isinstance(state, FactoredParityPyramid):
        total, read = state.query(a, b, stored)
        lo, hi = _subcount_range(total, stored * stored, side * side)
        return (lo if lo == hi else None), read

    r_total, r_read = state.row_count(a, stored)
    c_total, c_read = state.col_count(b, stored)
    # r[0] == 0 is known without storage. The parent/subset capacity drops
    # by one iff that interval includes r[0].
    r_bounds = _subcount_range(r_total, stored - (a == 0), side - (row == 0))
    c_bounds = _subcount_range(c_total, stored, side)
    possible = [side * (r + c) - 2 * r * c for r in r_bounds for c in c_bounds]
    lo, hi = min(possible), max(possible)
    return (lo if lo == hi else None), r_read + c_read


def exact_scale_count(state) -> int:
    """Count only scales whose *every* aligned block count is identifiable."""
    count = state.size.bit_length() - state.level
    # If one block is ambiguous at a scale, its unknown total implies some
    # child count must also be ambiguous, so no finer scale can score.
    for level in range(state.level - 1, -1, -1):
        side = 1 << level
        if any(
            recover_query(state, i, j, side)[0] is None
            for i in range(0, state.size, side)
            for j in range(0, state.size, side)
        ):
            break
        count += 1
    return count


def charge(state) -> int:
    return state.bits + TAG_BITS


def budgeted_stream(stream, routed: bool, budget: int = BUDGET, *,
                    fallback=CountPyramid2D, plan_levels=None):
    """Use greedy coarsening unless a policy supplies target retained levels.

    On overflow a planner receives only the packed resident and pending
    states plus the budget; it must choose reachable levels that fit. Both
    policies use the same one-level coarsening and admission/accounting loop.
    """
    resident = []
    peak = 0
    admission_bits = []
    coarsenings = []
    for index, (_label, grid) in enumerate(stream):
        generators = parity_generators(grid) if routed else None
        incoming = (
            FactoredParityPyramid.from_generators(*generators)
            if generators is not None
            else fallback.from_grid(grid)
        )
        target_levels = None
        if plan_levels is not None and sum(map(charge, resident)) + charge(incoming) > budget:
            target_levels = tuple(plan_levels((*resident, incoming), budget))
            if len(target_levels) != index + 1:
                raise ValueError("plan must supply one level per pattern")
        while sum(map(charge, resident)) + charge(incoming) > budget:
            # An input can be coarsened while outside resident memory. Never
            # insert a full object first and then shrink the overflowing store.
            candidates = []
            for i, state in enumerate((*resident, incoming)):
                if (1 << state.level) == state.size:
                    continue
                coarse = state.coarsen()
                if target_levels is not None and coarse.level > target_levels[i]:
                    continue
                freed = charge(state) - charge(coarse)
                loss = exact_scale_count(state) - exact_scale_count(coarse)
                candidates.append((Fraction(loss, freed), i, coarse, loss, freed))
            if not candidates:
                raise ValueError("budget too small to retain every pattern")
            # A planner has already selected all target levels. Execute its
            # legal transitions oldest first; greedy still compares ratios.
            ratio, i, coarse, loss, freed = min(
                candidates, key=(lambda item: item[:2]) if target_levels is None
                else (lambda item: item[1])
            )
            if i == index:
                incoming = coarse
            else:
                resident[i] = coarse
            coarsenings.append({
                "arrival": index, "pattern": i, "loss": loss,
                "bits_freed": freed, "resident_bits_after": sum(map(charge, resident)),
                "loss_per_bit": [ratio.numerator, ratio.denominator],
            })
            assert sum(map(charge, resident)) <= budget
        if target_levels is not None and tuple(
            state.level for state in (*resident, incoming)
        ) != target_levels:
            raise ValueError("plan specifies unreachable or unnecessary coarsening")
        resident.append(incoming)
        bits = sum(map(charge, resident))
        assert bits <= budget
        peak = max(peak, bits)
        admission_bits.append(bits)
    return resident, peak, admission_bits, coarsenings


def optimal_flat(stream, budget: int = BUDGET):
    """Exact multiple-choice allocation; per-pattern level scores may differ.

    One DP entry per aggregate score: the minimum-bit allocation attaining
    that score. At equal score and cost choose lexicographically smaller
    level sequence (older patterns prioritized for finer resolution).
    """
    choices = [
        [FlatCountArray.from_grid(grid, level) for level in range(len(grid).bit_length())]
        for _label, grid in stream
    ]
    dp = {0: (0, ())}
    for options in choices:
        next_dp = {}
        for score, (bits, levels) in dp.items():
            for state in options:
                new_bits = bits + charge(state)
                if new_bits > budget:
                    continue
                new_score = score + exact_scale_count(state)
                entry = new_bits, levels + (state.level,)
                if new_score not in next_dp or entry < next_dp[new_score]:
                    next_dp[new_score] = entry
        dp = next_dp
    if not dp:
        raise ValueError("budget too small to retain every pattern")
    optimal_score = max(dp)
    bits, levels = dp[optimal_score]
    result = [options[level] for options, level in zip(choices, levels)]
    assert sum(map(charge, result)) == bits <= budget
    return result


def _mode(state) -> str:
    if isinstance(state, FactoredParityPyramid):
        return "factored"
    if isinstance(state, FlatCountArray):
        return "flat"
    return "2d"


def measure(stream, states, peak, admission_bits=None, coarsenings=None):
    """Verify every recoverable aligned count against independent direct sums."""
    scale_records = {
        str(side): {
            "queries": 0, "bits_read": 0,
            "complete_scale_queries": 0, "complete_scale_bits_read": 0,
        }
        for side in SCALES
    }
    allocation = []
    histogram = Counter()
    exact = clumped = 0
    for index, ((label, grid), state) in enumerate(zip(stream, states)):
        scales = []
        for side in SCALES:
            queries = bits_read = 0
            for i in range(0, L, side):
                for j in range(0, L, side):
                    value, payload_read = recover_query(state, i, j, side)
                    if value is not None:
                        assert value == direct_count(grid, i, j, side)
                        queries += 1
                        bits_read += payload_read + TAG_BITS
            record = scale_records[str(side)]
            record["queries"] += queries
            record["bits_read"] += bits_read
            if queries == (L // side) ** 2:
                scales.append(side)
                record["complete_scale_queries"] += queries
                record["complete_scale_bits_read"] += bits_read
        score = len(scales)
        assert score == exact_scale_count(state)
        exact += score
        if label == "clumped":
            clumped += score
        mode = _mode(state)
        histogram[f"{label}/{mode}/level_{state.level}"] += 1
        allocation.append({
            "index": index, "family": label, "mode": mode,
            "level": state.level, "block_size": 1 << state.level,
            "bits": charge(state), "exact_scales": scales,
        })
    total = len(stream) * len(SCALES)
    clumped_total = sum(label == "clumped" for label, _ in stream) * len(SCALES)
    scores = {
        "total_bits": sum(map(charge, states)),
        "peak_resident_bits": peak,
        "exact_pattern_scales": exact,
        "total_pattern_scales": total,
        "overall_percent": 100 * exact / total,
        "clumped_exact_pattern_scales": clumped,
        "clumped_total_pattern_scales": clumped_total,
        "clumped_percent": 100 * clumped / clumped_total,
        "allocation": allocation,
        "allocation_histogram": dict(sorted(histogram.items())),
        "admission_bits": admission_bits,
        "coarsenings": coarsenings,
    }
    queries = sum(r["queries"] for r in scale_records.values())
    bits_read = sum(r["bits_read"] for r in scale_records.values())
    complete_queries = sum(r["complete_scale_queries"] for r in scale_records.values())
    complete_bits = sum(r["complete_scale_bits_read"] for r in scale_records.values())
    reads = {
        "query_count": queries,
        "bits_read": bits_read,
        "mean_bits_per_query": bits_read / queries,
        "complete_scale_query_count": complete_queries,
        "complete_scale_bits_read": complete_bits,
        "complete_scale_mean_bits_per_query": complete_bits / complete_queries,
        "by_scale": scale_records,
    }
    return scores, reads


def certify(stream, seed: int = NEGATIVE_SEED):
    """Test independently prequalified fresh negatives and round-trip accepts."""
    rng = Random(seed)
    result = {
        "negative_seed": seed, "negative_count": 0, "false_accepts": 0,
        "negatives_by_family": {}, "rejected_genuine_parity_candidates": {},
        "false_accepts_by_family": {}, "round_trip_candidates": 0,
        "round_trip_exact": 0, "parity_stream_accepts": 0,
        "clumped_stream_accepts": 0,
    }

    def round_trip(grid, generators):
        result["round_trip_candidates"] += 1
        encoded = FactoredParityPyramid.from_generators(*generators)
        if tuple(map(tuple, encoded.to_grid())) == grid:
            result["round_trip_exact"] += 1

    for label, grid in stream:
        generators = parity_generators(grid)
        if generators is not None:
            result[f"{label}_stream_accepts"] += 1
            round_trip(grid, generators)

    for family, generator in (("clumped", clumped_grid), ("uniform", random_grid)):
        count = rejects = false = 0
        while count < 5_000:
            grid = generator(rng)
            # A genuine parity grid is not a false accept; reject it before
            # running the sieve to produce exactly 5,000 true negatives.
            if independent_parity(grid):
                rejects += 1
                continue
            count += 1
            generators = parity_generators(grid)
            if generators is not None:
                false += 1
                round_trip(grid, generators)
        result["negative_count"] += count
        result["false_accepts"] += false
        result["negatives_by_family"][family] = count
        result["rejected_genuine_parity_candidates"][family] = rejects
        result["false_accepts_by_family"][family] = false

    candidates = result["round_trip_candidates"]
    result["round_trip_percent"] = 100 * result["round_trip_exact"] / candidates if candidates else None
    return result


def run() -> dict:
    stream = generate_stream()
    routed, reads = measure(stream, *budgeted_stream(stream, routed=True))
    pure, _ = measure(stream, *budgeted_stream(stream, routed=False))
    flat_states = optimal_flat(stream)
    flat, _ = measure(stream, flat_states, sum(map(charge, flat_states)))
    certification = certify(stream)
    margin = routed["clumped_percent"] - pure["clumped_percent"]
    return {
        "configuration": {
            "size": L, "budget_bits": BUDGET, "mode_tag_bits": TAG_BITS,
            "scales": list(SCALES), "stream_seed": STREAM_SEED,
            "stream_order": [label for label, _ in stream],
            "flat_state_costs": [flat_cost(L, level) for level in range(5)],
            "clumped_generator": (
                "1..3 independent rectangles, each uniformly sampled over "
                "all nonempty rectangles via two distinct boundary coordinates per axis"
            ),
            "forgetting_tie_break": "oldest arrival index, incoming included before admission",
            "oracle_tie_break": "minimum bits, then finer levels for older patterns",
            "exact_scale_definition": (
                "every aligned count uniquely determined by retained state, "
                "including finer counts if forced by the stored sums and gauge"
            ),
            "read_definition": (
                "independent cold query, field widths actually accessed plus one mode tag; "
                "all individually exact aligned queries; complete-scale subtotal also reported"
            ),
        },
        "machines": {"routed": routed, "pure_2d": pure, "optimal_flat": flat},
        "certification": certification,
        "reads": reads,
        "clumped_margin_points": margin,
        "pass_lines": {
            "routed_overall_at_least_78_percent": routed["overall_percent"] >= 78.0,
            "clumped_margin_at_least_3_points": margin >= 3.0,
            "zero_false_accepts_and_exact_round_trip": (
                certification["false_accepts"] == 0
                and certification["negative_count"] == 10_000
                and certification["round_trip_percent"] == 100.0
                and certification["parity_stream_accepts"] == 16
            ),
            "mean_read_at_most_13_bits": reads["mean_bits_per_query"] <= 13.0,
        },
    }
