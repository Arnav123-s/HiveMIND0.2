"""Round 5 A1: exact count-frontier forgetting, independent of the routed store.

A collapse is legal when its four children are terminals. Only their sum is
retained. No checkerboard or affine prior is assumed when answering reads:
all binary assignments consistent with the retained frontier are possible.
The pass lines are audit targets, not inputs to the optimization.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import chain


BUDGETS = (84, 83, 82, 81, 70)
QUADRANT_WEIGHTS = (32, 2, 3, 4)
REQUIRED = {
    "fully_expanded_bits": 85,
    "legal_five_collapse_orders": 524256,
    "budget_feasible_orders": 96,
    "optimal_orders": 24,
    "optimal_completed_quadrants": [1],
    "attempted_reads_per_epoch": 300,
    "attempted_reads_total": 1500,
    "optimal_successful_reads": 1384,
}
LATER_CHECKS = {
    "saturated_quadrant_2": {"optimal_successful_reads": 1500},
    "affine_family": {"recognized_arrays": 32, "possible_arrays": 65536},
    "greedy_failure": {"greedy_successful_reads": 0, "optimal_successful_reads": 99},
}


@dataclass(frozen=True, slots=True)
class Block:
    level: int
    row: int
    col: int
    mask: int
    count: int
    children: int  # bit mask of the four child node IDs; zero for a cell

    @property
    def area(self) -> int:
        return 1 << (2 * self.level)

    @property
    def count_bits(self) -> int:
        return 2 * self.level + 1


def node_ids(frontier: int):
    """Yield exactly those node IDs present in the bit mask."""
    while frontier:
        low = frontier & -frontier
        yield low.bit_length() - 1
        frontier ^= low


class CountFrontier:
    """Aligned quadtree geometry with true counts for fixture construction.

    A frontier is an integer bit mask of disjoint terminal nodes. Reads use
    only geometry and the counts of terminals in that frontier; internal or
    forgotten descendant counts are never consulted.
    """

    def __init__(self, grid):
        size = len(grid)
        if (not size or size & (size - 1) or
                any(len(row) != size or any(x not in (0, 1) for x in row)
                    for row in grid)):
            raise ValueError("expected a square power-of-two binary grid")
        self.size = size
        self.depth = size.bit_length() - 1
        bits = sum(int(value) << (r * size + c)
                   for r, row in enumerate(grid) for c, value in enumerate(row))
        blocks = []
        self.index = {}
        for level in range(self.depth + 1):
            width = 1 << level
            for r in range(0, size, width):
                for c in range(0, size, width):
                    mask = sum(1 << (y * size + x)
                               for y in range(r, r + width)
                               for x in range(c, c + width))
                    half = width // 2
                    children = sum(1 << self.index[level - 1, r + dy, c + dx]
                                   for dy in (0, half) for dx in (0, half)) if level else 0
                    self.index[level, r, c] = len(blocks)
                    blocks.append(Block(level, r, c, mask, (bits & mask).bit_count(), children))
        self.blocks = tuple(blocks)
        self.parents = tuple(i for i, b in enumerate(self.blocks) if b.children)
        self.full = (1 << (size * size)) - 1

    def frontier_bits(self, frontier: int) -> int:
        """Count every visited noncell split flag and terminal count width."""
        terminals = tuple(self.blocks[i] for i in node_ids(frontier))
        # Every expanded node has exactly four children. Hence there are
        # (F - 1)/3 expanded nodes, plus the noncell terminals with flags.
        expanded_nodes = (len(terminals) - 1) // 3
        return expanded_nodes + sum(b.count_bits + bool(b.children) for b in terminals)

    def collapses(self, frontier: int):
        for i in self.parents:
            children = self.blocks[i].children
            if frontier & children == children:
                yield i, (frontier ^ children) | (1 << i)

    def legal_order_count(self, epochs: int) -> int:
        @lru_cache(maxsize=None)
        def count(frontier, left):
            if not left:
                return 1
            return sum(count(next_frontier, left - 1)
                       for _, next_frontier in self.collapses(frontier))

        return count(self.full, epochs)

    def budget_orders(self, budgets):
        """Enumerate at most one collapse per epoch, including legal no-ops."""
        @lru_cache(maxsize=None)
        def bits(frontier):
            return self.frontier_bits(frontier)

        def visit(frontier, epoch, order, states):
            if epoch == len(budgets):
                yield order, states
                return
            for i, candidate in chain(((None, frontier),), self.collapses(frontier)):
                if bits(candidate) <= budgets[epoch]:
                    yield from visit(candidate, epoch + 1, order + (i,), states + (candidate,))

        yield from visit(self.full, 0, (), ())

    def read_bounds(self, frontier: int, query: int) -> tuple[int, int]:
        """Sharp count bounds using only the disjoint terminal counts.

        If k cells of a size-n terminal of count q intersect the query, its
        contribution is in [max(0,q-(n-k)), min(q,k)]. These endpoints are
        independently attainable within each disjoint terminal. Reading is
        successful iff the summed endpoints coincide.
        """
        lower = upper = 0
        for i in node_ids(frontier):
            b = self.blocks[i]
            k = (query & b.mask).bit_count()
            lower += max(0, b.count - (b.area - k))
            upper += min(b.count, k)
        return lower, upper

    def successful_reads(self, frontier: int, requests) -> int:
        total = 0
        for query, weight in requests:
            lower, upper = self.read_bounds(frontier, query)
            if lower == upper:
                total += weight
        return total


def checkerboard_fixture():
    tree = CountFrontier(tuple(tuple((r + c) % 2 for c in range(8)) for r in range(8)))
    requests = []
    for b in tree.blocks:
        if b.level == 0:
            requests.append((b.mask, 1))
        elif b.level == 1:
            quadrant = 2 * (b.row // 4) + b.col // 4
            requests.append((b.mask, QUADRANT_WEIGHTS[quadrant]))
    return tree, tuple(requests)


def run() -> dict:
    """Check the first A1 fixture and obey the stop rule on any mismatch."""
    tree, requests = checkerboard_fixture()
    reads_per_epoch = sum(weight for _, weight in requests)
    budgets = BUDGETS
    feasible = list(tree.budget_orders(budgets))

    @lru_cache(maxsize=None)
    def reads(frontier):
        return tree.successful_reads(frontier, requests)

    scores = [(sum(reads(s) for s in states), order, states) for order, states in feasible]
    best = max(score for score, _, _ in scores)
    optimal = [(order, states) for score, order, states in scores if score == best]
    quadrants = sorted({2 * (b.row // 4) + b.col // 4
                        for _, states in optimal
                        for i in node_ids(states[-1])
                        if (b := tree.blocks[i]).level == 2})
    actual = {
        "fully_expanded_bits": tree.frontier_bits(tree.full),
        "legal_five_collapse_orders": tree.legal_order_count(len(budgets)),
        "budget_feasible_orders": len(feasible),
        "optimal_orders": len(optimal),
        "optimal_completed_quadrants": quadrants,
        "attempted_reads_per_epoch": reads_per_epoch,
        "attempted_reads_total": reads_per_epoch * len(budgets),
        "optimal_successful_reads": best,
    }
    mismatches = [{"metric": key, "actual": actual[key], "required": expected}
                  for key, expected in REQUIRED.items() if actual[key] != expected]
    example_order, example_states = optimal[0]
    example_epochs = [reads(s) for s in example_states]
    # If weights were probabilities proportional to these integers instead,
    # independent draws would give this expectation, not a deterministic
    # count unless a concrete draw schedule is provided.
    normalized_expected = Fraction(best * REQUIRED["attempted_reads_per_epoch"], reads_per_epoch)
    return {
        "status": "failed" if mismatches else "incomplete",
        "passed": False,
        "required": dict(REQUIRED),
        "actual": actual,
        "mismatches": mismatches,
        "budgets": list(budgets),
        "quadrant_weights": list(QUADRANT_WEIGHTS),
        "read_interpretation": "Each nonnegative integer weight is a repeated aligned block read in every epoch, after any collapse.",
        "example_optimal_collapse_order": [
            {"level": tree.blocks[i].level, "row": tree.blocks[i].row, "col": tree.blocks[i].col}
            if i is not None else None for i in example_order
        ],
        "example_optimal_epoch_bits": [tree.frontier_bits(s) for s in example_states],
        "example_optimal_epoch_successful_reads": example_epochs,
        "example_optimal_epoch_failed_reads": [reads_per_epoch - score for score in example_epochs],
        "optimal_failed_reads": reads_per_epoch * len(budgets) - best,
        "literal_read_weight_sum": "64 + 4 * (32 + 2 + 3 + 4) = 228",
        "relative_weight_interpretation": {
            "assumption": "300 independently drawn reads per epoch, probability proportional to the given weights; no concrete draw schedule supplied",
            "expected_optimal_successful_reads_fraction": str(normalized_expected),
            "expected_optimal_successful_reads": float(normalized_expected),
        },
        "not_run_due_to_stop_rule": list(LATER_CHECKS) if mismatches else [],
        "not_run_required": LATER_CHECKS,
    }
