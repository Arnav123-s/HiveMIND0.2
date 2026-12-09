"""Round 6 Part C: the three previously deferred verification checks.

The read model is the round-5 exact count frontier: a query is successful iff
all arrays consistent with the retained counts give the same answer.
"""
from functools import lru_cache

from .round5_forgetting import (
    BUDGETS, QUADRANT_WEIGHTS, CountFrontier, checkerboard_fixture, node_ids,
)


def _node_description(tree, node):
    if node is None:
        return None
    block = tree.blocks[node]
    return {"level": block.level, "row": block.row, "col": block.col}


def saturated_quadrant(value=1):
    """Run the literal read multiset with the bottom-left quadrant saturated."""
    if value not in (0, 1):
        raise ValueError("saturation must be zero or one")
    _, requests = checkerboard_fixture()
    grid = tuple(tuple(value if r >= 4 and c < 4 else (r + c) % 2
                       for c in range(8)) for r in range(8))
    tree = CountFrontier(grid)
    attempted = sum(weight for _, weight in requests)

    @lru_cache(maxsize=None)
    def reads(state):
        return tree.successful_reads(state, requests)

    best = -1
    optimal = []
    feasible_count = 0
    for order, states in tree.budget_orders(BUDGETS):
        feasible_count += 1
        score = sum(reads(state) for state in states)
        if score > best:
            best = score
            optimal.clear()
        if score == best:
            optimal.append((order, states))
    order, states = optimal[0]
    quadrants = sorted({2 * (tree.blocks[i].row // 4) + tree.blocks[i].col // 4
                        for _, states in optimal for i in node_ids(states[-1])
                        if tree.blocks[i].level == 2})
    return {
        "passed": best == attempted * len(BUDGETS) == 1140,
        "saturated_quadrant": 2,
        "saturated_value": value,
        "budgets": list(BUDGETS),
        "cell_multiplicity": 1,
        "quadrant_weights": list(QUADRANT_WEIGHTS),
        "other_weights": 0,
        "attempted_reads_per_epoch": attempted,
        "attempted_reads_total": attempted * len(BUDGETS),
        "budget_feasible_orders": feasible_count,
        "optimal_orders": len(optimal),
        "optimal_completed_quadrants": quadrants,
        "optimal_successful_reads": best,
        "example_optimal_order": [_node_description(tree, i) for i in order],
        "example_epoch_bits": [tree.frontier_bits(state) for state in states],
        "example_epoch_successful_reads": [reads(state) for state in states],
    }


def affine_parameters(bits):
    """Recognize x(z)=a·z XOR b, z=(row bits, column bits), on a 4x4 grid.

    The 16-bit row-major array indexes z=4*row+col directly. Values at z=0
    and the four coordinate basis vectors force b and a; check all cells.
    """
    if not 0 <= bits < 1 << 16:
        raise ValueError("expected the 16-bit row-major array mask")
    b = bits & 1
    a = sum((((bits >> (1 << k)) & 1) ^ b) << k for k in range(4))
    for z in range(16):
        if ((bits >> z) & 1) != (((a & z).bit_count() & 1) ^ b):
            return None
    return a, b


def affine_family():
    """Enumerate all arrays and compare to all 32 directly generated masks."""
    recognized = {bits: pair for bits in range(1 << 16)
                  if (pair := affine_parameters(bits)) is not None}
    # Independent generator: XOR the four coordinate-plane masks, then the
    # constant mask. This avoids relying on the recognizer's dot-product test.
    planes = [sum(1 << z for z in range(16) if z & (1 << k)) for k in range(4)]
    generated = {}
    for a in range(16):
        for b in range(2):
            mask = 0xffff if b else 0
            for k, plane in enumerate(planes):
                if a & (1 << k):
                    mask ^= plane
            generated[mask] = (a, b)
    return {
        "passed": len(recognized) == 32 and recognized == generated,
        "possible_arrays": 1 << 16,
        "recognized_arrays": len(recognized),
        "distinct_generated_affine_arrays": len(generated),
        "matches_generated_family": recognized == generated,
        "recognized_masks": sorted(recognized),
    }


GREEDY_WEIGHTS = ((99, 0), (0, 100), (0, 100), (0, 100))
GREEDY_BUDGETS = (20, 6)


def greedy_failure(*, aggregate_counts=False, budgets=GREEDY_BUDGETS):
    """A fully enumerated two-deadline collapse-loss counterexample.

    A/B/C/D are the four mixed 2x2 checkerboard blocks. For the fine-detail
    interpretation of their read weights, each repeated query targets one
    representative cell of the block: collapsing that block loses its detail.
    Epoch 1's cap requires at least one collapse; epoch 2's cap requires the
    final root collapse. Multiple legal collapses per epoch are permitted.
    For comparison, aggregate 2x2 count queries survive the first-level
    collapse and are a different fixture, not an interchangeable read.
    """
    tree = CountFrontier(tuple(tuple((r + c) % 2 for c in range(4)) for r in range(4)))
    blocks = [tree.index[1, row, col] for row in (0, 2) for col in (0, 2)]
    labels = {node: name for node, name in zip(blocks, "ABCD")}
    root = tree.index[2, 0, 0]
    labels[root] = "root"
    query_nodes = blocks if aggregate_counts else [
        tree.index[0, tree.blocks[i].row, tree.blocks[i].col] for i in blocks]
    requests = [tuple((tree.blocks[i].mask, weight[epoch])
                      for i, weight in zip(query_nodes, GREEDY_WEIGHTS))
                for epoch in range(len(budgets))]

    @lru_cache(maxsize=None)
    def reads(state, epoch):
        return tree.successful_reads(state, requests[epoch])

    @lru_cache(maxsize=None)
    def reachable(state):
        # Every legal descendant frontier, including no action, with one
        # representative legal action sequence per frontier. Scores, costs,
        # and all future available actions depend only on the frontier.
        states = {state: ()}
        for i, candidate in tree.collapses(state):
            for final, rest in reachable(candidate).items():
                states.setdefault(final, (i,) + rest)
        return states

    @lru_cache(maxsize=None)
    def optimum(state, epoch):
        if epoch == len(budgets):
            return 0, ()
        best = None
        for final, order in reachable(state).items():
            if tree.frontier_bits(final) > budgets[epoch]:
                continue
            future, rest = optimum(final, epoch + 1)
            candidate = (reads(final, epoch) + future, ((order, final),) + rest)
            if best is None or candidate[0] > best[0]:
                best = candidate
        if best is None:
            raise ValueError("infeasible budget")
        return best

    state = tree.full
    greedy = []
    first_epoch_losses = []
    for epoch, budget in enumerate(budgets):
        order = []
        while tree.frontier_bits(state) > budget:
            choices = []
            for i, candidate in tree.collapses(state):
                # Cumulative exact read loss if this one action is taken now
                # and its effects persist to the end (myopic about the other
                # required future collapses).
                loss = sum(reads(state, e) - reads(candidate, e)
                           for e in range(epoch, len(budgets)))
                choices.append((loss, i, candidate))
            if not choices:
                raise ValueError("infeasible budget")
            if epoch == 0 and not order:
                first_epoch_losses = [{"block": labels[i], "loss": loss}
                                      for loss, i, _ in choices]
            _, i, state = min(choices)
            order.append(i)
        greedy.append((tuple(order), state))

    optimal_score, optimal = optimum(tree.full, 0)
    greedy_score = sum(reads(state, epoch) for epoch, (_, state) in enumerate(greedy))

    def schedule_result(schedule):
        return [{"collapse_order": [labels[i] for i in order],
                 "bits": tree.frontier_bits(state),
                 "successful_reads": reads(state, epoch)}
                for epoch, (order, state) in enumerate(schedule)]

    return {
        "passed": greedy_score == 0 and optimal_score == 99,
        "read_type": "aggregate 2x2 count" if aggregate_counts else "one cell within each 2x2 block",
        "weights": {label: list(weight) for label, weight in zip("ABCD", GREEDY_WEIGHTS)},
        "attempted_reads_per_epoch": [sum(weight for _, weight in epoch) for epoch in requests],
        "fully_expanded_bits": tree.frontier_bits(tree.full),
        "root_retained_count": tree.blocks[root].count,
        "root_query_bounds": {label: list(tree.read_bounds(1 << root, tree.blocks[i].mask))
                              for label, i in zip("ABCD", query_nodes)},
        "budgets": list(budgets),
        "all_reachable_frontiers": len(reachable(tree.full)),
        "feasible_epoch_1_frontiers": sum(tree.frontier_bits(state) <= budgets[0]
                                         for state in reachable(tree.full)),
        "greedy_first_epoch_cumulative_losses": first_epoch_losses,
        "greedy_successful_reads": greedy_score,
        "optimal_successful_reads": optimal_score,
        "greedy_schedule": schedule_result(greedy),
        "optimal_schedule": schedule_result(optimal),
    }


def run_part_c():
    saturated = saturated_quadrant()
    affine = affine_family()
    greedy = greedy_failure()
    alternate = greedy_failure(aggregate_counts=True)
    return {
        "passed": all(result["passed"] for result in (saturated, affine, greedy)),
        "saturated_quadrant_2": saturated,
        "affine_family": affine,
        "greedy_failure": greedy,
        "alternative_aggregate_count_reads": alternate,
        "requirements": {
            "saturated_quadrant_2": {"optimal_successful_reads": 1140},
            "affine_family": {"recognized_arrays": 32, "possible_arrays": 65536},
            "greedy_failure": {"greedy_successful_reads": 0, "optimal_successful_reads": 99},
        },
    }
