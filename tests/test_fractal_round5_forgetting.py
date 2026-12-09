"""Independent checks for the A1 fixture, including its prescribed stop rule."""

from itertools import product

from training.fractal.round5_forgetting import (
    CountFrontier,
    checkerboard_fixture,
    run,
)


def as_grid(bits):
    return tuple(tuple((bits >> (row * 2 + col)) & 1 for col in range(2))
                 for row in range(2))


def test_frontier_bounds_equal_exhaustive_compatible_counts():
    # A tiny collapsed block's query bounds must account for every compatible
    # assignment, regardless of the actual grid used when storing the count.
    for total, query in product(range(5), range(16)):
        compatible = [bits for bits in range(16) if bits.bit_count() == total]
        tree = CountFrontier(as_grid(compatible[0]))
        _, collapsed = next(tree.collapses(tree.full))
        values = [(bits & query).bit_count() for bits in compatible]
        assert tree.read_bounds(collapsed, query) == (min(values), max(values))
        assert tree.frontier_bits(tree.full) == 5
        assert tree.frontier_bits(collapsed) == 4


def test_legal_parent_collapse_requires_all_four_terminal_children():
    tree = CountFrontier(tuple((0,) * 4 for _ in range(4)))
    assert tree.frontier_bits(tree.full) == 21
    assert len(tuple(tree.collapses(tree.full))) == 4
    assert tree.legal_order_count(5) == 24
    assert list(tree.budget_orders((20, 19, 18, 17, 6)))
    assert not list(tree.budget_orders((20, 19, 18, 17, 5)))


def test_at_most_one_collapse_allows_noop_with_slack():
    tree = CountFrontier(((0, 1), (1, 0)))
    schedules = list(tree.budget_orders((5, 4)))
    root_id, _ = next(tree.collapses(tree.full))
    assert {order for order, _ in schedules} == {(None, root_id), (root_id, None)}


def test_fixture_weights_and_budget_order_constraints():
    tree, requests = checkerboard_fixture()
    assert sum(weight for _, weight in requests) == 64 + 4 * (32 + 2 + 3 + 4)
    orders = list(tree.budget_orders((84, 83, 82, 81, 70)))
    assert len(orders) == 96
    for order, states in orders:
        parents = [tree.blocks[node] for node in order]
        assert [b.level for b in parents] == [1, 1, 1, 1, 2]
        assert all(b.row // 4 == parents[-1].row // 4 and b.col // 4 == parents[-1].col // 4
                   for b in parents[:-1])
        assert [tree.frontier_bits(s) for s in states] == [84, 83, 82, 81, 70]


def test_fixed_pass_lines_are_not_moved_on_read_weight_mismatch():
    result = run()
    assert result == run()
    # Literal weights, not a formula fitted to the requested totals.
    assert result["actual"] == {
        "fully_expanded_bits": 85,
        "legal_five_collapse_orders": 524256,
        "budget_feasible_orders": 96,
        "optimal_orders": 24,
        "optimal_completed_quadrants": [1],
        "attempted_reads_per_epoch": 228,
        "attempted_reads_total": 1140,
        "optimal_successful_reads": 1076,
    }
    assert result["example_optimal_epoch_failed_reads"] == [4, 8, 12, 16, 24]
    assert result["optimal_failed_reads"] == 64
    # Required pass lines are preserved, and a failed verification is not
    # counted as a successful replication merely because the tests pass.
    assert result["mismatches"] == [
        {"metric": "attempted_reads_per_epoch", "actual": 228, "required": 300},
        {"metric": "attempted_reads_total", "actual": 1140, "required": 1500},
        {"metric": "optimal_successful_reads", "actual": 1076, "required": 1384},
    ]
    assert result["status"] == "failed"
    assert not result["passed"]
    assert result["not_run_due_to_stop_rule"] == ["saturated_quadrant_2", "affine_family", "greedy_failure"]
    assert result["not_run_required"]["saturated_quadrant_2"] == {"optimal_successful_reads": 1500}
    assert result["not_run_required"]["affine_family"] == {"recognized_arrays": 32, "possible_arrays": 65536}
    assert result["not_run_required"]["greedy_failure"] == {"greedy_successful_reads": 0, "optimal_successful_reads": 99}
    assert result["relative_weight_interpretation"]["expected_optimal_successful_reads_fraction"] == "26900/19"
