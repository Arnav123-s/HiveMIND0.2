"""Round 6 Part C: literal multiplicities and independent exhaustive checks."""
from training.fractal.round6_part_c import (
    affine_parameters, affine_family, greedy_failure, run_part_c, saturated_quadrant,
)


def test_literal_saturated_quadrant_succeeds_with_either_saturation_value():
    for value in (0, 1):
        result = saturated_quadrant(value)
        assert result["passed"]
        assert result["quadrant_weights"] == [32, 2, 3, 4]
        assert result["attempted_reads_per_epoch"] == 64 + 4 * (32 + 2 + 3 + 4) == 228
        assert result["attempted_reads_total"] == 1140
        assert result["optimal_successful_reads"] == 1140
        assert result["example_epoch_successful_reads"] == [228] * 5
        assert result["example_epoch_bits"] == [84, 83, 82, 81, 70]
        assert result["budget_feasible_orders"] == 96
        assert result["optimal_completed_quadrants"] == [2]
        assert result["optimal_orders"] == 24


def test_affine_recognizer_checks_all_65536_arrays_and_rejects_one_bit_flips():
    result = affine_family()
    assert result["passed"]
    assert result["possible_arrays"] == 65536
    assert result["distinct_generated_affine_arrays"] == result["recognized_arrays"] == 32
    assert result["matches_generated_family"]
    assert affine_parameters(0) == (0, 0)
    assert affine_parameters(0xffff) == (0, 1)
    assert affine_parameters(0xaaaa) == (1, 0)  # least significant column bit
    assert affine_parameters(0xff00) == (8, 0)  # most significant row bit
    assert len({affine_parameters(bits) for bits in result["recognized_masks"]}) == 32
    for mask in result["recognized_masks"]:
        for z in range(16):
            assert affine_parameters(mask ^ (1 << z)) is None


def test_greedy_uses_persistent_cumulative_loss_not_deadline_aware_loss():
    result = greedy_failure()
    assert result["passed"]
    assert result["attempted_reads_per_epoch"] == [99, 300]
    assert result["fully_expanded_bits"] == 21
    assert result["budgets"] == [20, 6]
    assert result["all_reachable_frontiers"] == 17
    assert result["feasible_epoch_1_frontiers"] == 16
    assert result["greedy_first_epoch_cumulative_losses"] == [
        {"block": "A", "loss": 99}, {"block": "B", "loss": 100},
        {"block": "C", "loss": 100}, {"block": "D", "loss": 100},
    ]
    assert result["greedy_schedule"] == [
        {"collapse_order": ["A"], "bits": 20, "successful_reads": 0},
        {"collapse_order": ["B", "C", "D", "root"], "bits": 6, "successful_reads": 0},
    ]
    assert result["optimal_schedule"] == [
        {"collapse_order": ["B"], "bits": 20, "successful_reads": 99},
        {"collapse_order": ["A", "C", "D", "root"], "bits": 6, "successful_reads": 0},
    ]
    assert result["greedy_successful_reads"] == 0
    assert result["optimal_successful_reads"] == 99
    assert result["root_retained_count"] == 8
    assert result["root_query_bounds"] == {label: [0, 1] for label in "ABCD"}


def test_greedy_counterexample_depends_on_early_deadline_and_fine_detail_reads():
    aggregate = greedy_failure(aggregate_counts=True)
    assert (aggregate["greedy_successful_reads"], aggregate["optimal_successful_reads"]) == (99, 99)
    assert aggregate["root_query_bounds"] == {label: [0, 4] for label in "ABCD"}
    no_early_deadline = greedy_failure(budgets=(21, 6))
    assert (no_early_deadline["greedy_successful_reads"], no_early_deadline["optimal_successful_reads"]) == (99, 99)
    # All four 2x2 blocks collapsed before epoch 2, without forcing the root
    # collapse, has the same result for fine-detail reads.
    all_blocks = greedy_failure(budgets=(20, 17))
    assert (all_blocks["greedy_successful_reads"], all_blocks["optimal_successful_reads"]) == (0, 99)


def test_part_c_reproduces_all_three_fixed_checks():
    result = run_part_c()
    assert result["passed"]
    assert result == run_part_c()
    for name, requirements in result["requirements"].items():
        assert result[name]["passed"]
        for metric, expected in requirements.items():
            assert result[name][metric] == expected
