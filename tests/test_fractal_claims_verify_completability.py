"""Regression tests for the exact audit, including its falsified literal claim."""
from functools import lru_cache

from training.fractal.claims_verify_completability import (
    _affine_profile,
    check_completability,
)


@lru_cache(maxsize=1)
def _result():
    return check_completability()


def test_all_unrestricted_partial_configurations_and_affine_sets():
    result = _result()
    assert result["full_arrays"] == 512
    assert result["observation_patterns"] == 512
    assert result["partial_configurations"] == 19683
    assert result["full_array_comparisons"] == 19683 * 512
    assert result["completable_configurations"] == result["affine_solution_sets"] == 19683
    assert result["noncompletable_configurations"] == result["affine_mismatches"] == 0
    assert result["unrestricted_completion_count_formula_mismatches"] == []
    assert result["incidence_rank_vs_components_mismatches"] == []
    assert result["cycle_space_dimension_mismatches"] == []
    assert result["cyclic_patterns"] == 184
    assert result["codimension_mismatches"] == result["total_mismatches"] == 14384
    assert result["cycle_constraint_mismatches"] == 9528
    assert result["cycle_satisfying_configurations"] == 10155
    assert not result["passed"]


def test_exact_mismatch_groups_cover_all_failing_patterns_and_assignments():
    groups = _result()["mismatch_patterns"]
    assert len(groups) == 184
    assert len({group["observation_mask"] for group in groups}) == 184
    total_union = total_cycle = 0
    for group in groups:
        mask, k = group["observation_mask"], group["observation_count"]
        submasks = [v for v in range(512) if v & mask == v]
        assert len(submasks) == group["assignment_count"] == 1 << k
        assert group["codimension_mismatch_observed_one_masks"] == "all"
        assert group["total_mismatch_observed_one_masks"] == "all"
        assert group["affine_mismatch_observed_one_masks"] == []
        violating = [v for v in submasks if any((v & cycle).bit_count() % 2
                                                 for cycle in group["nonempty_cycle_masks"])]
        assert violating == group["cycle_constraint_mismatch_observed_one_masks"]
        assert len(violating) == group["cycle_constraint_mismatch_count"]
        assert group["actual_solution_profiles"] == [{
            "completion_count": 1 << (9-k), "span_dimension": 9-k, "affine": True,
            "codimension_ambient_9": k, "assignment_count": len(submasks), "observed_one_masks": "all",
        }]
        total_union += len(submasks)
        total_cycle += len(violating)
    assert (total_union, total_cycle) == (14384, 9528)


def test_first_counterexamples_are_ordinary_four_cycle_observations():
    result = _result()
    first = result["first_codimension_witness"]
    assert first["partial_grid"] == [[0, 0, None], [0, 0, None], [None, None, None]]
    assert first["actual_codimension_ambient_9"] == 4
    assert first["predicted_incidence_codimension"] == 3
    assert first["violated_cycle_masks"] == []
    odd = result["first_cycle_witness"]
    assert odd["partial_grid"] == [[1, 0, None], [0, 0, None], [None, None, None]]
    assert odd["violated_cycle_masks"] == [27]
    assert odd["full_completion_count"] == 32
    assert odd["full_completion_masks"] == [v for v in range(512) if v & 27 == 1]
    assert odd["restricted_d_zero_completion_count"] == 0


def test_row_column_incidence_characterization_holds_in_the_separate_d_zero_model():
    alternative = _result()["restricted_d_zero"]
    assert alternative["full_arrays"] == alternative["distinct_potential_arrays"] == 32
    assert alternative["universes_equal"] and alternative["universe_is_affine"]
    assert alternative["ambient_dimension"] == 5
    assert alternative["completable_configurations"] == alternative["affine_solution_sets"] == 10155
    assert alternative["noncompletable_configurations"] == 9528
    assert alternative["partial_configurations"] == 19683
    assert alternative["total_mismatches"] == 0
    assert alternative["solution_set_mismatches_against_potentials"] == 0
    assert alternative["ambient_9_codimension_mismatches_among_completable"] == 10155
    assert alternative["mismatch_details"] == []
    assert alternative["passed"]


def test_affine_checker_distinguishes_nonempty_affine_and_nonaffine_sets():
    assert _affine_profile([]) == (None, False)
    assert _affine_profile([7]) == (0, True)
    assert _affine_profile([0, 1, 2]) == (2, False)
    assert _affine_profile([4, 5, 6, 7]) == (2, True)
