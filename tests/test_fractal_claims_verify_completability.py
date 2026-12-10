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


def test_all_fixed_d_cosets_and_boundary_representatives_are_exact():
    fixed = _result()["fixed_d"]
    assert fixed["D_fields"] == 16
    assert fixed["boundary_choices"] == fixed["coset_member_count"] == 512
    assert fixed["full_array_membership_checks"] == 16 * 512
    assert fixed["base_xor_flat_member_checks"] == 512 * 32
    assert fixed["base_coset_mismatch_details"] == []
    assert fixed["flat_shift_permutation_mismatch_masks"] == []
    assert fixed["relative_shift_case_pairs_directly_checked"] == 32 * 19683
    assert fixed["relative_shift_case_pair_mismatch_details"] == []
    assert fixed["flat_shift_cycle_offset_checks"] > 0
    assert fixed["flat_shift_cycle_offset_mismatch_details"] == []
    assert fixed["representative_case_pairs_covered_by_verified_relabeling"] == 512 * 19683
    assert fixed["representative_case_counts_derived_by_verified_relabeling"] == {
        "total": 314928 * 32,
        "completable": 162480 * 32,
        "noncompletable": 152448 * 32,
        "shifted_cycle_mismatches": 0,
        "completion_affine_mismatches": 0,
        "completion_fiber_beta1_mismatches": 162464 * 32,
        "completion_fiber_incidence_rank_mismatches": 0,
        "observation_image_pattern_cases": 8192 * 32,
        "observation_image_beta1_mismatches": 0,
        "unshifted_cycle_mismatches": 91584 * 32,
    }
    flat = fixed["per_D"][0]["full_coset_masks"]
    all_full_arrays = []
    for d, row in enumerate(fixed["per_D"]):
        assert row["interior_d_mask"] == d
        assert len(row["all_boundary_base_masks"]) == len(row["full_coset_masks"]) == 32
        assert sorted(row["all_boundary_base_masks"]) == row["full_coset_masks"]
        assert row["canonical_base_mask"] == row["all_boundary_base_masks"][0]
        assert all(sorted(base ^ f for f in flat) == row["full_coset_masks"]
                   for base in row["all_boundary_base_masks"])
        all_full_arrays.extend(row["full_coset_masks"])
    assert sorted(all_full_arrays) == list(range(512))


def test_fixed_d_fiber_codimension_and_image_codimension_are_distinct():
    fixed = _result()["fixed_d"]
    assert fixed["distinct_D_case_pairs"] == fixed["partial_configurations"] == 16 * 19683
    assert fixed["full_member_comparisons"] == 16 * 19683 * 32
    assert fixed["completable_configurations"] == fixed["affine_solution_sets"] == 162480
    assert fixed["noncompletable_configurations"] == 152448
    assert fixed["completion_affine_mismatches"] == fixed["completion_count_mismatches"] == 0
    assert fixed["completion_fiber_incidence_rank_mismatches"] == 0
    assert fixed["completion_fiber_beta1_mismatches"] == 162464
    assert fixed["completion_fiber_beta1_mismatch_patterns"] == 8176
    assert fixed["completion_ambient_9_rank_mismatches"] == fixed["completion_ambient_9_beta1_mismatches"] == 162480
    assert fixed["observation_image_patterns"] == 8192
    assert fixed["observation_image_beta1_mismatches"] == fixed["observation_image_incidence_rank_mismatches"] == 0
    assert fixed["observation_image_affine_mismatches"] == fixed["observation_image_set_mismatches_against_relative_flat"] == 0
    assert fixed["solution_set_mismatches_against_relative_flat"] == fixed["shifted_cycle_mismatches"] == 0
    assert fixed["unshifted_cycle_mismatches"] == 91584
    assert fixed["unshifted_cycle_false_positives"] == fixed["unshifted_cycle_false_negatives"] == 45792
    assert [row["unshifted_cycle_mismatches"] for row in fixed["per_D"]] == [
        0, 5376, 5376, 5376, 5376, 5376, 7200, 7200,
        5376, 7200, 5376, 7200, 5376, 7200, 7200, 5376,
    ]
    assert all(row["completable_configurations"] == 10155 for row in fixed["per_D"])
    assert all(row["completion_fiber_beta1_mismatches"] == 10154 for row in fixed["per_D"])
    assert fixed["corrected_mismatch_details"] == fixed["ledger_mismatch_details"] == []
    assert fixed["corrected_characterization_passed"]
    assert not fixed["asserted_completion_fiber_beta1_passed"]


def test_fixed_d_mismatch_ledger_reconstructs_counts_and_exact_case_labels():
    fixed = _result()["fixed_d"]
    assert len(fixed["mismatch_patterns"]) == 511
    fiber_count = raw_count = 0
    for group in fixed["mismatch_patterns"]:
        mask = group["observation_mask"]
        assignments = [v for v in range(512) if v & mask == v]
        relative = group["relative_completable_observed_one_masks"]
        if relative == "all":
            relative = assignments
        # Independently form the flat image from the stored brute force coset.
        assert relative == sorted({x & mask for x in fixed["per_D"][0]["full_coset_masks"]})
        assert group["fiber_beta1_mismatch_D_masks"] == list(range(16))
        computed_fiber = computed_raw = 0
        raw_ds = []
        for d, row in enumerate(fixed["per_D"]):
            cases = {v ^ (row["canonical_base_mask"] & mask) for v in relative}
            assert cases == {x & mask for x in row["full_coset_masks"]}
            computed_fiber += len(cases)
            raw_mismatches = cases ^ set(relative)
            if raw_mismatches:
                raw_ds.append(d)
            computed_raw += len(raw_mismatches)
        assert computed_fiber == group["fiber_beta1_mismatch_case_count"]
        assert computed_raw == group["unshifted_cycle_mismatch_case_count"]
        assert raw_ds == group["unshifted_cycle_mismatch_D_masks"]
        fiber_count += computed_fiber
        raw_count += computed_raw
    assert (fiber_count, raw_count) == (162464, 91584)


def test_fixed_d_counterexamples_include_single_cell_and_shifted_odd_cycle():
    fixed = _result()["fixed_d"]
    one = fixed["first_beta1_witness"]
    assert one["observation_mask"] == 1 and one["observed_one_mask"] == 0
    assert one["completion_fiber_codimension_in_5"] == one["incidence_rank_gf2"] == 1
    assert one["observation_image_codimension_in_k"] == one["beta1_cycle_space_dimension"] == 0
    assert one["full_completion_count"] == 16
    odd = fixed["first_nonzero_d_shifted_cycle_witness"]
    assert odd["interior_d_mask"] == 1 and odd["canonical_base_mask"] == 432
    assert odd["observation_mask"] == 27 and odd["observed_one_mask"] == 1
    assert odd["observed_cycle_parities"] == odd["base_cycle_parities"] == [1]
    assert odd["relative_cycle_parities"] == [0]
    assert odd["completion_fiber_codimension_in_5"] == odd["incidence_rank_gf2"] == 3
    assert odd["observation_image_codimension_in_k"] == odd["beta1_cycle_space_dimension"] == 1
    assert odd["full_completion_masks"] == [1, 229, 293, 449]
    assert odd["full_completion_count"] == 4
