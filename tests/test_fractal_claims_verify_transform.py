"""Claims verification checks 1 and 2; no floating-point tolerance."""
from itertools import product

import pytest

from training.fractal import claims_verify_transform as cv


def test_plaquette_coordinates_and_zero_padding():
    x = ((1, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0))
    assert cv.plaquette_transform(x) == (
        (1, 1, 0, 0), (1, 1, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0),
    )
    expected_square = ((1, 0, 1, 0), (0, 0, 0, 0), (1, 0, 1, 0), (0, 0, 0, 0))
    assert cv.span_two_field(x) == cv.plaquette_transform(cv.plaquette_transform(x)) == expected_square
    assert cv.plaquette_transform(x, span=2) == expected_square
    assert cv.plaquette_transform(x, span=4) == x
    # A bottom-right basis vector cannot wrap around.
    y = ((0, 0), (0, 1))
    assert cv.plaquette_transform(y) == y
    for invalid in ((), ((1, 0),), ((2,),)):
        with pytest.raises(ValueError):
            cv.plaquette_transform(invalid)
    with pytest.raises(ValueError):
        cv.plaquette_transform(y, span=0)


def test_order_basis_counts_and_witnesses():
    result = cv.check_order()
    assert result["passed"] and result["mismatch_count"] == 0
    assert result["total_basis_vectors"] == sum(l * l for l in range(2, 17))
    assert set(result["by_L"]) == {str(l) for l in range(2, 17)}
    for l in range(2, 17):
        row = result["by_L"][str(l)]
        target = 1 << (l - 1).bit_length()
        assert row["target_order"] == row["observed_order"] == target
        assert [p["power"] for p in row["tested_powers"]] == [1 << k for k in range(target.bit_length())]
        for power in row["tested_powers"]:
            k = power["power"]
            assert power["nonidentity_basis_count"] == max(0, l * l - k * k)
            assert power["is_identity"] == (k == target)
            assert power["unexpected_nonidentity_witnesses"] == []
            if k < target:
                assert power["first_nonidentity_witness"] == {
                    "input_ones": [[0, 0]], "output_ones": [[0, 0], [0, k], [k, 0], [k, k]],
                }
            else:
                assert power["first_nonidentity_witness"] is None
    assert result["by_L"]["16"]["repo_crosscheck"] == {
        "basis_vectors_checked": 256, "mismatch_count": 0, "mismatches": [],
    }



def test_convention_discriminator_both_index_conventions():
    result = cv.check_convention_discriminator()
    assert result["L"] == 4 and result["P_applications"] == 16
    zero = result["zero_based"]
    assert zero["input_rows"] == ["0000", "0100", "0000", "0000"]
    assert zero["invalid_candidate_terms"] == [[3, 4], [4, 3]]
    assert not zero["candidate_is_defined"] and zero["candidate_rows"] is None
    one = result["one_based"]
    assert one["input_rows"] == ["1000", "0000", "0000", "0000"]
    assert one["candidate_rows"] == ["1000", "0000", "0001", "0010"]
    assert one["candidate_is_defined"] and one["invalid_candidate_terms"] == []
    for power in ("4", "8"):
        assert zero["powers"][power] == {
            "output_rows": zero["input_rows"],
            "output_ones_zero_based": [[1, 1]],
            "output_ones_in_stated_indexing": [[1, 1]],
            "equals_input": True,
            "equals_candidate": None,
            "candidate_differing_cells_zero_based": None,
        }
        assert one["powers"][power] == {
            "output_rows": one["input_rows"],
            "output_ones_zero_based": [[0, 0]],
            "output_ones_in_stated_indexing": [[1, 1]],
            "equals_input": True,
            "equals_candidate": False,
            "candidate_differing_cells_zero_based": [[2, 3], [3, 2]],
        }
    assert cv.check_order()["convention_discriminator"] == result

def test_exhaustive_small_arrays_agree_with_basis_claim():
    # An independent exhaustive oracle on every full 2x2 and 3x3 array.
    for side in (2, 3):
        target = 1 << (side - 1).bit_length()
        witnesses = 0
        for bits in product((0, 1), repeat=side * side):
            x = tuple(bits[i:i + side] for i in range(0, side * side, side))
            field = x
            for step in range(1, target + 1):
                field = cv.plaquette_transform(field)
                if step == target // 2 and field != x:
                    witnesses += 1
            assert field == x
        assert witnesses > 0


def test_squared_basis_and_random_arrays_and_boundary_alternative():
    result = cv.check_squared()
    assert result["passed"] and result["mismatch_count"] == 0
    assert result == cv.check_squared()
    assert result["total_basis_vectors"] == 4**2 + 8**2 + 16**2
    assert result["total_random_arrays"] == 3 * cv.RANDOM_ARRAYS_PER_SIDE
    for l in (4, 8, 16):
        row = result["by_L"][str(l)]
        assert row["basis_mismatch_count"] == row["random_mismatch_count"] == 0
        assert row["basis_mismatches"] == row["random_mismatches"] == []
        alternate = row["alternative_mixed_boundary"]
        assert alternate["basis_disagreements"] > 0
        assert alternate["random_disagreements"] > 0
        assert len(alternate["basis_disagreement_records"]) == alternate["basis_disagreements"]
        assert len(alternate["random_disagreement_records"]) == alternate["random_disagreements"]
        assert alternate["first_disagreement"]["differing_cells"]
        assert alternate["first_disagreement"] == alternate["basis_disagreement_records"][0]
