"""Independently recompute the block-count rank claim and its counterexamples."""

from fractions import Fraction
from itertools import product

import pytest

from training.fractal import claims_verify_rank as audit
from training.fractal.round2_sieve import direct_count


def _reference_rank(matrix):
    """Independent rational RREF, with exact division (not cross-multiplication)."""
    rows = [[Fraction(x) for x in row] for row in matrix]
    pivots = 0
    for col in range(len(rows[0]) if rows else 0):
        for i in range(pivots, len(rows)):
            if rows[i][col]:
                break
        else:
            continue
        rows[pivots], rows[i] = rows[i], rows[pivots]
        pivot = rows[pivots][col]
        rows[pivots] = [x / pivot for x in rows[pivots]]
        for i in range(pivots + 1, len(rows)):
            factor = rows[i][col]
            if factor:
                rows[i] = [x - factor * y for x, y in zip(rows[i], rows[pivots])]
        pivots += 1
        if pivots == len(rows):
            break
    return pivots


def _reference_counts(grid, p, q):
    """Assign each cell to one block by integer division, independent of slicing."""
    size = len(grid)
    out = [[0] * ((size + q - 1) // q) for _ in range((size + p - 1) // p)]
    for i, row in enumerate(grid):
        for j, bit in enumerate(row):
            out[i // p][j // q] += bit
    return out


@pytest.fixture(scope="module")
def measured():
    return audit.check_rank()


def test_exact_rank_against_every_small_matrix():
    for values in product((-1, 0, 1), repeat=6):
        matrix = [values[:3], values[3:]]
        assert audit.exact_rank(matrix) == _reference_rank(matrix)
    # Integer count rank is not parity of the counts.
    assert audit.exact_rank([[2, 0], [0, 4]]) == 2
    assert audit.exact_rank([[0, 1], [0, 3], [0, 0]]) == 1
    assert audit.exact_rank([[2, 2], [3, 3]]) == 1
    assert audit.exact_rank([]) == 0
    with pytest.raises(ValueError):
        audit.exact_rank([[1, 2], [1]])


def test_block_counts_align_with_repository_and_edge_variant():
    grid = tuple(tuple(int(i == j) for j in range(8)) for i in range(8))
    for side in (1, 2, 4, 8):
        assert audit.block_counts(grid, side, side) == tuple(
            tuple(direct_count(grid, r, c, side) for c in range(0, 8, side))
            for r in range(0, 8, side)
        )
    assert audit.block_counts(grid, 2, 4) == ((2, 0), (2, 0), (0, 2), (0, 2))
    assert audit.block_counts(grid, 3, 5, clipped=True) == ((3, 0), (2, 1), (0, 2))
    with pytest.raises(ValueError):
        audit.block_counts(grid, 3, 5)


def test_audit_covers_every_pair_and_records_every_mismatch(measured):
    assert measured["status"] == "PASS"  # clarified substantive defect bound
    assert measured["block_size_label_status"] == "FAIL"  # earlier diagnostic
    for item in measured["by_size"]:
        size = item["L"]
        assert item["structured_samples"] == 16
        assert item["random_samples"] == 64
        samples = {
            sample["id"]: [[int(bit) for bit in row] for row in sample["rows"]]
            for sample in item["samples"]
        }
        assert len(samples) == 80
        actual_pairs = set()
        for section_name in ("equal_tilings", "edge_clipped_extra_tilings"):
            section = item[section_name]
            expected_failures = []
            for pair in section["by_p_q"]:
                p, q = pair["p"], pair["q"]
                assert (p, q) not in actual_pairs
                actual_pairs.add((p, q))
                assert ((size % p == size % q == 0) ==
                        (section_name == "equal_tilings"))
                ranks = []
                pair_failures = 0
                for sample_id, grid in samples.items():
                    counts = _reference_counts(grid, p, q)
                    rank = _reference_rank(counts)
                    ranks.append(rank)
                    assert sum(map(sum, counts)) == sum(map(sum, grid))
                    if rank > 2 + min(p, q):
                        pair_failures += 1
                        expected_failures.append({
                            "sample_id": sample_id, "p": p, "q": q,
                            "block_height": p, "block_width": q,
                            "matrix_shape": [len(counts), len(counts[0])],
                            "bound": 2 + min(p, q), "rank": rank,
                            "count_matrix": counts,
                        })
                assert pair["ranks_in_sample_order"] == ranks
                assert pair["max_rank"] == max(ranks)
                assert pair["max_rank_sample_id"] == list(samples)[ranks.index(max(ranks))]
                assert pair["mismatch_count"] == pair_failures
                assert pair["cases_checked"] == len(samples)
            assert section["mismatches"] == expected_failures
            assert section["mismatch_count"] == len(expected_failures)
            assert section["cases_checked"] == len(samples) * section["partition_shapes"]
            assert section["status"] == ("FAIL" if expected_failures else "PASS")
        assert actual_pairs == set(product(range(1, size + 1), repeat=2))

        # Alternative p,q count block rows,columns rather than block sizes.
        primary = {(r["p"], r["q"]): r for r in item["equal_tilings"]["by_p_q"]}
        alternative = item["block_grid_shape_labels"]
        assert alternative["mismatch_count"] == 0
        for pair in alternative["by_p_q"]:
            p, q = pair["p"], pair["q"]
            assert [p, q] == pair["matrix_shape"]
            assert pair["bound"] == 2 + min(p, q)
            assert pair["ranks_in_sample_order"] == (
                primary[(size // p, size // q)]["ranks_in_sample_order"]
            )
            assert pair["max_rank"] <= min(p, q)


def test_fixed_failure_totals_and_identity_witness(measured):
    for item, equal_failures, clipped_failures in zip(measured["by_size"],
                                                       (207, 414),
                                                       (0, 483)):
        size = item["L"]
        equal = item["equal_tilings"]
        assert equal["mismatch_count"] == equal_failures
        assert item["edge_clipped_extra_tilings"]["mismatch_count"] == clipped_failures
        witness = next(row for row in equal["mismatches"]
                       if row["p"] == row["q"] == 1 and row["sample_id"] == "identity")
        assert witness["rank"] == size
        assert witness["bound"] == 3
        assert witness["count_matrix"] == [
            [int(i == j) for j in range(size)] for i in range(size)
        ]


def test_substantive_defect_bound_on_every_partition(measured):
    for item, expected in zip(measured["by_size"], [(70, 22, 4625),
                                                  (385, 101, 18560)]):
        size = item["L"]
        source_samples = item["samples"]
        k_values = []
        for sample in source_samples:
            grid = [list(map(int, row)) for row in sample["rows"]]
            # Independently sum each 2x2 block modulo two, excluding boundary.
            positions = [[i + 1, j + 1] for i in range(size - 1) for j in range(size - 1)
                         if sum(grid[r][c] for r in (i, i + 1)
                                for c in (j, j + 1)) % 2]
            assert sample["defect_positions"] == positions
            assert sample["k"] == len(positions)
            k_values.append(len(positions))

        prior = {
            (pair["p"], pair["q"]): pair
            for section in ("equal_tilings", "edge_clipped_extra_tilings")
            for pair in item[section]["by_p_q"]
        }
        defect = item["defect_rank_bound"]
        assert defect["status"] == "PASS"
        assert defect["mismatch_count"] == 0
        assert defect["mismatches"] == []
        assert defect["vacuous_bound_mismatch_count"] == 0
        assert defect["block_size_pairs"] == size ** 2
        assert defect["cases_checked"] == 80 * size ** 2
        assert (defect["substantive_cases"], defect["substantive_tight_cases"],
                defect["tight_cases"]) == expected
        group_rows = {}
        for pair in defect["by_block_size"]:
            h, w = pair["block_height"], pair["block_width"]
            p, q = pair["p"], pair["q"]
            assert pair["edge_clipped"] == bool(size % h or size % w)
            assert (p, q) == ((size + h - 1) // h, (size + w - 1) // w)
            # These ranks were independently recomputed by the preceding test.
            ranks = prior[(h, w)]["ranks_in_sample_order"]
            bounds = [min(p, q, k + 2) for k in k_values]
            assert pair["k_in_sample_order"] == k_values
            assert pair["ranks_in_sample_order"] == ranks
            assert pair["bounds_in_sample_order"] == bounds
            assert all(r <= b for r, b in zip(ranks, bounds))
            assert pair["max_rank"] == max(ranks)
            assert (pair["min_bound"], pair["max_bound"]) == (min(bounds), max(bounds))
            assert pair["substantive_cases"] == sum(k + 2 < min(p, q) for k in k_values)
            assert pair["tight_cases"] == sum(r == b for r, b in zip(ranks, bounds))
            assert pair["substantive_tight_cases"] == sum(
                (r == b and k + 2 < min(p, q)) for r, b, k in zip(ranks, bounds, k_values)
            )
            group_rows.setdefault((p, q), []).append(pair)

        assert len(group_rows) == defect["matrix_shapes"]
        assert sum(len(group) for group in group_rows.values()) == size ** 2
        for group in defect["by_p_q"]:
            p, q = group["p"], group["q"]
            rows = group_rows[(p, q)]
            assert sorted(group["block_size_pairs"]) == sorted(
                [pair["block_height"], pair["block_width"]] for pair in rows
            )
            assert group["max_rank"] == max(pair["max_rank"] for pair in rows)
            assert group["min_bound"] == min(pair["min_bound"] for pair in rows)
            assert group["max_bound"] == max(pair["max_bound"] for pair in rows)
            for key in ("cases_checked", "tight_cases", "substantive_cases",
                        "substantive_tight_cases", "mismatch_count"):
                assert group[key] == sum(row[key] for row in rows)


def test_one_defect_rank_three_tight_example(measured):
    example = measured["tight_example_L3"]
    assert example["rows"] == ["010", "101", "011"]
    assert example["count_matrix"] == [[0, 1, 0], [1, 0, 1], [0, 1, 1]]
    assert example["defect_positions"] == [[2, 2]]
    assert example["k"] == 1
    assert example["rank"] == _reference_rank(example["count_matrix"]) == 3
    assert example["determinant"] == -1
    assert example["rank"] == example["bound"] == 3
    assert example["tight"] and example["attains_k_plus_2"]
