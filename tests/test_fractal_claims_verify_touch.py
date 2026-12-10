"""Verification of exact flip incidences and qualified raw-table worst case."""

from training.fractal.claims_verify_touch import check_touch


def test_single_cell_touch_counts_and_codec_agreement():
    result = check_touch()
    assert result["passed"], result
    assert result["mismatch_count"] == 0
    assert [row["L"] for row in result["touch"]] == [4, 8, 16]
    for row in result["touch"]:
        L = row["L"]
        assert row["cells_checked"] == row["existing_codec_cells_checked"] == L * L
        assert (row["maximum_interior"], row["maximum_boundary"],
                row["maximum_total"]) == (4, 3, 4)
        assert row["maximizing_cells"]["boundary"] == [[0, 0]]
        assert len(row["maximizing_cells"]["interior"]) == (L - 2) ** 2
        assert len(row["maximizing_cells"]["total"]) == (L - 1) ** 2
        assert sum(item["cells"] for item in row["histogram"]) == L * L
        for item in row["per_cell"]:
            i, j = item["cell"]
            n_rows = 1 + (i < L - 1)
            n_cols = 1 + (j < L - 1)
            assert item["total"] == n_rows * n_cols
            assert item["interior"] == (n_rows - (i == 0)) * (n_cols - (j == 0))
            assert item["boundary"] == item["total"] - item["interior"]


def test_raw_cell_query_worst_case_and_prefix_certification():
    result = check_touch()
    assert [row["L"] for row in result["raw"]] == [4, 8, 16]
    for row in result["raw"]:
        L = row["L"]
        assert row["mismatch_count"] == 0, row["mismatches"]
        assert row["placements_checked"] == row["learner_replays"] == L * L
        assert row["gauge_assignments_checked"] == 4 * L * L
        assert row["compatible_placements"] == 2 * L - 1
        assert row["incompatible_placements"] == (L - 1) ** 2
        assert row["query_prefix_pairs_checked"] == L * L
        assert row["ambiguous_proper_prefix_pairs"] == L * L - 1
        assert row["maximum_other_cross_cell_reads"] == 2 * (L - 1)
        assert row["full_row_column_union_including_known_candidate"] == 2 * L - 1
        witness = row["worst_case_witness"]
        assert witness["compatible"] is False
        assert witness["consistent_gauge_assignments"] == []
        assert witness["queries"] == row["maximum_other_cross_cell_reads"]
        assert witness["query_positions"] == (
            [[0, j] for j in range(1, L)] + [[i, 0] for i in range(1, L)])
