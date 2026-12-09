"""Check seam locality, actual record costs, and exact reconstruction."""
from training.fractal import round7_part_c as c
from training.fractal import round7_codec as codec


def test_splice_localizes_every_defect_even_for_extreme_rules():
    top = ((0,) * c.SIDE,) * c.SIDE
    bottom = (tuple(j % 2 for j in range(c.SIDE)),) * c.SIDE
    measured = c.measure_pair(top, bottom)
    expected_rows = [0] * (c.SIDE - 1)
    expected_rows[c.SEAM_ROW - 1] = c.SIDE - 1
    assert measured["D_rows"] == expected_rows
    assert measured["D_ones"] == c.SIDE - 1
    assert measured["single_rule_D_ones"] == 0
    assert measured["single_rule_bits"] == 65
    mixed = top[:c.SEAM_ROW] + bottom[c.SEAM_ROW:]
    record = codec.encode_plaquette(mixed)
    assert len(record) == measured["plaquette_bits"]
    assert codec.decode_plaquette(record, c.SIDE) == mixed


def test_seam_can_have_zero_defects_when_rules_share_column_differences():
    top = tuple(tuple(j % 2 for j in range(c.SIDE)) for i in range(c.SIDE))
    bottom = tuple(tuple((1 + i + j) % 2 for j in range(c.SIDE)) for i in range(c.SIDE))
    measured = c.measure_pair(top, bottom)
    assert measured["D_ones"] == 0
    assert measured["D_rows"] == [0] * (c.SIDE - 1)
    assert measured["plaquette_bits"] == measured["single_rule_bits"] == 65
    mixed = top[:c.SEAM_ROW] + bottom[c.SEAM_ROW:]
    assert codec.decode_plaquette(codec.encode_plaquette(mixed), c.SIDE) == mixed


def test_seeded_measurement_row_distribution_and_matched_costs():
    result = c.run_part_c()
    assert result == c.run_part_c()
    assert result["patterns"] == c.PATTERNS >= 16
    assert result["D_row_indices"] == list(range(1, c.SIDE))
    assert result["D_values"] == [p["D_ones"] for p in result["allocation"]]
    assert result["D_total"] == sum(result["D_values"]) > 0
    assert result["D_off_seam"] == 0
    assert result["D_on_seam"] == result["D_total"]
    assert result["seam_fraction"] == 1.0
    assert result["D_row_totals"] == [
        result["D_total"] if i == c.SEAM_ROW else 0 for i in result["D_row_indices"]
    ]
    assert result["mean_D"] == result["D_total"] / c.PATTERNS
    assert result["round_trip_exact"] == result["round_trip_candidates"] == c.PATTERNS
    assert result["single_rule_round_trip_exact"] == result["single_rule_round_trip_candidates"] == c.PATTERNS
    assert result["mean_single_rule_bits"] == 65
    assert result["mean_plaquette_bits"] > result["mean_single_rule_bits"]
    for measured, (top, bottom) in zip(result["allocation"], c.parity_pairs()):
        mixed = top[:c.SEAM_ROW] + bottom[c.SEAM_ROW:]
        mixed_record = codec.encode_plaquette(mixed)
        control_record = codec.encode_plaquette(top)
        assert len(mixed_record) == measured["plaquette_bits"]
        assert len(control_record) == measured["single_rule_bits"]
        assert codec.decode_plaquette(mixed_record, c.SIDE) == mixed
        assert codec.decode_plaquette(control_record, c.SIDE) == top
        # Direct four-cell differences, independently of the codec index map.
        assert measured["D_rows"] == [sum(
            mixed[i][j] ^ mixed[i - 1][j] ^ mixed[i][j - 1] ^ mixed[i - 1][j - 1]
            for j in range(1, c.SIDE)
        ) for i in range(1, c.SIDE)]
