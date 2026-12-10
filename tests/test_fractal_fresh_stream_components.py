"""Regression checks for the fresh-stream fixed-component measurement."""
from training.fractal import fresh_stream_components as experiment
from training.fractal import round11_matched_ablation as pinned


def test_pinned_seals_reproduce_both_boundary_matched_readings():
    stream, old, new, old_bytes, new_bytes = pinned.load_seals()
    old_records = tuple(r["record_bitstring"] for r in old["records"])
    new_records = tuple(r["record_bitstring"] for r in new["records"])
    assert experiment.build_fixed_records(stream, persistent_boundary=False) == old_records
    assert experiment.build_fixed_records(stream, persistent_boundary=True) == new_records
    result = experiment.measure_fixed(stream, original_records=old_records, improved_records=new_records)
    for key, context_on, context_off, seq_on, seq_off in (
        ("reading_1_original_boundary_matched", 2528, 3423, 2544, 3432),
        ("reading_2_improved_boundary_matched", 2460, 3349, 2472, 3360),
    ):
        arm = result[key]
        assert arm["status"] == "matched"
        assert arm["boundary_component_assertions_passed"] == 32
        assert arm["context_on"]["record_bits"] == context_on
        assert arm["context_off"]["record_bits"] == context_off
        assert arm["context_on"]["sequential"]["physical_bits"] == seq_on
        assert arm["context_off"]["sequential"]["physical_bits"] == seq_off
        assert arm["matched_indexed_gain_bits"] == context_off - context_on
        assert arm["matched_sequential_gain_bits"] == seq_off - seq_on
        assert arm["denominators"]["interior_symbols_visited_in_each_arm"] == 3600
        assert sum(r["gain_bits"] for r in arm["rows"]) == context_off - context_on
        assert all(r["boundary_component_identical"] for r in arm["rows"])
    assert bytes.fromhex(result["reading_1_original_boundary_matched"]["context_on"]["indexed"]["hex"]) == old_bytes
    assert bytes.fromhex(result["reading_2_improved_boundary_matched"]["context_on"]["sequential"]["hex"]) == new_bytes


def test_boundary_history_perturbation_rejects_identical_grids():
    receipt = experiment.negative_fixture()
    assert receipt["decoded_all_grids_identical"]
    assert receipt["target_modes_identical"]
    assert receipt["target_boundary_symbols_identical"]
    assert receipt["original_target_component"]["boundary_weights_before"] == [1, 1]
    assert receipt["perturbed_target_component"]["boundary_weights_before"] == [61, 1]
    assert receipt["component_assertion_failed"]
    assert "boundary_weights_before" in receipt["different_component_fields"]
    assert "boundary_interval" in receipt["different_component_fields"]
