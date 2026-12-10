"""Verification-harness regressions on pre-existing pinned wires only."""

import json

from training.fractal import fresh_stream_indexed as fresh
from training.fractal import round2_sieve, round7_part_b, round9, round11


def test_frozen_generator_and_menus_match_pinned_fixture():
    stream = fresh.fresh_stream(round2_sieve.STREAM_SEED, round7_part_b.WALK_SEED)
    assert stream == round9.streams()["S1"]
    assert tuple(fresh.fresh_menus(stream)) == tuple(round11.menus(stream))


def test_indexed_receipt_on_known_pinned_bytes():
    stream = round9.streams()["S1"]
    r11 = json.loads((round11.REPORT_DIR / "fractal_round11.json").read_text())
    recheck = json.loads((round11.REPORT_DIR / "fractal_round11_boundary_recheck.json").read_text())
    original = fresh._receipt(r11["results"]["combined"]["full"], stream,
                              persistent_boundary=False)
    improved = fresh._receipt(recheck["full"], stream, persistent_boundary=True)
    assert (original["indexed_bits"], improved["indexed_bits"]) == (2528, 2460)
    # Physical indexed envelopes, NOT B1 standalone logs.
    assert (original["physical_bits"], improved["physical_bits"]) == (2784, 2720)
    for receipt in (original, improved):
        assert receipt["perfect"] and not receipt["overflow"]
        assert receipt["exact_grids"] == 32
        assert receipt["scales_retained"] == receipt["actual_complete_scales"] == 160
        assert receipt["counting_history"]["interior_visits"] == 3600
        assert receipt["counting_history"]["boundary_difference_visits"] == 480
        assert len(receipt["counting_history"]["rows"]) == 16
    baseline_budget = fresh._receipt(r11["results"]["baseline"]["budget"], stream,
                                    persistent_boundary=False)
    assert baseline_budget["scales_retained"] == 156
    assert not baseline_budget["perfect"] and not baseline_budget["overflow"]
    assert baseline_budget["drops"]
