"""Regression checks for S-W9b scoring and held-out stream isolation."""
import json
import math
import random

import pytest

import bench_persistence as persistence
import persistence_streams as streams


def test_peak_breach_cannot_hide_behind_recovery():
    drift = [0.] * 100
    drift[15] = drift[31] = math.nextafter(.015, math.inf)
    drift[-1] = .010
    gains = [.002] * 99 + [.001]
    gains[0], gains[1] = -.001, 0.
    metrics, gates = persistence.horizon(drift, gains)
    assert gates == {"cumulative_drift": False, "plasticity": True}
    assert metrics["peak_session"] == 16
    assert metrics["drift_breaches"] == [16, 32]
    assert metrics["max_drift_bpb"] > .015 and metrics["final_drift_bpb"] == .010
    assert metrics["positive_sessions"] == 98 and metrics["improving_fraction"] == .98


def test_session_100_plasticity_and_inclusive_drift_limit():
    gains = [.002] * 99 + [math.nextafter(.001, 0.)]
    metrics, gates = persistence.horizon([.015] * 100, gains)
    assert gates == {"cumulative_drift": True, "plasticity": False}
    assert metrics["session_25_gain_bpb"] == .002
    assert metrics["session_100_gain_bpb"] == gains[-1]


@pytest.mark.parametrize("drift", [[0.] * 99, [0.] * 99 + [float("nan")]])
def test_reject_incomplete_or_nonfinite_run(drift):
    with pytest.raises(ValueError):
        persistence.horizon(drift, [0.] * 100)


def test_exclude_unaligned_overlap_including_probe_boundary():
    raw = random.Random(7).randbytes(2049)
    assert streams.independent(raw, [raw[::-1]])
    for offset in (0, 1, 958, 960, 1023, 1024, 1921):
        assert not streams.independent(raw, [b"x" + raw[offset:offset+128]])


def test_manifest_pin_rejects_reordering():
    rows = [{"file": "a"}, {"file": "b"}]
    digest = streams.sha((json.dumps(rows, indent=2) + "\n").encode())
    streams.check_manifest(rows, digest)
    with pytest.raises(ValueError, match="manifest"):
        streams.check_manifest(rows[::-1], digest)
