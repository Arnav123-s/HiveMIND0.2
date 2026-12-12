"""Synthetic receipts exercise S-W19's gates without starting a GPU worker."""
import copy
from pathlib import Path

import numpy as np
import pytest

from training.experiments import speed_w19_race as race

CANDIDATE = "f" * 40


def receipts(mode):
    rows = []
    for seed, order in ((0, "AB"), (1, "BA"), (2, "AB")):
        for arm in order:
            timing = mode == "timing"
            steps = 105 if timing else 2000
            row = dict(mode=mode, arm=arm, seed=seed, status="DONE", updates=steps, attempted=steps,
                       revision=race.BASE if arm == "A" else CANDIDATE,
                       flags=dict(deterministic=False, cudnn_deterministic=False, cublas=None,
                                  warn_only=False, cudnn_benchmark=False, fp32_matmul_precision="highest",
                                  fp16_probe=dict(overflow_probe_observed=23_040_000.)),
                       runtime=dict(gpu="Tesla T4", capability=[7, 5], gpu_uuid="same-gpu"),
                       initial_sha256=f"seed-{seed}", geometry=[12, 768, 512, 12],
                       binary_weights=84934656, loss_scale=256, device_stats=True, margin_gate=True,
                       tensor_cores=True, backend="eager" if arm == "A" else "triton_cuda",
                       nan_events=0, inf_events=0, overflow_events=0)
            if timing:
                # Arm medians are both 100. Median *paired* speedup is exactly 1.04.
                row.update(warmup=5, timed=100, fixture_sha256="fixture",
                           ms_per_step=([100, 104, 52] if arm == "A" else [150, 100, 50])[seed])
            else:
                row.update(held_bpb=2.01 if arm == "A" else 2.02, train_targets=12288000,
                           held_targets=131072, corpus_sha256="corpus", train_prefix_sha256="prefix",
                           held_sha256="held")
            rows.append(row)
    return rows


def test_speed_is_median_of_pairs_with_inclusive_threshold():
    trials = receipts("timing")
    result = race.paired(trials, "timing", CANDIDATE)
    assert result["median_paired_speedup"] == 1.04 and result["status"] == "PASS"
    trials[2]["ms_per_step"] += .01  # B ran first on seed 1
    assert race.paired(trials, "timing", CANDIDATE)["status"] == "FAIL"


def test_quality_compares_absolute_difference_of_live_means():
    rows = receipts("quality")
    assert race.paired(rows, "quality", CANDIDATE)["status"] == "PASS"
    rows[1]["held_bpb"] = 2.021
    assert race.paired(rows, "quality", CANDIDATE)["status"] == "FAIL"
    rows[1]["held_bpb"] = 1.95
    assert race.paired(rows, "quality", CANDIDATE)["status"] == "FAIL"
    rows[1]["held_bpb"] = 1.99
    assert race.paired(rows, "quality", CANDIDATE)["status"] == "PASS"


@pytest.mark.parametrize("key,value", [
    ("nan_events", 1), ("inf_events", 1), ("overflow_events", 1), ("updates", 1999),
    ("held_bpb", float("nan")), ("held_bpb", float("inf")), ("tensor_cores", False),
    ("initial_sha256", "other"), ("held_sha256", "other"), ("train_prefix_sha256", "other"),
    ("margin_gate", False), ("revision", race.BASE), ("backend", "eager"),
])
def test_no_invalid_quality_receipt_can_pass(key, value):
    rows = receipts("quality")
    rows[1][key] = value
    with pytest.raises(ValueError):
        race.paired(rows, "quality", CANDIDATE)


def test_invalid_timing_receipts_and_changed_order_are_rejected():
    for key, value in [("warmup", 4), ("timed", 99), ("ms_per_step", 0),
                       ("ms_per_step", float("inf")), ("overflow_events", 1)]:
        rows = receipts("timing")
        rows[0][key] = value
        with pytest.raises(ValueError):
            race.paired(rows, "timing", CANDIDATE)
    rows = receipts("timing")
    for wrong in (rows[:-1], rows[::-1], rows[:4]+rows[:2]):
        with pytest.raises(ValueError):
            race.paired(wrong, "timing", CANDIDATE)
    rows[-1]["runtime"]["gpu_uuid"] = "other"
    with pytest.raises(ValueError):
        race.paired(rows, "timing", CANDIDATE)


def test_parity_rejects_transient_differences_including_draws(tmp_path):
    state = tmp_path / "state.npz"
    np.savez(state, evidence=[0], packed_bits=np.array([0], dtype=np.uint8), rng=[1])
    a = dict(initial_sha256="same", flips=1, checkpoints=[
        {k: "ok" for k in race.FIELDS} for _ in range(201)])
    assert race.compare(a, a, state, state)["status"] == "PASS"
    for field in race.FIELDS:
        b = copy.deepcopy(a)
        b["checkpoints"][37][field] = "different"
        result = race.compare(a, b, state, state)
        assert result["status"] == "FAIL" and result["mismatches"][field] == [37]


def test_no_stage_can_skip_a_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(race, "git", lambda *args: CANDIDATE.encode())
    run = race.Race(CANDIDATE, tmp_path / "run")
    monkeypatch.setattr(run, "worker", lambda *a: pytest.fail("Worker must not start"))
    with pytest.raises(RuntimeError):
        run.pairs("timing")
    run.finish_stage("parity", {"status": "PASS"})
    with pytest.raises(RuntimeError):
        run.pairs("quality", Path("unused"))
    with pytest.raises(RuntimeError, match="DROP"):
        run.finish_stage("timing", {"status": "FAIL"})
    assert run.summary["decision"] == "DROP"
    with pytest.raises(RuntimeError):
        run.pairs("quality", Path("unused"))
