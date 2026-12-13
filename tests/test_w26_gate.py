"""Offline checks for the paired S-W26 Colab verdict."""
from copy import deepcopy

import pytest

from training.experiments import w26_gate as gate


CANDIDATE = "a" * 40
A, B = "s_w22", "s_w26"


def receipt(arm, seed, mode):
    n = 2000 if mode == "race" else 200
    row = dict(
        arm=arm, seed=seed, mode=mode, trainer_commit=gate.BASE if arm == A else CANDIDATE,
        planned_steps=n, attempted_steps=n, completed_updates=n, params=85_169_664,
        status="DONE", events=[], nan_events=0, overflow_events=0, flips=200,
        initial_state_sha256=f"{seed:064x}", v3_enabled=arm == B,
        runtime=dict(gpu="Tesla T4", capability=[7, 5], gpu_uuid="GPU-test", driver="580",
                     torch="2.14", cuda="13.0", triton="3.8.0", deterministic=True,
                     cudnn_deterministic=True, cublas=":4096:8", matmul_precision="highest"))
    row["fill_uninitialized_memory"] = arm == A
    if arm == B:
        row["prepared"] = n * 48
    if mode == "reference":
        row["loss_scale"] = 1.
    else:
        row.update(loss_scale=256., fused_votes=n * 48, fused_casts=n * 576,
                   fp16_probe=dict(output_dtype="torch.float32", allow_fp16_accumulation=False,
                                   allow_fp16_reduced_precision_reduction=False,
                                   overflow_probe_expected=23_040_000, overflow_probe_observed=23_040_000))
    if mode == "race":
        row.update(corpus_sha256=gate.CORPUS_SHA, train_prefix_sha256=gate.TRAIN_SHA,
                   held_sha256=gate.HELD_SHA, train_targets=12_288_000, held_targets=131_072,
                   ms_per_step=500 if arm == A else 400, train_wall_s=1000 if arm == A else 800,
                   held_bpb=2.1 if arm == A else 2.105, peak_train_allocated_bytes=1000 if arm == A else 1150,
                   peak_train_reserved_bytes=2000 if arm == A else 2300)
    else:
        states = [dict(packed_sha256=f"{i:064x}", evidence_sha256="b" * 64, flips=i,
                       governor_sha256="c" * 64, rng_sha256="d" * 64) for i in range(201)]
        for state in states[1:]:
            state["loss"] = 1.0
        if mode == "reference":
            states[-1]["packed_sha256"] = gate.TARGET
        row.update(fixture=gate.FIXTURE, checkpoints=states, final=deepcopy(states[-1]))
    return row


@pytest.fixture
def diagnostics():
    return receipt(A, 0, "reference"), receipt(A, 0, "parity"), receipt(B, 0, "parity")


@pytest.fixture
def parity(diagnostics):
    return gate.check_parity(*diagnostics, CANDIDATE)


@pytest.fixture
def rows():
    return [receipt(arm, seed, "race") for seed, arm in gate.PLAN]


def judge(rows, parity):
    return gate.summarize(rows, CANDIDATE, local_pass=True, parity=parity)


def test_protocol_and_inclusive_lines(rows, parity):
    assert gate.BASE == "a985689adcc4342e6afb7778a216e353005c42d5"
    assert gate.PLAN == ((0, A), (0, B), (1, B), (1, A), (2, A), (2, B))
    assert parity["matched"] and parity["matched_checkpoints"] == 201
    out = judge(rows, parity)
    assert (out["decision"], out["speedup"], out["delta_bpb"]) == ("PASS", 1.25, .005)
    assert out["pairs"] == [dict(seed=i, speedup=1.25, delta_bpb=.005, delta_flips=0,
                                 reserved_ratio=1.15, allocated_ratio=1.15) for i in range(3)]


@pytest.mark.parametrize("change,issue", [
    (dict(ms_per_step=400.001, train_wall_s=800.002), "speedup"),
    (dict(held_bpb=2.105001), "bpb"),
    (dict(peak_train_allocated_bytes=1151), "allocated"),
    (dict(peak_train_reserved_bytes=2301), "reserved"),
])
def test_a_good_average_cannot_rescue_seed_one(rows, parity, change, issue):
    rows[1].update(ms_per_step=300, train_wall_s=600, held_bpb=2.0,
                   peak_train_allocated_bytes=900, peak_train_reserved_bytes=1900)
    rows[2].update(change)  # BA pair
    out = judge(rows, parity)
    assert out["speedup"] > 1.25 and out["delta_bpb"] < .005
    assert out["decision"] == "FAIL" and len(out["issues"]) == 1
    assert "seed 1" in out["issues"][0] and issue in out["issues"][0]


def test_race_requires_local_and_gpu_parity_exact_order_and_complete_pairs(rows, parity):
    assert gate.summarize(rows, CANDIDATE, local_pass=False, parity=parity)["decision"] == "FAIL"
    assert judge(rows, None)["decision"] == "FAIL"
    assert judge(rows, dict(parity, matched_checkpoints=200))["decision"] == "FAIL"
    assert judge(rows, dict(parity, candidate_commit="e" * 40))["decision"] == "FAIL"
    assert all(judge(rows[:n], parity)["decision"] == "PENDING" for n in range(6))
    assert judge(rows + rows[:1], parity)["decision"] == "FAIL"
    assert judge(rows[::-1], parity)["decision"] == "FAIL"
    rows[2] = rows[1]
    assert judge(rows, parity)["decision"] == "FAIL"


@pytest.mark.parametrize("field,value", [
    ("nan_events", 1), ("overflow_events", 1), ("events", [{}]), ("status", "NONFINITE"),
    ("ms_per_step", float("nan")), ("train_wall_s", 799), ("held_bpb", float("inf")),
    ("peak_train_allocated_bytes", None), ("peak_train_reserved_bytes", 100), ("flips", True),
    ("v3_enabled", False), ("fp16_probe", {}), ("loss_scale", 1.), ("fused_casts", 0),
    ("fused_votes", 95_999), ("completed_updates", 1999), ("trainer_commit", gate.BASE),
    ("held_sha256", "bad"), ("initial_state_sha256", "f" * 64),
])
def test_invalid_prefix_is_fatal(rows, parity, field, value):
    rows[1][field] = value
    assert judge(rows[:2], parity)["decision"] == "FAIL"


def test_no_runtime_change_or_fp16_accumulation(rows, parity):
    rows[0]["runtime"]["gpu_uuid"] = "GPU-other"
    assert judge(rows, parity)["decision"] == "FAIL"
    rows[0]["runtime"] = parity["runtime"]
    rows[0]["fp16_probe"]["allow_fp16_accumulation"] = True
    assert judge(rows, parity)["decision"] == "FAIL"


@pytest.mark.parametrize("field,value", [
    ("evidence_sha256", "0" * 64), ("packed_sha256", "0" * 64), ("rng_sha256", "0" * 64),
    ("governor_sha256", "0" * 64), ("flips", 42), ("loss", 1.0000000001),
])
def test_transient_parity_mismatch_is_fatal(diagnostics, field, value):
    diagnostics[2]["checkpoints"][103][field] = value
    out = gate.check_parity(*diagnostics, CANDIDATE)
    assert not out["matched"] and out["first_difference"] == 103


def test_cannot_match_by_omitting_evidence_or_changing_reference(diagnostics):
    ref, a, b = diagnostics
    assert not gate.check_parity(dict(ref, fused_votes=9600), a, b, CANDIDATE)["matched"]
    ref["checkpoints"][-1]["packed_sha256"] = ref["final"]["packed_sha256"] = "a" * 64
    assert not gate.check_parity(ref, a, b, CANDIDATE)["matched"]
    ref = receipt(A, 0, "reference")
    for arm in (a, b):
        del arm["checkpoints"][0]["evidence_sha256"]
    assert not gate.check_parity(ref, a, b, CANDIDATE)["matched"]
