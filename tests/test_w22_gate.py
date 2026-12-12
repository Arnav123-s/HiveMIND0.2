"""Exercise the Colab verdict on CPU without downloading a corpus or model."""
import pytest

from training.experiments import w22_gate as gate


CANDIDATE = "a" * 40


@pytest.fixture
def trials():
    rows = []
    for seed, arm in gate.PLAN:
        base = arm == "s_w3"
        rows.append(dict(
            arm=arm, seed=seed, trainer_commit=gate.BASE if base else CANDIDATE, status="DONE",
            planned_steps=2000, attempted_steps=2000, completed_updates=2000,
            params=85_169_664, loss_scale=256, train_targets=12_288_000, held_targets=131_072,
            initial_state_sha256=f"{seed:064x}", corpus_sha256=gate.CORPUS_SHA,
            train_prefix_sha256=gate.TRAIN_SHA, held_sha256=gate.HELD_SHA,
            runtime=dict(gpu="Tesla T4", capability=[7, 5], gpu_uuid="GPU-123",
                         driver="580", torch="2.15", cuda="12.9", deterministic=True),
            ms_per_step=675.0 if base else 500.0, held_bpb=2.1 if base else 2.105,
            nan_events=0, overflow_events=0, events=[], flips=32,
            peak_train_allocated_bytes=4096, peak_train_reserved_bytes=8192))
    return rows


def judge(rows):
    return gate.summarize(rows, CANDIDATE, local_pass=True)


def test_alternating_protocol_inclusive_lines_and_better_quality(trials):
    assert gate.PLAN == ((0, "s_w3"), (0, "s_w22"), (1, "s_w22"), (1, "s_w3"),
                         (2, "s_w3"), (2, "s_w22"))
    out = judge(trials)
    assert (out["decision"], out["speedup"], out["delta_bpb"]) == ("PASS", 1.35, .005)
    assert len(out["pairs"]) == 3 and out["pairs"][1]["delta_flips"] == 0
    trials[1]["held_bpb"] = 2.0
    assert judge(trials)["decision"] == "PASS"
    # A large first-pair win must not hide a slower overall ratio of means.
    trials[1]["ms_per_step"], trials[2]["ms_per_step"] = 100, 901
    out = judge(trials)
    assert out["decision"] == "FAIL" and out["speedup"] == 2025 / 1501


def test_preflight_order_and_completeness(trials):
    assert gate.summarize(trials, CANDIDATE, local_pass=False)["decision"] == "FAIL"
    assert judge(trials[:-1])["decision"] == "PENDING"
    assert judge(trials + trials[:1])["decision"] == "FAIL"
    assert judge(trials[::-1])["decision"] == "FAIL"
    trials[2] = trials[1]
    assert judge(trials)["decision"] == "FAIL"


@pytest.mark.parametrize("field,value", [
    ("ms_per_step", float("nan")), ("held_bpb", float("inf")), ("held_bpb", 2.105001),
    ("nan_events", 1), ("overflow_events", 1), ("events", [{}]), ("completed_updates", 1999),
    ("flips", None), ("peak_train_allocated_bytes", 9000), ("status", "NONFINITE"),
    ("trainer_commit", gate.BASE), ("initial_state_sha256", "b" * 64),
    ("corpus_sha256", ""), ("held_sha256", "c" * 64), ("train_prefix_sha256", "d" * 64),
])
def test_fail_closed(trials, field, value):
    trials[1][field] = value
    assert judge(trials)["decision"] == "FAIL"


@pytest.mark.parametrize("field,value", [
    ("gpu_uuid", "GPU-456"), ("driver", "555"), ("deterministic", False), ("gpu", "Tesla P100"),
])
def test_runtime_cannot_change(trials, field, value):
    trials[1]["runtime"][field] = value
    assert judge(trials[:2])["decision"] == "FAIL"
