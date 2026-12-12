"""End-to-end checks of the K24 evaluator and unscored pilot boundary."""
import math

import pytest
import torch

from training.experiments.k24 import ARMS, PROBE, SEEDS, TARGETS, order, stats, worker
from training.experiments.k24.__main__ import project


@pytest.fixture
def arms():
    def arm(c):
        scores = {}
        for key in stats.CELLS:
            n = {"A0": 0, "BA": 1940}.get(key, 2000)
            scores[key] = dict(n=TARGETS, bpb=4., top1=n/TARGETS,
                               hits=f"{(1 << n) - 1:08192x}", predictions="a"*64)
        return dict(scores=scores, pid=ARMS.index(c)+1, seed=3101, pilot=False, arm=c,
                    init="a"*64, panels="b"*64, tape="c"*64, fast_rng="d"*64, torch="cpu",
                    slow_rng="e"*64 if c != "S" else None, seam="f"*64, changed=.25,
                    bins=[dict(tick=i, loss=3., flips=1) for i in range(16,449,16)], flips=28,
                    meter=dict(swap_bytes=0, peak_bytes=10**8, cpu_s=30, wall_s=31),
                    state_bytes=161280 + (0 if c=="S" else 294912),
                    update_cpu_s=21, first64_cpu_s=3, train_ns=[100,50,10],
                    setup_ns=1, forward_ns=5)
    return {c: arm(c) for c in ARMS}


def test_cycled_order():
    assert len(SEEDS) == 16 and set(SEEDS) == set(range(3101, 3117))
    for i, seed in enumerate(SEEDS):
        assert sorted(order(seed)) == sorted("STMRH")
        assert "".join(c for c in order(seed) if c in "STH") == "STH THS HST HTS TSH SHT".split()[i%6]


def test_relearning_measures_speed_from_own_baseline(arms):
    t, r = (arms[c]["scores"] for c in "TR")
    t["BA"]["bpb"] = 3.8
    for i, k in enumerate(PROBE, 1):
        t[f"return{k}"]["bpb"] = 3.8 - .01*i
        r[f"return{k}"]["bpb"] = 4.0 - .01*i
    row = stats.pair(3101, arms, pilot=False)
    assert row["acquired"] == 2000 and row["lost"] == 60
    assert row["effects"]["return32_R"] == pytest.approx(.2)
    assert row["effects"]["recovery_R"] == pytest.approx(0)
    t["return8"]["bpb"] -= .04
    assert stats.pair(3101, arms, pilot=False)["effects"]["recovery_R"] == pytest.approx(.01)


def test_plasticity_and_retention_use_every_control(arms):
    for i, c in enumerate("SMRH", 1):
        arms[c]["scores"]["BB"]["bpb"] -= .1*i
        arms[c]["scores"]["BA"]["bpb"] += .2*i
    effects = stats.pair(3101, arms, pilot=False)["effects"]
    assert effects.keys() == stats.LINES.keys()
    for i, c in enumerate("SMRH", 1):
        assert effects[f"BB_bpb_{c}"] == pytest.approx(-.1*i)
        assert effects[f"BA_{c}"] == pytest.approx(.2*i)


@pytest.mark.parametrize("fault", ["tape", "init", "seam", "changed", "pid", "fast_rng", "slow_rng",
                                    "bins", "pilot", "probe", "top1", "trajectory", "swap"])
def test_reject_invalid_arm(arms, fault):
    h = arms["H"]
    if fault == "probe":
        del h["scores"]["return24"]
    elif fault == "top1":
        h["scores"]["return16"]["top1"] = .1234
    elif fault == "trajectory":
        h["bins"][0]["loss"] += 1.
    elif fault == "swap":
        h["meter"]["swap_bytes"] = 1
    else:
        h[fault] = dict(changed=.249, bins=[], pid=1, pilot=True).get(fault, "mismatch")
    with pytest.raises(ValueError):
        stats.pair(3101, arms, pilot=False)


def test_training_only_pilot_projection_and_refusal(arms):
    for a in arms.values():
        a["pilot"] = True
    row = stats.pair(3101, arms, pilot=True)
    assert "effects" not in row
    estimate = project(row, arms, 150, 175)
    assert estimate["eligible"] and estimate["projected_cpu_s"] == pytest.approx(2816.)
    assert estimate["arm_budget_s"]["R"] == pytest.approx(40.5)
    assert not project(row, arms, 200, 220)["eligible"]
    arms["M"]["first64_cpu_s"] = 9
    assert not project(row, arms, 150, 175)["eligible"]
    row["timing"]["T"]["B"] = 58
    assert "training B exceeds 1.15x" in project(row, arms, 150, 175)["blocked"]


def test_all_targets_including_cold_starts_without_label_input():
    class Next(torch.nn.Module):
        def forward(self, x):
            assert x.shape == (2, 512)
            return torch.nn.functional.one_hot((x+1)%256, 256).float()

    data = (torch.arange(513)%256).repeat(64, 1)
    data[:, 1] = 0
    p = worker.score(Next(), data)
    assert p["top1"] == 510/512
    assert p["bpb"] == pytest.approx((math.log(255 + math.e) - 510/512) / math.log(2))


def test_uninterrupted_rate_through_32_return_steps(monkeypatch):
    class Vote:
        model = None
        step_n = 0

        def step(self, loss, done):
            assert self.margin_scale == .75 and done == min(1., self.step_n / 416)
            self.step_n += 1

    monkeypatch.setattr(worker.train, "chunked_margin_gated_loss",
                        lambda *args: (torch.tensor(1.), .2, .75))
    v = Vote()
    for _ in range(448):
        worker.update(v, torch.zeros(2, 513))
    assert v.step_n == 448
