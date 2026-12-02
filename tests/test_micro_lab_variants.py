"""Focused BiVote battery checks, without long experiment cells."""
import hashlib
import random

import pytest
import torch

from training.experiments import micro_lab as lab


class OneLayer(torch.nn.Module):
    def __init__(self, width=64, rows=2):
        super().__init__()
        self.linear = lab.QLinear(width, rows)

    def qlinears(self):
        return [self.linear]


def test_staggered_init_and_reset():
    model = OneLayer(256)
    tr = lab.BiVote(model, stagger=True)
    c = tr.evid[0]
    phase = tr._phase_coords(0, c.shape, 64)
    assert phase.min() >= -32 and phase.max() < 64
    assert torch.equal(c, torch.where(tr.state[0] == 1, -phase, phase))
    assert not torch.equal(tr._hash(0, c.shape), tr._hash(0, c.shape, salt=0x9E3779B9))
    assert c.unique().numel() > 50
    other = lab.BiVote(model, stagger=True, seed=123)
    assert torch.equal(c, other.evid[0])
    up = torch.ones_like(c, dtype=torch.bool)
    reset = tr._reset(0, c, up, ~up, 64)
    assert reset.min() > -64 and reset.max() <= 32
    assert reset.unique().numel() > 50
    assert not tr.thresholds


def test_servo_direction_and_state_size():
    tr = lab.BiVote(OneLayer(), servo=True)
    t = tr.thresholds[0]
    assert t.dtype == torch.float32 and t.numel() == 2
    ema = tr.flip_ema[0]
    assert ema.dtype == torch.float32 and ema.numel() == 2
    torch.testing.assert_close(ema, torch.full_like(ema, 0.015))
    tr.step_n = 1
    fraction = torch.tensor([[0.0], [0.1]])
    expected_ema = 0.9 * 0.015 + 0.1 * fraction
    expected = 64 * ((expected_ema + 1/64) / (0.015 + 1/64)) ** 0.05
    tr._servo_update(0, fraction)
    torch.testing.assert_close(t, expected)
    torch.testing.assert_close(ema, expected_ema)
    assert t[0] < 64 < t[1]


def test_kawasaki_strict_condition_and_density():
    model = OneLayer(4, 4)
    tr = lab.BiVote(model, tau=50, gamma=1, eta0=0, eta_min=0, kawasaki=True)
    tr.state[0] = torch.tensor([[0., 1., 0., 1.],
                                [0., 1., 0., 1.],
                                [0., 0., 0., 0.],
                                [1., 1., 1., 1.]])
    tr.evid[0] = torch.tensor([[31, -30, 20, -20],
                               [30, -30, 20, -20],
                               [31, -30, 20, -20],
                               [31, -30, 20, -20]], dtype=torch.int16)
    before = tr.state[0].clone()
    model.linear.weight.grad = torch.zeros_like(model.linear.weight)
    tr.finish(model)
    assert torch.equal(tr.state[0].sum(1), before.sum(1))
    assert torch.equal(tr.state[0][0], torch.tensor([1., 0., 0., 1.]))
    assert torch.equal(tr.state[0][1:], before[1:])
    assert tr.swaps == 1 and tr.swap_flips == 2 and tr.flips == 0
    assert tr.eta_mult == [1.0]
    assert tr.evid[0][0].tolist() == [32, -32, 20, -20]


# Recorded by running the unmodified merge-base
# 9fc47940a6dac2c71ef8ac25020b00dba88d0895 in a detached worktree:
# PYTHONPATH=. python /tmp/hive-golden.py (same run body below, no variant kwargs).
# Tiny(d=16,layers=1), tau=8, 10 add steps, batch=8, torch seed=1234,
# data seed=555, default BiVote seed=7, one Torch thread.
@pytest.mark.parametrize("ortho,pwm,flips,checksum", [
    (False, False, 1664, "6f30ac93cfafe3b4412b4d8de2604a30078bf6c8b309a3fc9354ed5dcff58024"),
    (True, False, 1693, "b7f918f96fbd3801a9c89c203b15a63df49122be1664ef53f1ebbeb233947d6a"),
    (True, True, 1679, "d26a81417b489621bd826bd11b44c77016d78f03d73b4df0f8e0fb48d7a4333b"),
])
def test_flags_off_golden_parity(ortho, pwm, flips, checksum):
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    model = lab.Tiny(d=16, layers=1)
    tr = lab.BiVote(model, tau=8, total_steps=10, ortho=ortho, pwm=pwm,
                    stagger=False, servo=False, kawasaki=False)
    rng = random.Random(555)
    for step in range(1, 11):
        x, y = lab.make_batch("add", rng, 8)
        tr.begin()
        torch.nn.functional.cross_entropy(
            model(x).reshape(-1, lab.VOCAB), y.reshape(-1)).backward()
        tr.finish(model, done=step/10)
    digest = hashlib.sha256()
    for bit, counter in zip(tr.state, tr.evid):
        digest.update(bit.to(torch.uint8).numpy().tobytes())
        digest.update(counter.numpy().astype("<i2").tobytes())
    assert tr.flips > 0
    assert tr.flips == flips
    assert digest.hexdigest() == checksum


def test_stagger_kawasaki_rejected():
    with pytest.raises(ValueError, match="stagger and kawasaki cannot be combined"):
        lab.run_cell("add", "bin-bivote", 2, stagger=True, kawasaki=True)


def test_servo_reporting_smoke():
    result = lab.run_cell("add", "bin-bivote", 2, bs=8, dim=16, servo=True)
    assert result["threshold_snapshots"] == {}
    assert len(result["eta_mult_history"]) == 2
    assert len(result["eta_mult_history"][0]) == len(result["eta_mult_history"][1])
    assert result["swaps"] == result["swap_flips"] == 0


def test_servo_epsilon_schedule_and_bounds():
    tr = lab.BiVote(OneLayer(256), servo=True, total_steps=10)
    tr.step_n = 1
    t = tr.thresholds[0]
    t.fill_(64)
    fraction = torch.tensor([[0.0], [0.2]])
    expected_ema = 0.9 * 0.015 + 0.1 * fraction
    expected = 64 * ((expected_ema + 0.015) / (2 * 0.015)) ** 0.05
    tr._servo_update(0, fraction)
    torch.testing.assert_close(t, expected)
    tr.step_n = 10
    eps = 1/256
    expected_ema = expected_ema * 0.9 + fraction * 0.1
    expected *= ((expected_ema + eps) / (0.0005 + eps)) ** 0.05
    tr._servo_update(0, fraction)
    torch.testing.assert_close(t, expected)
    tr.step_n = 1
    t[:, 0] = torch.tensor([8., 127.])
    tr.flip_ema[0][:, 0] = torch.tensor([0., 1.])
    tr._servo_update(0, torch.tensor([[0.], [1.]]))
    torch.testing.assert_close(t[:, 0], torch.tensor([8., 127.]))


@pytest.mark.parametrize("ortho,pwm,flips,checksum", [
    (False, False, 1193, "38011a973e33dd324e2ff32cba4f4ce910e2f3433bd547e33cacca04b0885192"),
    (True, False, 1196, "4f14f66a50aa8536a0952aa245603122da295cfad7b6dabcd2ee26aa178cf381"),
    (True, True, 1181, "90d97bb0bfb08a313cc23e44813bda2b6b64d341c0e36b60d72910fb78d00517"),
])
def test_split_off_two_step_base_parity(ortho, pwm, flips, checksum):
    # Golden from the actual requested base 6a92f61, torch 2.15 CPU.
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    model = lab.Tiny(d=16, layers=1)
    tr = lab.BiVote(model, gamma=.92, tau=8, total_steps=2,
                    ortho=ortho, pwm=pwm, split_filter=False)
    rng = random.Random(555)
    digest = hashlib.sha256()
    for step in range(1, 3):
        x, y = lab.make_batch("add", rng, 8)
        tr.begin()
        torch.nn.functional.cross_entropy(
            model(x).reshape(-1, lab.VOCAB), y.reshape(-1)).backward()
        tr.finish(model, done=step/2)
        for bit, counter in zip(tr.state, tr.evid):
            digest.update(bit.to(torch.uint8).numpy().tobytes())
            digest.update(counter.numpy().astype("<i2").tobytes())
        for p in model.parameters():
            digest.update(p.detach().numpy().tobytes())
    assert tr.flips == flips
    assert digest.hexdigest() == checksum


def test_split_constant_minibatch_reduces_to_slow_filter():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    model = lab.Tiny(d=16, layers=1)
    import copy
    ref_model = copy.deepcopy(model)
    tr = lab.BiVote(model, split_filter=True, tau=8, total_steps=4)
    ref = lab.BiVote(ref_model, gamma=.98, tau=8, total_steps=4)
    raw = ref._raw_vote
    ref._raw_vote = lambda g: .25 * raw(g)
    batch = lab.make_batch("logic", random.Random(14), 8)
    x, y = batch
    for step in range(1, 5):
        _, ratio = tr.estimate_mean(model, batch, lambda: batch, lambda: batch)
        assert ratio < 1e-6
        tr.finish(model, done=step/4)
        ref.begin()
        ref_model.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(
            ref_model(x).reshape(-1, lab.VOCAB), y.reshape(-1)).backward()
        ref.finish(ref_model, done=step/4)
        for residual, mean, counter, ref_counter, bits, ref_bits in zip(
                tr.c_res, tr.c_mean, tr.evid, ref.evid, tr.state, ref.state):
            assert residual.dtype == mean.dtype == torch.float32
            assert residual.abs().max() < 1e-5
            torch.testing.assert_close(mean + residual, counter.float())
            assert torch.equal(counter, ref_counter)
            assert torch.equal(bits, ref_bits)
    assert tr.flips == ref.flips


def test_split_determinism_and_accuracy(monkeypatch):
    import math
    torch.set_num_threads(1)
    traces = []
    finish = lab.BiVote.finish

    def record(self, *args, **kwargs):
        finish(self, *args, **kwargs)
        digest = hashlib.sha256()
        for arrays in (self.state, self.evid, self.c_mean, self.c_res, self.mean_vote):
            for a in arrays:
                digest.update(a.numpy().tobytes())
        traces.append(digest.hexdigest())

    monkeypatch.setattr(lab.BiVote, "finish", record)
    kwargs = dict(bs=8, dim=16, tau=8, split_filter=True,
                  seed=1234, eval_every=1, trace=True)
    first = lab.run_cell("logic", "bin-bivote", 4, **kwargs)
    second = lab.run_cell("logic", "bin-bivote", 4, **kwargs)
    assert traces[:4] == traces[4:]
    first.pop("wall_s")
    second.pop("wall_s")
    assert first == second
    assert first["split_k"] == 8
    assert first["m_t_accuracy_batches"] == 3
    assert len(first["m_t_accuracy"]) == 3
    assert all(math.isfinite(x["relative_rms"]) for x in first["m_t_accuracy"])


def test_split_estimation_does_not_advance_training_stream(monkeypatch):
    torch.set_num_threads(1)
    real_batch = lab.make_batch
    expected = random.Random(555 + lab.TASKS.index("logic"))
    states = [expected.getstate()]
    for _ in range(2):
        real_batch("logic", expected, 8)
        states.append(expected.getstate())
    observed = []
    forwards = []
    original_forward = lab.Tiny.forward

    def forward(self, x, *args, **kwargs):
        if torch.is_grad_enabled():
            assert all(p.grad is None for p in self.parameters())
            forwards.append(x.clone())
        return original_forward(self, x, *args, **kwargs)

    monkeypatch.setattr(lab.Tiny, "forward", forward)

    def batch(task, rng, bs):
        if rng.getstate() in states[:-1]:
            observed.append(rng.getstate())
        return real_batch(task, rng, bs)

    monkeypatch.setattr(lab, "make_batch", batch)
    lab.run_cell("logic", "bin-bivote", 2, bs=8, dim=16, split_filter=True)
    assert observed == states[:-1]
    assert len(forwards) == 2 * (lab.SPLIT_K + lab.SPLIT_HELD)
    replay = random.Random(555 + lab.TASKS.index("logic"))
    for step in range(2):
        x, _ = real_batch("logic", replay, 8)
        assert torch.equal(forwards[step * (lab.SPLIT_K + lab.SPLIT_HELD)], x)
