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
    tr = lab.BiVote(OneLayer(64, 3), servo=True, eta0=1)
    t = tr.thresholds[0]
    assert t.dtype == torch.float32 and t.numel() == 3
    torch.testing.assert_close(t, torch.full_like(t, 18))
    for ema in (tr.flip_ema[0], tr.pressure_ema[0]):
        assert ema.dtype == torch.float32 and ema.numel() == 3
        assert torch.count_nonzero(ema) == 0
    tr.step_n = 1
    t.fill_(12)
    # Low flips with verified pressure, high flips, low flips without pressure.
    tr.pressure_ema[0][:, 0] = torch.tensor([12., 12., 0.])
    tr.state[0].zero_()
    counts = torch.tensor([[12]*64, [12]*64, [0]*64])
    tr._servo_update(0, torch.tensor([[0.], [1.], [0.]]), counts, 1)
    torch.testing.assert_close(tr.flip_ema[0][:, 0], torch.tensor([0., .1, 0.]))
    torch.testing.assert_close(tr.pressure_ema[0][:, 0], torch.tensor([12., 12., 0.]))
    torch.testing.assert_close(t[:, 0], 12 * torch.exp(torch.tensor([-.025, .040, 0.])))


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


@pytest.mark.parametrize("flags", [
    {}, {"stagger": True}, {"servo": True}, {"kawasaki": True},
    {"ortho": True}, {"ortho": True, "pwm": True},
], ids=["plain", "stagger", "servo", "kawasaki", "ortho", "pwm"])
def test_bivote_uses_only_current_step_gradient(flags):
    torch.manual_seed(1234)
    model = OneLayer(4, 2)
    tr = lab.BiVote(model, total_steps=2, **flags)
    weight = model.linear.weight
    assert all(weight is not p for group in tr.opt.param_groups for p in group["params"])

    tr.begin()
    model.linear(torch.tensor([[1., 2., 3., 4.]])).sum().backward()
    assert torch.count_nonzero(weight.grad) == weight.numel()
    tr.finish(model, done=0.5)

    tr.begin()
    loss = model.linear(torch.tensor([[-4., 3., -2., 1.]])).sum()
    expected, = torch.autograd.grad(loss, weight, retain_graph=True)
    loss.backward()
    # finish() reads this tensor directly, before transforming it into votes.
    torch.testing.assert_close(weight.grad, expected, rtol=0, atol=0)


# Golden configuration for both implementations: Tiny(d=16,layers=1), tau=8,
# 10 add steps, batch=8, torch seed=1234, data seed=555, default BiVote seed=7,
# one Torch thread; SHA256 of bits (uint8) and evidence (little-endian int16).
#
# HISTORICAL: ACCUMULATED-gradient implementation (not an active baseline).
# Reproduce in a checkout of 35188026c914708267fb6fcdf4edc904a191a333 with
# python -m pytest -q tests/test_micro_lab_variants.py -k golden_parity
# (ortho, pwm, flips, checksum):
# False, False, 1664, 6f30ac93cfafe3b4412b4d8de2604a30078bf6c8b309a3fc9354ed5dcff58024
# True,  False, 1693, b7f918f96fbd3801a9c89c203b15a63df49122be1664ef53f1ebbeb233947d6a
# True,  True,  1679, d26a81417b489621bd826bd11b44c77016d78f03d73b4df0f8e0fb48d7a4333b
#
# CORRECTED per-step baseline: reproduce with the identical pytest command
# on this branch. The battery B flags remain off in all three cases.
@pytest.mark.parametrize("ortho,pwm,flips,checksum", [
    (False, False, 1599, "ddf9f972d6043fdb334c71a167bb21bf2ddae1545139720314052fc473264d0a"),
    (True, False, 1606, "ed43b4e0a93e37dd0cb26f603dd1628a950a39a01bc33aeafd97a71f5e210407"),
    (True, True, 1621, "a05493e0450845c09c34fb68956bd116cda3b37f8ef41a62e2dd5948f615ee56"),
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


def test_servo_schedule_scales_and_bounds():
    tr = lab.BiVote(OneLayer(256), servo=True, total_steps=10, eta0=1, gamma=.98)
    c_max, sigma, t_min, t_max, t_nom = tr.governor_scales[0]
    assert c_max == pytest.approx(50)
    assert sigma == pytest.approx(1 / (1 - .98**2)**.5)
    assert (t_min, t_max, t_nom) == (11, 45, 25)
    assert torch.all(tr.thresholds[0] == t_max)
    tr = lab.BiVote(OneLayer(256), servo=True, total_steps=10, gamma=1)
    assert tr.governor_scales[0] == (127, 0, 8, 114, 32)
    tr.step_n = 10
    t = tr.thresholds[0]
    t.fill_(32)
    tr.state[0].zero_()
    # Opposing-only 90th percentile, from the current signed counters.
    counts = torch.full((2, 256), -127.)
    counts[0, :64] = 100
    tr._servo_update(0, torch.tensor([[0.], [.1]]), counts, 1)
    torch.testing.assert_close(tr.pressure_ema[0][:, 0], torch.tensor([10., 0.]))
    torch.testing.assert_close(t[:, 0], 32 * torch.exp(torch.tensor([0., .04])))
    t[:, 0] = torch.tensor([8., 114.])
    tr.pressure_ema[0][0] = 100
    tr.flip_ema[0][1] = 1
    tr._servo_update(0, torch.tensor([[0.], [1.]]), counts, 1)
    torch.testing.assert_close(t[:, 0], torch.tensor([8., 114.]))
