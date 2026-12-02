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


def test_alpha_beta_adamw_short_run():
    torch.set_num_threads(1)
    movement = []
    for enabled in (False, True):
        torch.manual_seed(1234)
        model = lab.Tiny(d=16, layers=1)
        tr = lab.BiVote(model, total_steps=30, alpha_beta_adamw=enabled)
        a0 = [tr._alpha(i).detach().clone() for i in range(len(tr.layers))]
        b0 = [b.detach().clone() for b in tr.beta]
        if enabled:
            for group, initial in zip(tr.opt.param_groups[1:], a0):
                assert group["lr"] == pytest.approx(0.015 * initial[0].item())
                assert group["weight_decay"] == 0.0
                assert group["betas"] == (0.9, 0.99)
                assert group["eps"] == 1e-8
        rng = random.Random(555)
        for step in range(1, 31):
            x, y = lab.make_batch("add", rng, 8)
            tr.begin()
            torch.nn.functional.cross_entropy(
                model(x).reshape(-1, lab.VOCAB), y.reshape(-1)).backward()
            tr.finish(model, done=step / 30)
            if enabled:
                for a, b, initial in zip(tr.alpha, tr.beta, a0):
                    assert torch.all((a >= 0.05 * initial) & (a <= 8 * initial))
                    assert torch.all((b >= -2 * a) & (b <= a))
        da = torch.cat([(tr._alpha(i).detach() - a).abs() / a
                        for i, a in enumerate(a0)]).mean().item()
        db = torch.cat([(b.detach() - initial).abs() / a
                        for b, initial, a in zip(tr.beta, b0, a0)]).mean().item()
        movement.append((da, db))
    print("Mean absolute movement / alpha_0 (off, on):", movement)
    assert movement[1][0] > max(0.02, 2 * movement[0][0])
    assert movement[1][1] > max(0.02, 2 * movement[0][1])


def test_alpha_beta_adamw_clamps_before_install():
    model = OneLayer(rows=4)
    tr = lab.BiVote(model, alpha_beta_adamw=True)
    a, b, a0 = tr.alpha[0], tr.beta[0], tr.alpha_0[0]
    # Force both alpha endpoints and both beta endpoints; no gradient is
    # needed to exercise the unconditional post-step safety projection.
    with torch.no_grad():
        a.copy_(a0 * torch.tensor([-1., 10., 1., 1.]))
        b.copy_(a0 * torch.tensor([-100., 100., -100., 100.]))
    tr.begin()
    tr.finish(model)
    torch.testing.assert_close(a, a0 * torch.tensor([0.05, 8., 1., 1.]))
    torch.testing.assert_close(b, a * torch.tensor([-2., 1., -2., 1.]))
    torch.testing.assert_close(model.linear.weight, a[:, None] * tr.state[0] + b[:, None])


@pytest.mark.parametrize("trainer", ["bin-bivote", "bin-muonbivote", "bin-pwm"])
def test_alpha_beta_adamw_run_cell(trainer):
    result = lab.run_cell("add", trainer, 2, bs=8, dim=16, alpha_beta_adamw=True)
    assert result["alpha_beta_adamw"] is True


def test_alpha_beta_adamw_requires_bivote():
    with pytest.raises(ValueError, match="BiVote variant flags"):
        lab.run_cell("add", "ste", 2, alpha_beta_adamw=True)
