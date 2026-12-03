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
@pytest.mark.parametrize("ortho,pwm,flips,checksum,output_checksum", [
    (False, False, 1599, "ddf9f972d6043fdb334c71a167bb21bf2ddae1545139720314052fc473264d0a",
     "4d60d183554e9576ba50467bd2d857a5cdee88150b3fbf16dac227d06c4d493a"),
    (True, False, 1606, "ed43b4e0a93e37dd0cb26f603dd1628a950a39a01bc33aeafd97a71f5e210407",
     "58d51d0563b06c59612033d2ee175097e8917d492235ad681a06fb08295ddaea"),
    (True, True, 1621, "a05493e0450845c09c34fb68956bd116cda3b37f8ef41a62e2dd5948f615ee56",
     "7bf01419cbe258f051bdb137914f3849a969fb5927927e24a25fdf773325feb8"),
])
def test_flags_off_golden_parity(ortho, pwm, flips, checksum, output_checksum):
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    model = lab.Tiny(d=16, layers=1)
    tr = lab.BiVote(model, tau=8, total_steps=10, ortho=ortho, pwm=pwm,
                    stagger=False, servo=False, kawasaki=False,
                    lowbit_dw=0, row_gate=False, counter_bits=8)
    rng = random.Random(555)
    # Recorded from corrected baseline commit 667713a before the simulation
    # changes: every step's logits and post-update model parameters.
    outputs = hashlib.sha256()
    for step in range(1, 11):
        x, y = lab.make_batch("add", rng, 8)
        tr.begin()
        logits = model(x)
        outputs.update(logits.detach().numpy().astype("<f4").tobytes())
        torch.nn.functional.cross_entropy(
            logits.reshape(-1, lab.VOCAB), y.reshape(-1)).backward()
        tr.finish(model, done=step/10)
        for p in model.parameters():
            outputs.update(p.detach().numpy().astype("<f4").tobytes())
    assert outputs.hexdigest() == output_checksum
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


@pytest.mark.parametrize("bits", [1, 2])
def test_lowbit_factors_and_counter_votes(bits):
    x = torch.tensor([[1., 0., -2., 4.], [3., 0., 1., -2.],
                      [-2., 0., 3., 1.], [4., 0., -4., 3.]])
    dy = torch.tensor([[1., -2.], [4., 1.], [-2., -4.], [3., 3.]])
    exact = dy.T @ x
    rng = torch.Generator().manual_seed(9)
    qx = lab._lowbit_factor(x, bits, rng)
    qdy = lab._lowbit_factor(dy, bits, rng)
    for factor, q in [(x, qx), (dy, qdy)]:
        vmax = factor.abs().amax(dim=0)
        unit = torch.where(vmax > 0, vmax / ((1 << bits) - 1), 1.)
        codes = q.abs() / unit
        torch.testing.assert_close(codes, codes.round())
        assert codes.max() <= (1 << bits) - 1
        assert torch.all(q * factor >= 0)
        assert torch.all(q[factor == 0] == 0)
    expected = qdy.T @ qx
    assert not torch.equal(expected, exact)

    trainers = []
    for b in (0, bits):
        torch.manual_seed(1234)
        model = OneLayer(4, 2)
        tr = lab.BiVote(model, lowbit_dw=b, gamma=1, eta0=8, eta_min=8)
        tr.evid[0].zero_()
        tr.begin()
        (model.linear(x) * dy).sum().backward()
        assert torch.equal(model.linear.weight.grad, exact)
        if b:
            assert torch.equal(tr._lowbit_grads[0], expected)
        tr.finish(model)
        trainers.append(tr)
    assert not torch.equal(trainers[0].evid[0], trainers[1].evid[0])
    torch.testing.assert_close(trainers[0].log_a[0], trainers[1].log_a[0], rtol=0, atol=0)
    torch.testing.assert_close(trainers[0].beta[0], trainers[1].beta[0], rtol=0, atol=0)
    if bits:
        trainers[1].begin()
        assert not trainers[1]._lowbit_grads


@pytest.mark.parametrize("bits", [1, 2])
def test_lowbit_stochastic_mean(bits):
    v = torch.tensor([1., -0.25, 0.4, 0.]).repeat(4096, 1).reshape(-1, 1)
    q = lab._lowbit_factor(v, bits, torch.Generator().manual_seed(9)).reshape(-1, 4)
    torch.testing.assert_close(q.mean(0), v[:4, 0], rtol=0, atol=0.025)


def test_row_gate_keeps_skipped_counters_and_rotates():
    g = torch.ones(64, 4)
    g[:16] *= 10
    trainers = []
    for gate in (False, True):
        model = OneLayer(4, 64)
        tr = lab.BiVote(model, row_gate=gate, gamma=1, eta0=1, eta_min=1)
        tr.evid[0].zero_()
        model.linear.weight.grad = g.clone()
        tr.finish(model)
        trainers.append(tr)
    plain, gated = trainers
    assert torch.all(plain.evid[0] == -1)
    assert torch.all(gated.evid[0][:19] == -1)  # top 16 + 3 of 48
    assert torch.all(gated.evid[0][19:] == 0)
    for _ in range(15):
        before = gated.evid[0].clone()
        active, _ = lab._active_rows(g, gated._row_cursors[0])
        gated.model.linear.weight.grad = g.clone()
        gated.finish(gated.model)
        assert torch.equal(gated.evid[0][~active[:, 0]], before[~active[:, 0]])
    assert torch.all(gated.evid[0][16:] == -1)
    assert torch.all(gated.evid[0][:16] == -16)


def test_narrow_counter_rails():
    model = OneLayer(4, 2)
    tr = lab.BiVote(model, counter_bits=4, tau=64, gamma=1, eta0=32, eta_min=32)
    assert tr.effective_tau == 4 and tr.tau_scale == 1/16
    tr.evid[0].zero_()
    tr.state[0][0].fill_(1)
    tr.state[0][1].zero_()
    for _ in range(12):
        model.linear.weight.grad = torch.tensor([[-1.] * 4, [1.] * 4])
        tr.finish(model)
        assert tr.evid[0].min() >= -8 and tr.evid[0].max() <= 7
    assert tr.evid[0].tolist() == [[7]*4, [-8]*4]


def test_narrow_prescaler_expected_first_flip_time():
    # Constant opposing votes, no leak/governor: baseline reaches 64 in
    # eight steps of +8. Narrow reaches 4 in four Bernoulli(1/2)
    # successes, so expected first-passage time is likewise eight steps.
    for bits in (8, 4):
        model = OneLayer(8192, 1)
        tr = lab.BiVote(model, counter_bits=bits, tau=64, gamma=1,
                        eta0=8, eta_min=8)
        tr.evid[0].zero_()
        tr.state[0].zero_()
        times = torch.zeros_like(tr.state[0])
        for step in range(1, 41):
            tr.eta_mult[0] = 1.0  # isolate counter dynamics from governor
            model.linear.weight.grad = -torch.ones_like(model.linear.weight)
            tr.finish(model)
            times[(tr.state[0] == 1) & (times == 0)] = step
            if step == 1:
                expected = 8 if bits == 8 else 0.5
                assert abs(float(tr.evid[0].float().mean()) - expected) < 0.025
        assert torch.all(times > 0)
        assert abs(float(times.mean()) - 8) < 0.12


@pytest.mark.parametrize("flags", [{"lowbit_dw": 1}, {"lowbit_dw": 2},
                                   {"row_gate": True, "counter_bits": 4}])
def test_simulation_cell_smoke(flags):
    result = lab.run_cell("logic", "bin-bivote", 2, bs=8, dim=16, **flags)
    for key, value in flags.items():
        assert result[key] == value
