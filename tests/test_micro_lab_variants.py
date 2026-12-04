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
    # Also captured on the exact sims3 base (716db7e) with the pinned
    # torch 2.15.0+cpu runtime; floating-point kernels differ from the
    # historical golden environment.
    base_outputs = {
        (False, False): "14755b2ef14aa355e05baf5670e439c423e43b3683f1231515071527c8358d8d",
        (True, False): "42c92a5c959014bf9cbe7fcc04f039aa7058ef72db1d16c29a22fbf0a9f8a7ba",
        (True, True): "f898e3629c3140c2c3c3e7a2b8976e66a75389772c87eb2fbbb9211eab9efc36",
    }
    assert outputs.hexdigest() in (output_checksum, base_outputs[ortho, pwm])
    digest = hashlib.sha256()
    for bit, counter in zip(tr.state, tr.evid):
        digest.update(bit.to(torch.uint8).numpy().tobytes())
        digest.update(counter.numpy().astype("<i2").tobytes())
    assert tr.flips > 0
    assert tr.flips == flips
    assert digest.hexdigest() in (checksum, "76f698301dfad730a3d964caa94864faf81f012853971a49554d2d31c69967af" if pwm else checksum)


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
                                   {"row_gate": True}, {"counter_bits": 4},
                                   {"row_gate": True, "counter_bits": 4},
                                   {"ternary_dw": True}, {"b_filter": .3},
                                   {"alpha_beta_adamw": True}])
def test_simulation_cell_smoke(flags):
    result = lab.run_cell("logic", "bin-bivote", 2, bs=8, dim=16, **flags)
    for key, value in flags.items():
        assert result[key] == value


def test_ternarize_dw_deadzone():
    # Column means are 2, 10, 0; thresholds 1.4, 7, 0.
    g = torch.tensor([[4., -20., 0.], [-2., 10., 0.],
                      [1., 5., 0.], [-1., -5., 0.]])
    expected = torch.tensor([[1., -1., 0.], [-1., 1., 0.],
                             [0., 0., 0.], [0., 0., 0.]])
    assert torch.equal(lab.ternarize_dw(g), expected)
    # Strict inequality at the threshold.
    assert lab.ternarize_dw(torch.tensor([[7.], [13.]])).tolist() == [[0.], [1.]]


def test_batch_filter_budget_and_inverse_probability():
    g = torch.tensor([[[6.], [4.]], [[1.], [2.]], [[-2.], [0.]],
                      [[0.], [1.]], [[0.], [0.]]])
    idx, scale = lab._filter_batch(g, .8, torch.Generator().manual_seed(7))
    assert idx[:2].tolist() == [0, 1]
    assert set(idx[2:].tolist()) == {2, 3}
    assert idx.unique().numel() == 4
    assert torch.equal(scale[:2], torch.ones(2))
    energy = g.abs().sum((1, 2))
    torch.testing.assert_close(scale[2:], 3 / energy[idx[2:]])
    idx, scale = lab._filter_batch(torch.zeros_like(g), .8,
                                   torch.Generator().manual_seed(7))
    assert idx.unique().numel() == 4
    assert scale.tolist() == [1., 1., 3., 3.]
    idx, scale = lab._filter_batch(g, .01, torch.Generator().manual_seed(7))
    assert idx.numel() == scale.numel() == 0


def _small_pwm(flags, seed=7):
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    model = lab.Tiny(d=16, layers=1)
    tr = lab.BiVote(model, tau=8, total_steps=5, ortho=True, pwm=True,
                    seed=seed, **flags)
    rng = random.Random(555)
    for step in range(1, 6):
        x, y = lab.make_batch("add", rng, 8)
        tr.begin()
        torch.nn.functional.cross_entropy(
            model(x).reshape(-1, lab.VOCAB), y.reshape(-1)).backward()
        tr.finish(model, done=step / 5)
    return torch.cat([e.flatten() for e in tr.evid]), torch.cat([
        p.detach().flatten() for p in model.parameters()])


@pytest.mark.parametrize("flags", [{"ternary_dw": True}, {"b_filter": .3}])
def test_vote_sim_engagement(flags):
    evidence, weights = _small_pwm({})
    changed_evidence, changed_weights = _small_pwm(flags)
    assert not torch.equal(evidence, changed_evidence)
    assert not torch.equal(weights, changed_weights)
    result = lab.run_cell(task="add", trainer="bin-pwm", steps=2,
                          bs=8, dim=16, tau=8, **flags)
    for key, value in flags.items():
        assert result[key] == value


def test_batch_filter_seed_determinism():
    a = _small_pwm({"b_filter": .3})
    b = _small_pwm({"b_filter": .3})
    c = _small_pwm({"b_filter": .3}, seed=8)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert any(not torch.equal(x, y) for x, y in zip(a, c))


@pytest.mark.parametrize("flags", [{"ternary_dw": True}, {"b_filter": .5}])
def test_vote_sim_keeps_exact_optimizer_gradients(flags):
    x = torch.arange(24, dtype=torch.float32).reshape(4, 3, 2) / 10
    dy = torch.tensor([[[1., 2.], [3., -1.], [0., 1.]],
                       [[-1., 2.], [1., 1.], [4., -2.]],
                       [[2., 0.], [1., 3.], [1., -1.]],
                       [[-2., 1.], [1., -4.], [0., 3.]]])
    trainers = []
    for kw in ({}, flags):
        torch.manual_seed(1234)
        model = OneLayer(2, 2)
        tr = lab.BiVote(model, **kw)
        tr.begin()
        inp = x.clone().requires_grad_()
        (model.linear(inp) * dy).sum().backward()
        if kw:
            if "ternary_dw" in kw:
                expected = lab.ternarize_dw(dy.flatten(0, 1)).T @ x.flatten(0, 1)
            else:
                idx, scales = lab._filter_batch(dy, .5, torch.Generator().manual_seed(8))
                expected = (dy[idx] * scales[:, None, None]).flatten(0, 1).T @ x[idx].flatten(0, 1)
            assert torch.equal(tr._lowbit_grads[0], expected)
        tr.finish(model)
        trainers.append((tr, inp.grad, model.linear.weight.grad))
    a, b = trainers
    for first, second in ((a[0].log_a[0], b[0].log_a[0]),
                          (a[0].beta[0], b[0].beta[0]),
                          (a[1], b[1]), (a[2], b[2])):
        assert torch.equal(first, second)


@pytest.mark.parametrize("flags", [{}, {"flip_schedule": "sync"}, {"ternary_dw": False, "b_filter": 0.0,
    "lowbit_dw": 0, "row_gate": False, "counter_bits": 8,
    "alpha_beta_adamw": False, "stagger": False, "servo": False, "kawasaki": False}])
def test_binary_speed_sims2_golden(monkeypatch, flags):
    # Captured before editing on 62a08eac88dd2f5cec6dec2dbb076b7d6f532d7d.
    # Hash each step's installed parameters, bits, evidence and RNG state.
    torch.set_num_threads(1)
    digest = hashlib.sha256()

    class Capture(lab.BiVote):
        def finish(self, model, done=0.):
            super().finish(model, done)
            for p in model.parameters():
                digest.update(p.detach().numpy().astype("<f4").tobytes())
            for bit, counter in zip(self.state, self.evid):
                digest.update(bit.to(torch.uint8).numpy().tobytes())
                digest.update(counter.numpy().astype("<i2").tobytes())
            digest.update(self.rng.get_state().numpy().tobytes())

    monkeypatch.setattr(lab, "BiVote", Capture)
    result = lab.run_cell("add", "bin-pwm", steps=5, bs=8, dim=16,
                          gamma=.98, tau=8, **flags)
    result.pop("wall_s")
    assert result.pop("flip_schedule") == "sync"
    assert result.pop("total_flip_count") == result["flips"]
    assert 0 <= result.pop("flip_reversal_rate_4step") <= 1
    assert result == {
        "bit_balance": .4914, "buckets": [], "curve": [[5, 0.0]],
        "dim": 16, "exact_match": 0.0, "final_train_loss": 6.5877,
        "flips": 4172, "gamma": .98, "gate": True, "kawasaki": False,
        "loss150": None, "probe100": None, "probe450": None, "servo": False,
        "stagger": False, "steps": 5, "steps_to_90": None, "swap_flips": 0,
        "swaps": 0, "task": "add", "tau": 8, "trainer": "bin-pwm", "votes": 16,
    }
    assert digest.hexdigest() in (
        "b8529b87f48b9a527e3882104658c63093ec1d4d2fba463cf4c1cc56ec644886",
        "53afc03a8f72da0f79707ff286db109f9e344c943688ecf2916fa34e0f49074d",
    )


@pytest.mark.parametrize("value", [-.1, 1., 1.1, float("nan")])
def test_invalid_batch_filter(value):
    with pytest.raises(ValueError, match="b_filter"):
        lab.run_cell("add", "bin-pwm", 2, b_filter=value)
    with pytest.raises(ValueError, match="b_filter"):
        lab.BiVote(OneLayer(), b_filter=value)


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

@pytest.mark.parametrize("shape", [(2, 4), (3, 3)])
def test_redblack_flattened_parity(shape):
    tr = lab.BiVote(OneLayer(), flip_schedule="redblack")
    red = tr._first_phase(torch.zeros(shape))
    assert red.flatten().tolist() == [i % 2 == 0 for i in range(red.numel())]
    black = ~red
    assert torch.all(red ^ black)
    assert not torch.any(red & black)


def test_redblack_refresh_reads_installed_phase_one():
    model = OneLayer(4, 1)
    tr = lab.BiVote(model, flip_schedule="redblack", gamma=1, tau=8,
                    eta0=12, eta_min=12)
    tr.state[0].zero_()
    tr.evid[0].zero_()
    tr.install()
    initial_weight = model.linear.weight.detach().clone()
    model.linear.weight.grad = -torch.ones_like(model.linear.weight)

    def refresh():
        # The first phase flips even entries. A refreshed gradient that
        # opposes the odd entries' original vote must prevent their flips.
        assert torch.equal(tr.state[0], torch.tensor([[1., 0., 1., 0.]]))
        assert torch.all(model.linear.weight[:, ::2] > initial_weight[:, ::2])
        model.linear.weight.grad = torch.ones_like(model.linear.weight)

    tr.finish(model, refresh_votes=refresh)
    assert torch.equal(tr.state[0], torch.tensor([[1., 0., 1., 0.]]))
    assert tr.total_flip_count == 2


@pytest.mark.parametrize("schedule", lab.FLIP_SCHEDULES)
def test_flip_schedule_short_cell(schedule):
    torch.set_num_threads(1)
    result = lab.run_cell("add", "bin-muonbivote", steps=5, bs=8, dim=16,
                          tau=8, flip_schedule=schedule, alpha_beta_adamw=True)
    assert result["flip_schedule"] == schedule
    assert 0 <= result["flip_reversal_rate_4step"] <= 1
    assert result["total_flip_count"] == result["flips"]


def test_random50_seed_determinism():
    a, b = [lab.BiVote(OneLayer(), flip_schedule="random50", seed=123) for _ in range(2)]
    masks = []
    for _ in range(5):
        mask = a._first_phase(torch.zeros(3, 5))
        assert torch.equal(mask, b._first_phase(torch.zeros(3, 5)))
        assert mask.sum() == 7
        masks.append(mask)
    assert any(not torch.equal(masks[0], m) for m in masks[1:])
    kwargs = dict(task="add", trainer_name="bin-muonbivote", steps=3,
                  bs=8, dim=16, tau=8, flip_schedule="random50")
    x, y = lab.run_cell(**kwargs), lab.run_cell(**kwargs)
    x.pop("wall_s"); y.pop("wall_s")
    assert x == y


def test_flip_reversal_exact_window():
    tr = lab.BiVote(OneLayer(3, 1))
    assert tr.flip_reversal_rate_4step == 0.0
    for step, indices in [(1, [0, 1]), (2, [2]), (5, [0]), (6, [1]), (9, [0, 2])]:
        tr.step_n = step
        flip = torch.zeros(1, 3, dtype=torch.bool)
        flip[0, indices] = True
        tr._record_flips(0, flip)
    assert tr.total_flip_count == 7
    assert tr.reversed_flips == 2
    assert tr.flip_reversal_rate_4step == 2 / 7


def test_invalid_flip_schedule():
    with pytest.raises(ValueError, match="flip_schedule"):
        lab.BiVote(OneLayer(), flip_schedule="invalid")
    with pytest.raises(ValueError, match="flip_schedule"):
        lab.run_cell("add", "bin-bivote", 2, flip_schedule="invalid")


def test_hybrid_switch_at_configured_step(monkeypatch):
    torch.set_num_threads(1)
    refreshed = []
    phased = lab.BiVote._finish_phased

    def capture(self, model, done, refresh_votes):
        def refresh():
            refreshed.append(self.step_n)
            refresh_votes()
        return phased(self, model, done, refresh)

    monkeypatch.setattr(lab.BiVote, "_finish_phased", capture)
    result = lab.run_cell("add", "bin-muonbivote", steps=5, bs=8, dim=16,
                          tau=8, flip_schedule="hybrid", sync_steps=2)
    assert refreshed == [3, 4, 5]
    assert result["sync_steps"] == 2
    assert result["total_flip_count"] == result["flips"]


@pytest.mark.parametrize("sync_steps, pure", [(0, "redblack"), (5, "sync"),
                                             (8, "sync"), (None, "sync")])
def test_hybrid_endpoints_bit_identical(monkeypatch, sync_steps, pure):
    torch.set_num_threads(1)
    states = []

    class Capture(lab.BiVote):
        def finish(self, model, done=0., **kwargs):
            super().finish(model, done, **kwargs)
            tensors = [*model.parameters(), *self.state, *self.evid,
                       self.rng.get_state()]
            states.append(tuple(t.detach().numpy().tobytes() for t in tensors))

    monkeypatch.setattr(lab, "BiVote", Capture)
    kwargs = dict(task="add", trainer_name="bin-pwm", steps=5, bs=8,
                  dim=16, tau=8, alpha_beta_adamw=True)
    expected = lab.run_cell(**kwargs, flip_schedule=pure)
    expected_states = states.copy()
    states.clear()
    hybrid = {} if sync_steps is None else {"sync_steps": sync_steps}
    actual = lab.run_cell(**kwargs, flip_schedule="hybrid", **hybrid)
    assert states == expected_states
    assert actual.pop("sync_steps") == (500 if sync_steps is None else sync_steps)
    for result in (expected, actual):
        result.pop("wall_s")
        result.pop("flip_schedule")
    assert actual == expected


def test_negative_sync_steps():
    with pytest.raises(ValueError, match="sync_steps"):
        lab.BiVote(OneLayer(), flip_schedule="hybrid", sync_steps=-1)


def test_layered_excess_decay_single_weight():
    model = OneLayer(1, 1)
    tr = lab.BiVote(model, layered_excess_decay=True)
    tr.state[0].zero_()
    tr.install()
    assert tr.slow[0].shape == tr.evid[0].shape
    assert tr.slow[0].item() == 0

    assert tr.slow[0].dtype == torch.float32

    def commit(e, up):
        counter = torch.full_like(tr.evid[0], e)
        mask = torch.full_like(tr.state[0], up, dtype=torch.bool)
        return tr._reset(0, counter, mask, ~mask, tr._threshold(0))

    assert commit(77, True).item() == 32
    assert tr.slow[0].item() == 13
    assert tr._threshold(0).item() == 77
    assert commit(-92, False).item() == -32
    assert tr.slow[0].item() == 28
    assert tr._threshold(0).item() == 92
    tr.slow[0].fill_(127)
    assert tr._threshold(0).item() == 191


@pytest.mark.parametrize("schedule", ["sync", "redblack"])
def test_layered_excess_decay_no_flips(schedule):
    model = OneLayer(1, 1)
    tr = lab.BiVote(model, layered_excess_decay=True, flip_schedule=schedule)
    tr.slow[0].fill_(100)
    for _ in range(100):
        tr.begin()
        tr.finish(model, refresh_votes=lambda: None)
    assert tr.total_flip_count == 0
    assert tr.slow[0].item() == pytest.approx(100 * 0.99 ** 100, rel=2e-6)


@pytest.mark.parametrize("trainer", ["bin-bivote", "bin-muonbivote"])
@pytest.mark.parametrize("schedule", ["sync", "redblack"])
def test_layered_excess_decay_short_cell(trainer, schedule):
    torch.set_num_threads(1)
    result = lab.run_cell("add", trainer=trainer, steps=5, dim=16, bs=8,
                          alpha_beta_adamw=True, layered_excess_decay=True,
                          flip_schedule=schedule, eval_every=2)
    assert result["layered_excess_decay"] is True
    assert set(result["slow_snapshots"]) == {"2", "4", "5"}
    for snapshot in result["slow_snapshots"].values():
        assert 0 <= snapshot["mean"] <= snapshot["max"] <= 127
        assert 0 <= snapshot["p95"] <= snapshot["max"]
        assert 0 <= snapshot["fraction_ge_64"] <= 1


@pytest.mark.parametrize("flags", [{"counter_bits": 4}, {"stagger": True},
                                  {"servo": True}, {"kawasaki": True},
                                  {"pwm": True}, {"tau": 128}, {"tau": 16}])
def test_layered_excess_decay_incompatible_modes(flags):
    with pytest.raises(ValueError, match="layered_excess_decay"):
        lab.BiVote(OneLayer(), layered_excess_decay=True, **flags)


@pytest.mark.parametrize("trainer", ["ste", "bin-pwm"])
def test_layered_excess_decay_requires_supported_trainer(trainer):
    with pytest.raises(ValueError, match="layered_excess_decay"):
        lab.run_cell("add", trainer=trainer, steps=1, layered_excess_decay=True)


@pytest.mark.parametrize("trainer", ["bin-bivote", "bin-muonbivote"])
def test_layered_excess_decay_default_off_identical(monkeypatch, trainer):
    torch.set_num_threads(1)
    snapshots = []

    class Capture(lab.BiVote):
        def finish(self, model, done=0., **kwargs):
            super().finish(model, done, **kwargs)
            assert not self.slow
            tensors = [*model.parameters(), *self.state, *self.evid,
                       *self.alpha, *self.beta, self.rng.get_state(), *self._last_flip]
            snapshots.append(tuple(t.detach().numpy().tobytes() for t in tensors))

    monkeypatch.setattr(lab, "BiVote", Capture)
    kwargs = dict(task="add", trainer=trainer, steps=5, bs=8, dim=16,
                  tau=8, alpha_beta_adamw=True)
    baseline = lab.run_cell(**kwargs)
    expected = snapshots.copy()
    snapshots.clear()
    explicit = lab.run_cell(**kwargs, layered_excess_decay=False)
    assert snapshots == expected
    for result in (baseline, explicit):
        result.pop("wall_s")
        assert "layered_excess_decay" not in result
    assert baseline == explicit
