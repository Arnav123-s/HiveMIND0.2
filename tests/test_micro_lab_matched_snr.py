"""Matched-SNR diagnostic checks; no long task cells."""
import math
import random
import subprocess
import types
from pathlib import Path

import pytest
import torch

from training.experiments import micro_lab as lab

BASE = "263ef2ee1baf8ed765f6ba01aacc10ddc97e5cf0"


def test_raw_vote_replacement():
    tr = lab.BiVote(lab.Tiny(d=16, layers=1), matched_snr=True, seed=17)
    rng = torch.Generator().manual_seed(19)
    first = torch.tensor([[1., 2., 3.], [1., 1., 1.]])
    second = torch.tensor([[3., 0., 5.], [1., 1., 1.]])
    third = torch.tensor([[3., 0., 5.], [2., 2., 2.]])
    assert tr.gamma == .98
    assert torch.equal(tr._matched_vote(0, first), .25 * first)
    for prev, raw in [(first, second), (second, third)]:
        sigma = (raw - prev).square().mean(1, keepdim=True).sqrt() / math.sqrt(2)
        expected = .25 * raw + .442 * sigma * torch.randn(raw.shape, generator=rng)
        assert torch.equal(tr._matched_vote(0, raw), expected)
        assert torch.equal(tr.prev_votes[0], raw)


def _trace(module, *, matched=False, ortho=False, pwm=False, explicit_off=False):
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    model = module.Tiny(d=64)
    kw = {"matched_snr": matched} if matched or explicit_off else {}
    tr = module.BiVote(model, total_steps=2, ortho=ortho, pwm=pwm, trace=True, **kw)
    rng = random.Random(555)
    trace = []
    for step in range(1, 3):
        x, y = module.make_batch("add", rng, 8)
        tr.begin()
        loss = torch.nn.functional.cross_entropy(
            model(x).reshape(-1, module.VOCAB), y.reshape(-1))
        loss.backward()
        tr.finish(model, done=step / 2)
        tensors = (list(model.parameters()) + tr.state + tr.evid + tr.log_a +
                   tr.beta + [tr.rng.get_state(), torch.get_rng_state()])
        if matched:
            tensors += tr.prev_votes + [tr.snr_rng.get_state()]
        trace.append(([t.detach().clone() for t in tensors],
                      (loss.item(), tr.flips, tr.swaps, tuple(tr.eta_mult))))
    return trace


def _assert_equal(a, b):
    for (ta, ma), (tb, mb) in zip(a, b, strict=True):
        assert ma == mb
        assert len(ta) == len(tb)
        assert all(torch.equal(x, y) for x, y in zip(ta, tb))


def test_matched_seed_determinism():
    _assert_equal(_trace(lab, matched=True), _trace(lab, matched=True))


@pytest.mark.parametrize("ortho,pwm", [(False, False), (True, False), (True, True)])
def test_flags_off_against_battery_b(ortho, pwm):
    # Load immutable parent source, not another invocation of the edited code.
    root = Path(__file__).resolve().parents[1]
    source = subprocess.check_output(
        ["git", "show", f"{BASE}:training/experiments/micro_lab.py"], cwd=root)
    parent = types.ModuleType("battery_b")
    parent.__file__ = str(root / "training/experiments/micro_lab.py")
    exec(compile(source, parent.__file__, "exec"), parent.__dict__)
    _assert_equal(_trace(parent, ortho=ortho, pwm=pwm),
                  _trace(lab, ortho=ortho, pwm=pwm, explicit_off=True))


def test_stationary_counter_statistics():
    # Balanced independent-across-step +/- noise keeps row RMS exactly 1,
    # so BiVote's normalizer passes the known drift/noise through unchanged.
    # Fixed eta, unreachable flip threshold, zero initial evidence isolate
    # the leaky integer counter (including its normal stochastic rounding).
    torch.set_num_threads(1)
    width, mu, eta = 8192, .2, 4.
    sigma = math.sqrt(1 - mu**2)
    model = torch.nn.Module()
    model.linear = lab.QLinear(width, 1)
    model.qlinears = lambda: [model.linear]
    tr = lab.BiVote(model, matched_snr=True, tau=128, eta0=eta,
                    eta_min=eta, total_steps=200)
    tr.evid[0].zero_()
    rng = torch.Generator().manual_seed(811)
    samples = []
    for step in range(200):
        raw = torch.full((1, width), mu - sigma)
        raw[0, torch.randperm(width, generator=rng)[:width // 2]] = mu + sigma
        model.linear.weight.grad = -raw
        tr.finish(model)
        if step >= 150:
            samples.append(tr.evid[0].float() / eta)
    values = torch.cat(samples)
    mean, sd = values.mean().item(), values.std(unbiased=False).item()
    target_mean = mu / (1 - .92)
    target_sd = sigma / math.sqrt(1 - .92**2)
    tolerance = .08
    print(f"200 steps, last 50, counter/eta: mu={mu}, sigma={sigma:.6f}; "
          f"mean target={target_mean:.6f} measured={mean:.6f}; "
          f"SD target={target_sd:.6f} measured={sd:.6f}; tolerance={tolerance:.0%}")
    assert tr.flips == 0
    assert mean == pytest.approx(target_mean, rel=tolerance)
    assert sd == pytest.approx(target_sd, rel=tolerance)


def test_logic_20_step_smoke(monkeypatch):
    torch.set_num_threads(1)
    original = lab.BiVote
    counters = {}

    class ObservedBiVote(original):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            counters["trainer"] = self
            counters["initial"] = [c.clone() for c in self.evid]

    monkeypatch.setattr(lab, "BiVote", ObservedBiVote)
    result = lab.run_cell("logic", "bin-bivote", 20, matched_snr=True)
    tr = counters["trainer"]
    changed = sum(int((a != b).sum()) for a, b in zip(counters["initial"], tr.evid))
    print(f"LOGIC 20 steps: {result}; changed counters={changed}")
    assert result["gamma"] == .98 and result["matched_snr"]
    assert changed > 0 and result["flips"] > 0
    assert math.isfinite(result["final_train_loss"])
