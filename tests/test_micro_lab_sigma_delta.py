"""Sigma-delta reset checks; no long seed experiments."""
import hashlib
import subprocess
import types
from pathlib import Path

import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class SingleWeight(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = lab.QLinear(1, 1)

    def qlinears(self):
        return [self.linear]


@pytest.mark.parametrize("bit,sign", [(0, 1), (1, -1)])
@pytest.mark.parametrize("crossing", [64, 77, 127])
def test_real_flip_preserves_residual_and_bounds(bit, sign, crossing):
    model = SingleWeight()
    tr = lab.BiVote(model, gamma=1, eta0=1, eta_min=1, sigma_delta=True)
    tr.state[0].fill_(bit)
    tr.evid[0].fill_(sign * (crossing - 1))
    tr.install()
    model.linear.weight.grad = torch.full_like(model.linear.weight, -sign)
    tr.finish(model)
    assert tr.state[0].item() == 1 - bit
    after = tr.evid[0].item()
    assert after == sign * (32 + crossing - 64)
    assert sign * crossing - after == sign * 32
    assert -127 <= after <= 127
    assert tr.total_flip_count == tr.flips == 1
    assert tr.flip_reversal_rate_4step == 0.0



def test_sigma_delta_records_actual_reversal():
    model = SingleWeight()
    tr = lab.BiVote(model, gamma=1, eta0=1, eta_min=1, sigma_delta=True)
    tr.state[0].zero_()
    for sign in (1, -1):
        tr.evid[0].fill_(sign * 64)
        model.linear.weight.grad = torch.zeros_like(model.linear.weight)
        tr.finish(model)
        assert tr.evid[0].item() == sign * 32
    assert tr.state[0].item() == 0
    assert tr.total_flip_count == tr.flips == 2
    assert tr.flip_reversal_rate_4step == 0.5


@pytest.mark.parametrize("tau", [33, 48, 64, 96, 127])
def test_every_crossing_and_nonflip_stays_in_bounds(tau):
    tr = lab.BiVote(SingleWeight(), tau=tau, sigma_delta=True)
    e = torch.arange(-127, 128, dtype=torch.int16)
    up, dn = e >= tau, e <= -tau
    after = tr._reset(0, e, up, dn, tau)
    assert torch.equal(e - after, (up.short() - dn.short()) * (tau - 32))
    assert after.min() >= -127 and after.max() <= 127
    assert after[e == tau].item() == 32
    assert after[e == -tau].item() == -32
    assert torch.equal(after[~(up | dn)], e[~(up | dn)])


@pytest.mark.parametrize("trainer", ["bin-bivote", "bin-muonbivote"])
@pytest.mark.parametrize("schedule", ["sync", "redblack"])
def test_shipping_treatment(trainer, schedule):
    r = lab.run_cell("add", trainer=trainer, steps=12, bs=8, dim=16,
                     alpha_beta_adamw=True, sigma_delta=True,
                     flip_schedule=schedule, gamma=.98, seed=0)
    assert r["sigma_delta"] is True
    assert r["total_flip_count"] == r["flips"] > 0
    assert 0 <= r["flip_reversal_rate_4step"] <= 1


@pytest.mark.parametrize("flags", [{"stagger": True}, {"servo": True},
                                   {"kawasaki": True}, {"counter_bits": 4},
                                   {"pwm": True}, {"tau": 32}, {"tau": 128}])
def test_conflicting_reset_modes(flags):
    with pytest.raises(ValueError, match="sigma_delta"):
        lab.BiVote(SingleWeight(), sigma_delta=True, **flags)


@pytest.mark.parametrize("trainer", ["ste", "bin-pwm"])
def test_nonshipping_trainer_rejected(trainer):
    with pytest.raises(ValueError, match="sigma_delta"):
        lab.run_cell("add", trainer=trainer, steps=1, sigma_delta=True)


def snapshot_digest(module, trainer, flag, alpha_beta_adamw):
    digest = hashlib.sha256()
    original = module.BiVote

    class Capture(original):
        def finish(self, model, done=0., **kwargs):
            super().finish(model, done, **kwargs)
            for tensor in [*model.parameters(), *self.state, *self.evid,
                           *self.alpha, *self.log_a, *self.beta,
                           self.rng.get_state(), *self._last_flip]:
                digest.update(tensor.detach().numpy().tobytes())

    module.BiVote = Capture
    try:
        result = module.run_cell("add", trainer=trainer, steps=12, bs=8,
                                 dim=16, gamma=.98, tau=64, seed=0,
                                 alpha_beta_adamw=alpha_beta_adamw, **flag)
    finally:
        module.BiVote = original
    result.pop("wall_s")
    assert result["flips"] > 0
    return digest.hexdigest(), result


@pytest.mark.parametrize("trainer", ["bin-bivote", "bin-muonbivote", "bin-pwm"])
@pytest.mark.parametrize("adamw", [False, True])
def test_off_bit_identical_to_parent(trainer, adamw):
    # Load the exact pinned source, not a copy of the new reset.
    source = subprocess.check_output(
        ["git", "show", "a7fb170:training/experiments/micro_lab.py"],
        cwd=Path(__file__).resolve().parents[1], text=True)
    parent = types.ModuleType("micro_lab_parent")
    parent.__file__ = lab.__file__
    exec(compile(source, parent.__file__, "exec"), parent.__dict__)
    expected = snapshot_digest(parent, trainer, {}, adamw)
    assert snapshot_digest(lab, trainer, {}, adamw) == expected
    assert snapshot_digest(lab, trainer, {"sigma_delta": False}, adamw) == expected
