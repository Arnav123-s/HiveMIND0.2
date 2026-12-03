"""Opt-in flip diagnostics, using only short deterministic unit fixtures."""
import json

import pytest
import torch

from training.experiments import micro_lab as lab


def test_telemetry_summary():
    t = lab.FlipTelemetry()
    t.start(3.)
    old = torch.tensor([[0., 1.], [2., 3.]])
    t.record(0, torch.tensor([True, False]), old, old * torch.tensor([2., 1.]))
    t.start(2.)
    t.record(0, torch.tensor([False, True]), old, old * torch.tensor([1., 3.]))
    s = t.summary()
    assert s["steps"][0]["layers"][0]["flipped_rows"] == [0]
    assert s["steps"][0]["layers"][0]["mean_jump"] == [1., 0.]
    assert s["steps"][0]["next_loss_change"] == -1.
    assert s["steps"][1]["next_loss_change"] is None
    assert s["flipped"]["mean_variance_jump"] == 5.5
    assert s["unflipped"]["mean_variance_jump"] == 0.
    assert s["flipped"]["mean_loss_change"] == s["unflipped"]["mean_loss_change"] == -1.
    json.dumps(s, allow_nan=False)


def test_telemetry_is_observational(monkeypatch):
    torch.set_num_threads(1)
    snapshots = []

    class Capture(lab.BiVote):
        def finish(self, model, **kwargs):
            super().finish(model, **kwargs)
            tensors = [*model.parameters(), *self.state, *self.evid,
                       *self.log_a, *self.beta, self.rng.get_state()]
            snapshots.append(tuple(t.detach().numpy().tobytes() for t in tensors))

    monkeypatch.setattr(lab, "BiVote", Capture)
    kwargs = dict(task="add", trainer="bin-muonbivote", steps=3,
                  bs=4, dim=16, tau=8, held_n=4, seed=12)
    baseline = lab.run_cell(**kwargs)
    expected = snapshots.copy()
    for enabled in (False, True):
        snapshots.clear()
        result = lab.run_cell(**kwargs, flip_telemetry=enabled, moment_matching=False, mm_damp=1.0)
        assert snapshots == expected
        if enabled:
            telemetry = result.pop("flip_telemetry")
            assert len(telemetry["steps"]) == 3
            assert telemetry["flipped"]["row_count"] > 0
            assert telemetry["unflipped"]["mean_variance_jump"] == 0.
            json.dumps(telemetry, allow_nan=False)
        assert {k: v for k, v in result.items() if k != "wall_s"} == {
            k: v for k, v in baseline.items() if k != "wall_s"}


class OneLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = lab.QLinear(3, 2)

    def qlinears(self):
        return [self.linear]


@pytest.mark.parametrize("direct_alpha", [False, True])
def test_post_flip_actual_moments_and_only_flipped_rows(direct_alpha):
    # Construct independent u_old and sum(x)=v with nonzero means. The
    # flipped row has u_new = 2*u_old + v/4, so a feasible positive-alpha
    # exact solution is alpha_old/2, beta_old-alpha_old/8.
    u = torch.tensor([1., 3., -2., 5., 0.])
    v = torch.tensor([2., -1., 4., 3., 6.])
    x2 = u + v / 4
    x = torch.stack((u, x2, v - u - x2), dim=1)
    def run(enabled, damp=1.):
        torch.manual_seed(123)
        model = OneLayer()
        tr = lab.BiVote(model, gamma=1, eta0=0, eta_min=0,
                        alpha_beta_adamw=direct_alpha, moment_matching=enabled,
                        mm_damp=damp)
        tr.state[0].copy_(torch.tensor([[1., 0., 0.], [0., 1., 1.]]))
        tr.evid[0].zero_()
        tr.evid[0][0, 1] = 64
        tr.install()
        tr.begin()
        old = model.linear(x)
        # Nonzero ordinary alpha/beta gradients; correction is applied after
        # AdamW and its clamps, just before installing the changed weights.
        old.sum().backward()
        tr.finish(model)
        return tr, old.detach(), model.linear(x).detach()

    baseline, old, raw = run(False)
    treated, _, new = run(True)
    damped, _, _ = run(True, .25)
    zero, _, _ = run(True, 0.)
    assert treated.flips == baseline.flips == 1
    assert torch.equal(treated.state[0], baseline.state[0])
    assert torch.equal(treated.evid[0], baseline.evid[0])
    assert torch.equal(treated.rng.get_state(), baseline.rng.get_state())
    assert torch.equal(treated._alpha(0)[1:], baseline._alpha(0)[1:])
    assert torch.equal(treated.beta[0][1:], baseline.beta[0][1:])
    assert torch.equal(new[:, 1], raw[:, 1])
    assert not torch.allclose(raw[:, 0], old[:, 0])
    torch.testing.assert_close(new[:, 0].mean(), old[:, 0].mean(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(new[:, 0].std(unbiased=False),
                               old[:, 0].std(unbiased=False), atol=1e-6, rtol=1e-6)
    for plain, projected, partial, no_op in (
        (baseline._alpha(0), treated._alpha(0), damped._alpha(0), zero._alpha(0)),
        (baseline.beta[0], treated.beta[0], damped.beta[0], zero.beta[0]),
    ):
        torch.testing.assert_close(partial, .75 * plain + .25 * projected)
        assert torch.equal(no_op, plain)


def test_moment_projection_infeasible():
    # After the flip all bits are zero and inputs sum to zero identically.
    # No choice of beta or alpha can restore a nonzero variance.
    x = torch.tensor([[1., -1.], [-2., 2.], [3., -3.]])
    bits = torch.zeros(1, 2)
    alpha, beta = torch.tensor([1.]), torch.tensor([-.5])
    a, b, valid = lab._project_row_moments(x, bits, x[:, :1], alpha, beta)
    assert not valid.any()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()


def test_moment_projection_zero_mean():
    x = torch.tensor([[1., -1.], [-1., 1.], [2., -2.], [-2., 2.]])
    bits = torch.tensor([[0., 1.]])
    alpha, beta = torch.tensor([1.]), torch.tensor([-.5])
    old = x[:, :1] * 2.
    a, b, valid = lab._project_row_moments(x, bits, old, alpha, beta)
    assert valid.item()
    new = torch.nn.functional.linear(x, a[:, None] * bits + b[:, None])
    torch.testing.assert_close(new.mean(0), old.mean(0))
    torch.testing.assert_close(new.std(0, unbiased=False), old.std(0, unbiased=False))


@pytest.mark.parametrize("kwargs", [
    {"mm_damp": -0.1}, {"mm_damp": 1.1}, {"mm_damp": float("nan")},
    {"moment_matching": True, "pwm": True},
    {"moment_matching": True, "flip_schedule": "redblack"},
])
def test_invalid_moment_matching_flags(kwargs):
    with pytest.raises(ValueError):
        lab.BiVote(OneLayer(), **kwargs)


def test_rank_one_projection():
    x = torch.tensor([[1., 1.], [2., 2.], [3., 3.]])
    bits = torch.tensor([[1., 0.]])
    old = 3. * x[:, :1]
    a, b, valid = lab._project_row_moments(
        x, bits, old, torch.tensor([1.]), torch.tensor([.5]))
    assert valid.item()
    actual = torch.nn.functional.linear(x, a[:, None] * bits + b[:, None])
    torch.testing.assert_close(actual, old)


def test_run_cell_matching_and_telemetry():
    result = lab.run_cell("add", "bin-muonbivote", 2, bs=4, dim=16,
                          tau=8, held_n=4, seed=12, alpha_beta_adamw=True,
                          flip_telemetry=True, moment_matching=True, mm_damp=.5)
    assert result["moment_matching"] is True
    assert result["mm_damp"] == .5
    assert result["flip_telemetry"]["flipped"]["row_count"] > 0
    json.dumps(result, allow_nan=False)
