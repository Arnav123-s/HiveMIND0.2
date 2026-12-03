"""Read-only PWM gradient probe, pinned to the canonical a7fb170 trainer."""
import hashlib
import json
import math
import random

import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def capture_run(monkeypatch, **kwargs):
    """Hash every step's training gradients, weights, optimizer and bit state."""
    digest = hashlib.sha256()
    base = lab.BiVote

    def add(t):
        digest.update(t.detach().contiguous().numpy().tobytes())

    class Capture(base):
        def finish(self, model, done=0., **kw):
            for p in model.parameters():
                if p.grad is not None:
                    add(p.grad)
            super().finish(model, done, **kw)
            for t in [*model.parameters(), *self.state, *self.evid, *self._inst_bits,
                      *self.alpha, *self.beta, *self.log_a, self.rng.get_state(),
                      torch.random.get_rng_state()]:
                add(t)
            for group in self.opt.param_groups:
                for p in group["params"]:
                    for _, v in sorted(self.opt.state[p].items()):
                        if isinstance(v, torch.Tensor):
                            add(v)

    with monkeypatch.context() as patch:
        patch.setattr(lab, "BiVote", Capture)
        result = lab.run_cell("add", "bin-pwm", gamma=.98, alpha_beta_adamw=True,
                              seed=0, held_seed=42, held_n=16,
                              steps=600, bs=8, dim=16, **kwargs)
    result.pop("wall_s")
    return result, digest.hexdigest()


def test_flag_off_and_trajectory_unchanged(monkeypatch):
    off, off_digest = capture_run(monkeypatch, pwm_probe=False)
    # Generated with the unmodified a7fb170 micro_lab.py on Torch 2.15.0+cpu.
    assert off_digest == "c0948ddb0b05314a60a10e17b9c2f3508ef225cd52f09fc0837cbb7b6b3f5413"
    assert off["flips"] == 18564
    assert off["final_train_loss"] == 1.8288
    assert "pwm_probe" not in off
    on, on_digest = capture_run(monkeypatch, pwm_probe=True)
    checkpoints = on.pop("pwm_probe")
    assert on == off
    assert on_digest == off_digest
    assert [c["step"] for c in checkpoints] == list(range(100, 521, 30))
    assert all(c["pwm_clock"] == c["step"] - 1 for c in checkpoints)
    for c in checkpoints:
        assert c["preview_flips"] == c["random_flips"] == sum(c["preview_flips_by_layer"])
        assert c["preview_flips"] > 0
        p, r = (c["perturbations"][key] for key in ("pwm", "random"))
        assert c["A_NS3"] == pytest.approx(p["amplification"] / r["amplification"])
        assert c["R_struct"] == pytest.approx(p["after_norm"] / r["after_norm"])
        for d in (p, r):
            assert d["amplification"] == pytest.approx(d["after_norm"] / d["before_norm"])
            assert 0 <= d["untouched_after_norm"] <= d["after_norm"]
            assert 0 <= d["untouched_before_norm"] <= d["before_norm"]
        assert all(math.isfinite(c[k]) for k in ("A_NS3", "R_struct"))
    json.dumps(checkpoints, allow_nan=False)


def test_counterfactual_snapshots_and_zero_denominator(monkeypatch):
    torch.manual_seed(0)
    model = lab.Tiny(d=16)
    tr = lab.BiVote(model, pwm=True, ortho=True, total_steps=600)
    # Force exactly two preview flips in the first layer and none elsewhere.
    tr._inst_bits = [s.clone() for s in tr.state]
    tr._inst_bits[0][0, :2] = 1 - tr._inst_bits[0][0, :2]
    with torch.no_grad():
        for i, m in enumerate(tr.layers):
            m.weight.copy_(tr._alpha(i)[:, None] * tr._inst_bits[i] + tr.beta[i][:, None])
    x, y = lab.make_batch("add", random.Random(0), 8)
    torch.nn.functional.cross_entropy(model(x).reshape(-1, lab.VOCAB), y.flatten()).backward()
    calls = []
    functional_call = torch.func.functional_call

    def capture(model, params, args):
        calls.append([p.detach().clone() for p in params.values()])
        assert args[0] is x
        return functional_call(model, params, args)

    monkeypatch.setattr(torch.func, "functional_call", capture)
    c = lab._pwm_gradient_probe(model, tr, x, y, 100, torch.Generator().manual_seed(0))
    assert c["preview_flips"] == c["random_flips"] == 2
    assert c["untouched_rows"] == c["total_rows"] - 1
    assert len(calls) == 2
    for i, (committed, randomized) in enumerate(zip(*calls)):
        assert torch.equal(committed, tr._alpha(i)[:, None] * tr.state[i] + tr.beta[i][:, None])
        assert int((committed != randomized).sum()) == (2 if i == 0 else 0)
    # No preview flips: all three counterfactuals coincide and ratios are
    # undefined. JSON represents those cases as null (not NaN or infinity).
    tr._inst_bits = [s.clone() for s in tr.state]
    with torch.no_grad():
        for i, m in enumerate(tr.layers):
            m.weight.copy_(tr._alpha(i)[:, None] * tr.state[i] + tr.beta[i][:, None])
    model.zero_grad(set_to_none=True)
    torch.nn.functional.cross_entropy(model(x).reshape(-1, lab.VOCAB), y.flatten()).backward()
    zero = lab._pwm_gradient_probe(model, tr, x, y, 100, torch.Generator().manual_seed(0))
    assert zero["preview_flips"] == zero["random_flips"] == 0
    assert zero["untouched_rows"] == zero["total_rows"]
    assert zero["A_NS3"] is None
    assert zero["R_struct"] is None
    assert zero["spillover_ratio"] is None
    json.dumps(zero, allow_nan=False)
