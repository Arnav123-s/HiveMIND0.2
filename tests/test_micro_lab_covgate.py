"""Direct vote gate and pinned-parent compatibility checks."""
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


@pytest.mark.parametrize("cap", [63.99, 60.0])
def test_admission_and_reset(cap):
    tr = lab.CovGate(lab.Tiny(d=8), tau_defer=cap, flip_telemetry=True)
    i = 0
    bits = tr.state[i]
    bits.zero_()
    v = torch.zeros_like(bits)
    v[0, :3] = torch.tensor([75., 75., 70.])
    bits[1, 1] = 1
    v[1, :2] = torch.tensor([75., -70.])
    tr.corr[tr.layers[i]].fill_(1.)
    assert tr._flip_potentials(i, v) is v
    assert torch.equal(v[0, :3], torch.tensor([75., cap, cap]))
    assert torch.equal(v[1, :2], torch.tensor([75., -70.]))
    assert tr.deferred_crossings == 2
    up, dn = (bits == 0) & (v >= 64), (bits == 1) & (v <= -64)
    reset = tr._reset(i, v, up, dn, 64)
    assert torch.equal(reset[0, :3], torch.tensor([32., cap, cap]))
    assert torch.equal(reset[1, :2], torch.tensor([32., -32.]))


def test_row_cap_and_signed_deferral():
    bits = torch.ones(1, 20)
    v = torch.full_like(bits, -70)
    assert lab._covgate_admit(v, bits, torch.eye(20)) == 4
    assert torch.equal(v[0, :16], torch.full((16,), -70.))
    assert torch.equal(v[0, 16:], torch.full((4,), -63.99))


def test_moment_sampling_and_refresh():
    tr = lab.CovGate(lab.Tiny(d=8))
    layer = tr.layers[0]
    n = layer.weight.shape[1]
    assert torch.equal(tr.corr[layer], torch.eye(n))
    x = torch.arange(65 * 2 * n, dtype=torch.float32).reshape(65, 2, n)
    x[-1].fill_(1e9)
    h = x[:64].reshape(-1, n)
    expected = h.T @ h / len(h)
    tr.begin()
    tr._capture_moment(layer, (x,))
    assert torch.equal(tr.moments[layer], expected)
    assert tr.corr[layer].dtype == torch.float32
    assert torch.equal(tr.corr[layer].diagonal(), torch.ones(n))
    cached = tr.corr[layer]
    for s in range(1, 10):
        tr.step_n = s
        tr.begin()
        tr._capture_moment(layer, (x * 2,))
        assert tr.corr[layer] is cached
    tr.step_n = 10
    tr.begin()
    tr._capture_moment(layer, (x * 2,))
    assert torch.equal(tr.moments[layer], expected.clone().mul_(.98).add_(expected * 4, alpha=.02))


def run_capture(module, name, monkeypatch, **kw):
    snapshots = []
    with monkeypatch.context() as patch:
        selected = {"ste": "STE", "bin-expbd": "EXPBD", "bin-covgate": "CovGate"}
        cls_name = selected.get(name, "BiVote" if name in (
            "bin-bivote", "bin-muonbivote", "bin-pwm") else "Vote")
        for cls_name in (cls_name,):
            if not hasattr(module, cls_name):
                continue
            original = getattr(module, cls_name)

            def capture_class(original):
                class Capture(original):
                    def finish(self, model, *args, **kwargs):
                        super().finish(model, *args, **kwargs)
                        tensors = [*model.parameters(), torch.get_rng_state()]
                        for attr in ("state", "evid", "count", "x", "alpha", "beta", "log_a", "log_s"):
                            tensors.extend(getattr(self, attr, []))
                        if hasattr(self, "rng"):
                            tensors.append(self.rng.get_state())
                        snapshots.append(tuple(None if t is None else (t.dtype, t.detach().numpy().tobytes()) for t in tensors))
                return Capture

            patch.setattr(module, cls_name, capture_class(original))
        result = module.run_cell("add", name, 12, dim=8, bs=4, seed=7,
                                 held_seed=42, held_n=4, diagnostics=True, **kw)
    result.pop("wall_s")
    return result, snapshots


def test_identity_is_shipping_stack(monkeypatch):
    expected, baseline = run_capture(lab, "bin-muonbivote", monkeypatch,
                                     gamma=.98, alpha_beta_adamw=True)
    actual, gated = run_capture(lab, "bin-covgate", monkeypatch, covgate_identity=True)
    assert actual.pop("covgate_identity")
    assert actual.pop("tau_defer") == 63.99
    assert actual["diagnostics"].pop("deferred_crossings") == 0
    actual["trainer"] = expected["trainer"]
    assert actual == expected
    assert gated == baseline
    assert actual["flips"] > 0


@pytest.mark.parametrize("name", ["ste", "ternary", "bin-raw", "bin-half",
                                 "bin-center", "bin-routeA", "bin-bivote",
                                 "bin-muonbivote", "bin-pwm", "bin-expbd"])
def test_default_off(name, monkeypatch):
    repo = Path(lab.__file__).resolve().parents[2]
    try:
        source = subprocess.check_output(
            ["git", "show", "a7945f4:training/experiments/micro_lab.py"],
            cwd=repo, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("pinned parent unavailable")
    baseline = types.ModuleType("covgate_parent")
    baseline.__file__ = lab.__file__
    exec(compile(source, baseline.__file__, "exec"), baseline.__dict__)
    assert run_capture(baseline, name, monkeypatch) == run_capture(lab, name, monkeypatch)


def test_telemetry_smoke(monkeypatch):
    def forced(self, i, g, eta):
        return (1 - 2 * self.state[i]) * 75
    monkeypatch.setattr(lab.CovGate, "_vote_evidence", forced)
    result = lab.run_cell("add", "bin-covgate", 12, dim=8, bs=4, seed=7,
                          held_n=4, flip_telemetry=True, tau_defer=60.)
    assert result["flips"] > 0
    assert result["diagnostics"]["deferred_crossings"] > 0
    assert result["diagnostics"]["flips_per_row_per_step"]["max"] <= 16


def test_covgate_unchanged_from_pinned_parent(monkeypatch):
    repo = Path(lab.__file__).resolve().parents[2]
    source = subprocess.check_output(
        ["git", "show", "b86dc08:training/experiments/micro_lab.py"], cwd=repo)
    baseline = types.ModuleType("covgate_direct_parent")
    baseline.__file__ = lab.__file__
    exec(compile(source, baseline.__file__, "exec"), baseline.__dict__)
    kw = dict(flip_telemetry=True, tau_defer=60.)
    assert run_capture(baseline, "bin-covgate", monkeypatch, **kw) == run_capture(
        lab, "bin-covgate", monkeypatch, **kw)


def test_staged_deferral_keeps_votes_and_retries():
    tr = lab.CovGateX(lab.Tiny(d=8), flip_telemetry=True)
    i = 0
    bits = tr.state[i]
    bits.zero_()
    tr.x[i].zero_()
    tr.x[i][0, :3] = 63.
    tr.x[i][1, :2] = torch.tensor([63., -63.])
    bits[1, 1] = 1
    tr.corr[tr.layers[i]].fill_(1.)
    v = torch.zeros_like(bits)
    v[0, :3] = torch.tensor([90., 80., 70.])
    v[1, :2] = torch.tensor([75., -70.])
    saved = v.clone()
    expected = lab._expbd_solve(tr.x[i], v, tr.evid[i], bits,
                                tr.corr[tr.layers[i]])
    x = tr._flip_potentials(i, v)
    assert x.dtype == torch.float32
    assert torch.equal(x, expected)
    assert torch.equal(v, saved)
    assert tr.deferred_crossings == 2
    assert (x[0, :3] >= 64).tolist() == [True, False, False]
    assert (x[1, :2] * torch.tensor([1., -1.]) >= 64).all()
    up, dn = (bits == 0) & (x >= 64), (bits == 1) & (x <= -64)
    bits[up], bits[dn] = 1, 0
    tr.evid[i] = tr._reset(i, v, up, dn, 64)
    assert torch.equal(tr.evid[i][0, :3], torch.tensor([32., 80., 70.]))
    assert tr.x[i][0, 0] == 32.
    assert (tr.x[i][0, 1:3] < 64).all()

    # Real vote update accumulates beyond 64 while the remaining pair
    # competes again. The lower-evidence crossing is still deferred.
    g = torch.zeros_like(bits)
    g[0, 1:3] = -1.
    updated = tr._vote_evidence(i, g, 12.)
    assert updated[0, 2] > tr.evid[i][0, 2] > 64
    x = tr._flip_potentials(i, updated)
    assert x[0, 1] >= 64 > x[0, 2]
    assert updated[0, 2] > 64
    assert tr.deferred_crossings == 3


def test_staged_row_cap_and_telemetry(monkeypatch):
    def forced(self, i, g, eta):
        return (1 - 2 * self.state[i]) * 90

    monkeypatch.setattr(lab.CovGateX, "_vote_evidence", forced)
    result = lab.run_cell("add", trainer="bin-covgate-x", steps=12, dim=8,
                          bs=4, seed=7, held_n=4, flip_telemetry=True)
    assert result["trainer"] == "bin-covgate-x"
    assert result["gamma"] == .98 and result["tau"] == 64
    assert result["flips"] > 0
    assert result["diagnostics"]["deferred_crossings"] > 0
    assert result["diagnostics"]["flips_per_row_per_step"]["max"] <= 16
    assert "tau_defer" not in result
