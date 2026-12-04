"""Raw-gradient gating changes only which threshold candidates commit."""
import json
import sys

import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("clamp", ["none", "tau"])
def test_raw_gate_signed_scale_and_ordinary_veto_update(monkeypatch, clamp):
    model = lab.Tiny(d=8, layers=1)
    tr = lab.BiVote(model, gamma=0.98, ortho=True, alpha_beta_adamw=True,
                    raw_grad_gate=True, raw_grad_gate_veto_clamp=clamp)
    # Both flip directions, disagreement, zeros, negative alpha, and zero alpha.
    with torch.no_grad():
        tr.alpha[0][:3] = torch.tensor([0.25, -0.25, 0.0])
        tr.state[0][:] = torch.tensor([0, 0, 0, 1, 1, 1, 0, 1])
        tr.evid[0].zero_()
        tr.evid[0][:3] = torch.tensor([63, 63, 63, -63, -63, -63, 0, 0])
        # Large ordinary counters that are NOT candidates must never be capped.
        tr.state[0][0, 6:] = torch.tensor([1, 0])
        tr.evid[0][0, 6:] = torch.tensor([100, -100])
        tr.install()
    m = tr.layers[0]
    before = tr.state[0].clone()
    tr.begin()
    raw = torch.tensor([-1., 1., 0., 1., -1., 0., -1., 1.]).expand_as(m.weight).clone()
    m.weight.grad = raw.clone()
    transformed = torch.tensor([-1., -1., -1., 1., 1., 1., -1., 1.]).expand_as(raw)
    monkeypatch.setattr(lab, "ns3", lambda g: transformed)
    # Reference ordinary no-flip evidence using identical rounding draws.
    rng = tr.rng.get_state()
    eta = tr.eta0 + (tr.eta_min - tr.eta0) / tr.total
    ordinary = tr._vote_evidence(0, raw, eta)
    tr.rng.set_state(rng)
    expected = torch.zeros_like(before, dtype=torch.bool)
    expected[0, [0, 3]] = True
    expected[1, [1, 4]] = True
    candidates = ((before == 0) & (ordinary >= tr.tau)) | (
        (before == 1) & (ordinary <= -tr.tau))
    assert int(candidates.sum()) == 18

    tr.finish(model)
    assert torch.equal(tr.state[0], torch.where(expected, 1 - before, before))
    veto = candidates & ~expected
    expected_evidence = torch.where(veto, ordinary.clamp(-tr.tau, tr.tau), ordinary) if clamp == "tau" else ordinary
    assert torch.equal(tr.evid[0][~expected], expected_evidence[~expected])
    assert torch.equal(tr.evid[0][expected], (32 * (1 - 2 * before[expected])).short())
    assert torch.equal(m.weight.grad, raw)
    assert tr.raw_grad_stats == {"candidates": 18, "vetoes": 14,
                                 "per_layer_vetoes": [14, 0, 0, 0]}
    assert tr.flips == tr.total_flip_count == 4

    # A veto remains beyond threshold, not pinned/reset. A fresh agreeing
    # gradient can commit it on the next step, even without a new crossing.
    if clamp == "none":
        assert tr.evid[0][0, 1] > tr.tau
        assert tr.evid[0][0, 4] < -tr.tau
    else:
        assert tr.evid[0][0, 1] == tr.tau
        assert tr.evid[0][0, 4] == -tr.tau
    assert tr.evid[0][0, 6] > tr.tau
    assert tr.evid[0][0, 7] < -tr.tau
    tr.begin()
    assert m.weight.grad is None
    m.weight.grad = transformed.clone()
    tr.finish(model)
    assert tr.state[0][0, 1] == 1
    assert tr.state[0][0, 4] == 0
    assert tr.evid[0][0, 1] == 32
    assert tr.evid[0][0, 4] == -32


@pytest.mark.parametrize("schedule", ["sync", "redblack"])
def test_raw_gate_no_extra_training_passes_and_fork(monkeypatch, tmp_path, schedule):
    training_forwards = 0
    original = lab.Tiny.forward

    def forward(self, *args, **kwargs):
        nonlocal training_forwards
        if torch.is_grad_enabled():
            training_forwards += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(lab.Tiny, "forward", forward)
    kwargs = dict(task="add", trainer="bin-muonbivote", steps=8, dim=16, bs=8,
                  gamma=0.98, seed=101, held_n=8, eval_every=4, state_digest=True,
                  flip_schedule=schedule)
    off = lab.run_cell(**kwargs)
    off_forwards = training_forwards
    training_forwards = 0
    assert "raw_grad_gate" not in off
    assert lab.run_cell(**kwargs, raw_grad_gate=False,
                        raw_grad_gate_veto_clamp="tau")["state_digest"] == off["state_digest"]
    training_forwards = 0
    on = lab.run_cell(**kwargs, raw_grad_gate=True)
    assert training_forwards == off_forwards
    stats = on["raw_grad_gate"]
    assert stats["candidates"] > stats["vetoes"] > 0
    assert stats["candidates"] - stats["vetoes"] == on["total_flip_count"]
    assert sum(stats["per_layer_vetoes"]) == stats["vetoes"]
    assert len(stats["per_layer_vetoes"]) == 12
    path = tmp_path / "fork.pt"
    lab.run_cell(**kwargs, raw_grad_gate=True, checkpoint_path=path,
                 checkpoint_step=4, stop_at_checkpoint=True)
    resumed = lab.run_cell(**kwargs, raw_grad_gate=True, resume_from=path)
    assert {k: v for k, v in resumed.items() if k != "wall_s"} == {
        k: v for k, v in on.items() if k != "wall_s"}
    # An old/off checkpoint can be forked with the gate on and no gate state.
    lab.run_cell(**kwargs, checkpoint_path=path, checkpoint_step=4,
                 stop_at_checkpoint=True)
    assert lab.run_cell(**kwargs, resume_from=path)["state_digest"] == off["state_digest"]
    fork = lab.run_cell(**kwargs, raw_grad_gate=True,
                        raw_grad_gate_veto_clamp="tau", resume_from=path)
    assert fork["raw_grad_gate"]["candidates"] > 0
    assert fork["raw_grad_gate_veto_clamp"] == "tau"


@pytest.mark.parametrize("trainer,flags", [
    ("bin-bivote", {}), ("bin-pwm", {}), ("bin-muonbivote", {"kawasaki": True}),
])
def test_raw_gate_incompatible_modes(trainer, flags):
    with pytest.raises(ValueError, match="raw_grad_gate"):
        lab.run_cell("add", trainer, steps=1, raw_grad_gate=True, **flags)


def test_invalid_clamp():
    with pytest.raises(ValueError, match="raw_grad_gate_veto_clamp"):
        lab.run_cell("add", "bin-muonbivote", 1, raw_grad_gate_veto_clamp="reset")


@pytest.mark.parametrize("clamp", ["none", "tau"])
def test_raw_gate_cli(monkeypatch, tmp_path, clamp):
    monkeypatch.setattr(lab, "HERE", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["micro_lab", "--steps", "1",
                                    "--only", "add/bin-muonbivote", "--raw-grad-gate",
                                    "--raw-grad-gate-veto-clamp", clamp])
    original = lab.run_cell

    def small_cell(*args, **kwargs):
        return original(*args, **kwargs, bs=4, dim=8, held_n=8)

    monkeypatch.setattr(lab, "run_cell", small_cell)
    lab.main()
    results = json.loads((tmp_path / "results.json").read_text())
    assert len(results) == 1
    assert "raw_grad_gate" in results[0]
    assert results[0].get("raw_grad_gate_veto_clamp", "none") == clamp
