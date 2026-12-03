"""Focused spine invariants; no full experiment arms."""
import pytest
import torch

from training.experiments import micro_lab as lab


def trainer(p=.125, mode="probe"):
    torch.manual_seed(1234)
    model = lab.Tiny(d=8)
    return lab.BinSpine(model, p=p, selection_mode=mode, seed=0, bs=2,
                        gamma=.98, tau=64, total_steps=550, alpha_beta_adamw=True)


def grads(tr):
    for m in tr.layers:
        m.weight.grad = torch.linspace(-1, 1, m.weight.numel()).reshape_as(m.weight)


def scores(tr):
    return [torch.arange(len(g), dtype=torch.float32) for g in lab.spine_units(tr.model)]


@pytest.mark.parametrize("mode", lab.SPINE_MODES)
def test_frozen_mask_and_matching_budget(mode, monkeypatch):
    tr = trainer(mode=mode)
    monkeypatch.setattr(lab, "_carry_scores", lambda *a: scores(tr))
    tr.step_n = 49
    grads(tr)
    tr.finish(tr.model)
    mask = [m.clone() for m in tr.spine_mask]
    reference = trainer()
    reference.step_n = 50
    reference.select_spine(scores(reference))
    assert tr.mask_stats["weights"] == reference.mask_stats["weights"]
    for _ in range(4):
        grads(tr)
        tr.finish(tr.model)
    assert all(torch.equal(a, b) for a, b in zip(mask, tr.spine_mask))
    with pytest.raises(RuntimeError, match="frozen"):
        tr.select_spine(scores(tr))


@pytest.mark.parametrize("p", lab.SPINE_FRACTIONS)
@pytest.mark.parametrize("mode", ["probe", "coupled-random"])
def test_coupled_units_not_split(p, mode):
    tr = trainer(p, mode)
    tr.step_n = 50
    tr.select_spine(scores(tr))
    for index, group in enumerate(lab.spine_units(tr.model)):
        n = 0
        for unit in group:
            v = lab._unit_vector(tr.spine_mask, unit)
            assert v.all() or not v.any()
            n += int(v.all())
        if 0 < p < 1:
            assert n >= (1 if index % 2 == 0 else 2)


def test_crude_bounds_leak_and_deadzone():
    c = torch.tensor([-7, -2, 0, 2, 7], dtype=torch.int16)
    g = torch.tensor([1., 0., 0., 0., -1.])
    assert lab.crude_evidence(c, g, 7).tolist() == [-7, -2, 0, 2, 7]
    assert lab.crude_evidence(c, g, 8).tolist() == [-7, -1, 0, 1, 7]
    tr = trainer()
    tr.step_n = 50
    tr.select_spine(scores(tr))
    for _ in range(20):
        grads(tr)
        tr.finish(tr.model)
        for c, m in zip(tr.evid, tr.spine_mask):
            assert (c[~m].abs() <= 7).all()


def test_ns3_only_spine(monkeypatch):
    tr = trainer()
    tr.step_n = 50
    tr.select_spine(scores(tr))
    grads(tr)
    before = [c.clone() for c in tr.evid]
    bits = [b.clone() for b in tr.state]
    calls = []
    def poison(g):
        calls.append(g.clone())
        return torch.full_like(g, 1000.)
    monkeypatch.setattr(lab, "ns3", poison)
    tr.finish(tr.model)
    assert len(calls) == sum(bool(m.any()) for m in tr.spine_mask)
    for c, old, m, layer, bit, new_bit in zip(tr.evid, before, tr.spine_mask, tr.layers, bits, tr.state):
        if m.any():
            assert torch.equal(calls.pop(0), layer.weight.grad.masked_fill(~m, 0))
        expected = lab.crude_evidence(old, layer.weight.grad, 51)
        up, dn = (bit == 0) & (expected >= 6), (bit == 1) & (expected <= -6)
        expected = torch.where(up, 3, torch.where(dn, -3, expected))
        assert torch.equal(c[~m], expected[~m])
        assert torch.equal(new_bit[~m], torch.where(up, 1., torch.where(dn, 0., bit))[~m])
    assert any((c[m] != old[m]).any() for c, old, m in zip(tr.evid, before, tr.spine_mask))


def test_carry_classification():
    assert lab.carry_run("999+1") == 3
    assert lab.carry_run("191+19") == 2
    assert lab.carry_run("123+456") == 0


def test_checkpoint_resume_matches_uninterrupted(tmp_path):
    tr = trainer()
    tr.step_n = 48
    grads(tr)
    tr.finish(tr.model)
    # Run the fork with synthetic scores, saving the pre-selection state.
    path = tmp_path / "warmup.pt"
    tr.checkpoint_hook = lambda ckpt: torch.save(ckpt, path)
    tr.fork = lambda: tr.select_spine(scores(tr))
    grads(tr)
    tr.finish(tr.model)
    other = trainer()
    other.restore_warmup(torch.load(path, weights_only=True))
    other.select_spine(scores(other))
    for t in (tr, other):
        grads(t)
        t.finish(t.model)
    assert all(torch.equal(a, b) for a, b in zip(tr.evid, other.evid))
    assert all(torch.equal(a, b) for a, b in zip(tr.state, other.state))
    for a, b in zip(tr.model.parameters(), other.model.parameters()):
        assert torch.equal(a, b)


def test_uniform_clean_matches_shipping_updates():
    tr = trainer(1.0)
    torch.manual_seed(1234)
    model = lab.Tiny(d=8)
    clean = lab.BiVote(model, gamma=.98, tau=64, seed=7, ortho=True,
                       total_steps=550, alpha_beta_adamw=True)
    for t in (tr, clean):
        t.step_n = 49
    for _ in range(3):
        for t in (tr, clean):
            grads(t)
            t.finish(t.model)
        assert all(torch.equal(a, b) for a, b in zip(tr.evid, clean.evid))
        assert all(torch.equal(a, b) for a, b in zip(tr.state, clean.state))
        assert tr.eta_mult == clean.eta_mult
        for a, b in zip(tr.model.parameters(), clean.model.parameters()):
            assert torch.equal(a, b)
