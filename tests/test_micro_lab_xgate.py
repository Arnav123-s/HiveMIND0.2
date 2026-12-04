"""Cross-layer threshold gate regression tests."""
import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_preview_commit_and_no_flip_counter(monkeypatch):
    monkeypatch.setattr(lab, "ns3", lambda g: g)
    torch.manual_seed(101)
    model = lab.Tiny(d=16, layers=1)
    tr = lab.BiVote(model, ortho=True, gamma=.98, total_steps=100,
                    xgate=True, xgate_d0=-1, xgate_mult=1.25)
    # Three coherent layers; layer 0 has predominantly opposing evidence
    # but the first column has enough evidence to be a plain candidate.
    for i, layer in enumerate(tr.layers):
        tr.state[i].zero_()
        tr.evid[i].fill_(-60 if i == 0 else 60)
        tr.evid[i][:, 0] = 60
        layer.weight.grad = -torch.ones_like(layer.weight)
    rng = torch.Generator()
    rng.set_state(tr.rng.get_state())
    eta = tr.eta0 + (tr.eta_min - tr.eta0) / tr.total
    expected = [tr._vote_evidence(i, m.weight.grad, eta, rng=rng)
                for i, m in enumerate(tr.layers)]
    tr.finish(model)
    assert torch.equal(tr.rng.get_state(), rng.get_state())
    assert tr.xgate_fired == 1
    assert tr.xgate_deferred == [tr.state[0].shape[0], 0, 0, 0]
    assert torch.equal(tr.evid[0], expected[0])
    assert not tr.state[0].any()
    assert all(s.all() for s in tr.state[1:])
    assert all((e == 32).all() for e in tr.evid[1:])


def test_static_no_coherence_and_validation(monkeypatch):
    model = lab.Tiny(d=16, layers=1)
    tr = lab.BiVote(model, gamma=.98, static_tau_mult=[1.25, 1, 1, 1],
                    total_steps=100)
    monkeypatch.setattr(lab.F, "cosine_similarity",
                        lambda *a, **k: pytest.fail("unexpected coherence"))
    for i, layer in enumerate(tr.layers):
        tr.state[i].zero_()
        tr.evid[i].fill_(60)
        layer.weight.grad = -torch.ones_like(layer.weight)
    tr.finish(model)
    assert not tr.state[0].any()
    assert all(s.all() for s in tr.state[1:])
    with pytest.raises(ValueError, match="static_tau_mult"):
        lab.BiVote(model, static_tau_mult=[1])


def test_no_fire_and_resume(tmp_path):
    kw = dict(task="add", trainer="bin-muonbivote", steps=8, bs=8,
              dim=16, gamma=.98, seed=101, held_n=8)
    plain = lab.run_cell(**kw)
    gated = lab.run_cell(**kw, xgate=True, xgate_d0=2)
    assert gated.pop("xgate") == {"fraction_fired": 0., "deferred_candidates": [0]*12}
    plain.pop("wall_s")
    gated.pop("wall_s")
    assert plain == gated
    kw.update(xgate=True, xgate_d0=-1, state_digest=True)
    full = lab.run_cell(**kw)
    path = tmp_path / "gate.pt"
    lab.run_cell(**kw, checkpoint_path=path, checkpoint_step=4, stop_at_checkpoint=True)
    resumed = lab.run_cell(**kw, resume_from=path)
    assert full["state_digest"] == resumed["state_digest"]
    assert full["xgate"] == resumed["xgate"]
