"""Raw gradient EMA regression checks."""
import pytest
import torch

from training.experiments import micro_lab as lab


def test_ema_before_ns3(monkeypatch):
    model = lab.Tiny(d=16, layers=1)
    tr = lab.BiVote(model, ortho=True, grad_ema_beta=0.8)
    assert all(torch.count_nonzero(x) == 0 for x in tr.grad_ema)
    observed = []
    monkeypatch.setattr(lab, "ns3", lambda g: observed.append(g.clone()) or g)
    expected = torch.zeros_like(model.qlinears()[0].weight)
    for g in (torch.ones_like(expected), -2 * torch.ones_like(expected)):
        original = g.clone()
        expected = 0.8 * expected + 0.2 * g
        with torch.no_grad():
            tr._vote_evidence(0, g, 12.0)
        torch.testing.assert_close(observed[-1], expected)
        torch.testing.assert_close(tr.grad_ema[0], expected)
        assert torch.equal(g, original)
    assert not hasattr(lab.BiVote(lab.Tiny(d=16, layers=1)), "grad_ema")


@pytest.mark.parametrize("beta", [-0.1, 1.0, float("nan")])
def test_invalid_beta(beta):
    with pytest.raises(ValueError, match="grad_ema_beta"):
        lab.BiVote(lab.Tiny(d=16, layers=1), grad_ema_beta=beta)


def test_ema_checkpoint(tmp_path):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        kw = dict(task="add", trainer="bin-muonbivote", steps=9,
                  bs=8, dim=16, seed=101, held_n=16, state_digest=True,
                  grad_ema_beta=0.8)
        full = lab.run_cell(**kw)
        path = tmp_path / "ema.pt"
        lab.run_cell(**kw, checkpoint_path=path, checkpoint_step=5,
                     stop_at_checkpoint=True)
        resumed = lab.run_cell(**kw, resume_from=path)
        assert resumed["state_digest"] == full["state_digest"]
        with pytest.raises(ValueError, match="configuration"):
            lab.run_cell(**{**kw, "grad_ema_beta": 0.0}, resume_from=path)
    finally:
        torch.set_num_threads(old)
