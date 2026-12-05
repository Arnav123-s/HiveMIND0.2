"""Focused checks for the opt-in margin-gated MuonBiVote update."""
import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_margin_gate_endpoints_mask_and_detached_loss():
    logits = torch.tensor([[7., 1., 2.], [2., 0., 0.], [0., 4., 0.],
                           [0., 5., 0.], [0., 0., 99.]], requires_grad=True)
    targets = torch.tensor([0, 0, 0, 1, -100])
    loss, gates, rho_t, s_t = lab._margin_gated_loss(
        logits, targets, M_lo=2.0, M_hi=5.0, eps=0.05, rho_0=0.25, s_min=0.35)
    expected = torch.tensor([0.05, 1., 1., 0.05])
    assert torch.equal(gates, expected)
    assert not gates.requires_grad
    assert rho_t == pytest.approx(expected.mean().item())
    assert s_t == 1.
    ce = torch.nn.functional.cross_entropy(logits[:4], targets[:4], reduction="none")
    reference = (expected * ce).sum() / 4
    assert torch.equal(loss, reference)
    actual_grad, = torch.autograd.grad(loss, logits)
    expected_grad, = torch.autograd.grad(reference, logits)
    assert torch.equal(actual_grad, expected_grad)


def test_default_off_bit_identical(monkeypatch):
    snapshots = []

    class Capture(lab.BiVote):
        def finish(self, model, done=0., **kwargs):
            super().finish(model, done, **kwargs)
            tensors = [*model.parameters(), *self.state, *self.evid, self.rng.get_state()]
            snapshots.append(tuple(t.detach().numpy().tobytes() for t in tensors))

    monkeypatch.setattr(lab, "BiVote", Capture)
    kwargs = dict(task="add", trainer_name="bin-muonbivote", steps=8,
                  dim=16, bs=8, gamma=0.98, held_n=16)
    plain = lab.run_cell(**kwargs)
    expected = snapshots.copy()
    snapshots.clear()
    off = lab.run_cell(**kwargs, margin_gate=False)
    assert snapshots == expected
    plain.pop("wall_s")
    off.pop("wall_s")
    assert plain == off


def test_margin_gate_smoke():
    result = lab.run_cell("add", "bin-muonbivote", steps=8, bs=8, dim=16,
                          held_n=16, margin_gate=True, flip_telemetry=True)
    assert result["margin_gate"] is True
    assert result["gamma"] == 0.98
    assert result["tau"] == 64
    assert len(result["margin_history"]) == result["steps"]
    for step, entry in enumerate(result["margin_history"], 1):
        assert entry["step"] == step
        assert 0.05 <= entry["rho_t"] <= 1.
        assert entry["s_t"] == max(0.35, min(1., entry["rho_t"] / 0.25))


def test_margin_scale_after_clip_and_leak(monkeypatch):
    model = lab.Tiny(d=16, layers=1)
    tr = lab.BiVote(model, gamma=0.98, ortho=True)
    tr.margin_scale = 0.35
    tr.evid[0].fill_(30)
    g = torch.zeros_like(tr.evid[0], dtype=torch.float32)
    g[:, 0] = 1.
    monkeypatch.setattr(lab, "ns3", lambda raw: raw)
    state = tr.rng.get_state()
    actual = tr._vote_evidence(0, g, eta=12.)
    gt = (-g / g.square().mean(dim=1, keepdim=True).sqrt()).clamp(-3, 3)
    val = (1 - tr.margin_scale * (1 - tr.gamma)) * tr.evid[0].float() + 12. * (gt * tr.margin_scale)
    floor = val.floor()
    rng = torch.Generator()
    rng.set_state(state)
    expected = floor + (torch.rand(val.shape, generator=rng) < val - floor).float()
    assert torch.equal(actual, expected.to(torch.int16))


def test_margin_gate_low_rho_scale_floor():
    logits = torch.tensor([[6., 0.], [0., 6.]], requires_grad=True)
    _, gates, rho_t, s_t = lab._margin_gated_loss(
        logits, torch.tensor([0, 1]), M_lo=2.0, M_hi=5.0, eps=0.05,
        rho_0=0.25, s_min=0.35)
    assert torch.equal(gates, torch.full_like(gates, 0.05))
    assert rho_t == pytest.approx(0.05)
    assert s_t == 0.35
