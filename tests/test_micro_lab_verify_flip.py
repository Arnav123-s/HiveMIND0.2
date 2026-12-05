"""Verify-flip selection, loss comparison, and train-stream isolation."""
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


class TwoLayers(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([lab.QLinear(3, 1), lab.QLinear(3, 1)])

    def qlinears(self):
        return list(self.layers)


def controlled_step():
    model = TwoLayers()
    tr = lab.BiVote(model, gamma=1, eta0=0, eta_min=0, trace=True)
    tr.state = [torch.tensor([[0., 1., 0.]]), torch.tensor([[0., 1., 1.]])]
    tr.evid = [torch.tensor([[65, -99, 64]], dtype=torch.int16),
               torch.tensor([[100, -70, 127]], dtype=torch.int16)]
    tr.install()
    for layer in model.layers:
        layer.weight.grad = torch.zeros_like(layer.weight)
    return model, tr


def bits(tr):
    return tuple(tuple(s.flatten().tolist()) for s in tr.state)


def test_rank_globally_by_absolute_overshoot_and_cap():
    model, tr = controlled_step()
    probes = []
    def probe():
        start = bits(tr)
        def loss():
            probes.append(bits(tr))
            # Ties in loss are accepted; committed probes are sequential.
            return 0.0
        assert start == bits(tr)
        return loss
    tr.finish(model, verify_probe=probe, verify_k=2)
    assert probes == [((0, 1, 0), (0, 1, 1)),
                      ((0, 1, 0), (1, 1, 1)),  # +100 first (layer 1)
                      ((0, 1, 0), (1, 1, 1)),
                      ((0, 0, 0), (1, 1, 1))]  # -99 second (layer 0)
    # Lower-ranked proposals proceed blind; same-direction +127 is not a proposal.
    assert bits(tr) == ((1, 0, 1), (1, 0, 1))
    assert tr.verify_flip_stats == dict(flips_proposed=5, flips_verified=2,
                                        flips_kept=5, flips_reverted=0)
    assert tr.flips == tr.total_flip_count == 5


def test_revert_restores_both_bit_directions_and_signed_half_tau():
    model, tr = controlled_step()
    # Non-default threshold distinguishes rejection half-tau from kept reset 32.
    tr.effective_tau = tr.tau = 50
    before = bits(tr)
    weights = [m.weight.detach().clone() for m in model.layers]
    pairs = []
    def probe():
        observed = []
        pairs.append(observed)
        def loss():
            observed.append(bits(tr))
            # Check the actual installed model weights match tentative bits.
            for i, m in enumerate(model.layers):
                torch.testing.assert_close(m.weight, tr._alpha(i)[:, None] * tr.state[i] + tr.beta[i][:, None])
            return float(bits(tr) != before)
        return loss
    tr.finish(model, verify_probe=probe, verify_k=5)
    assert all(pair[0] == before and pair[1] != before for pair in pairs)
    assert bits(tr) == before
    assert [e.tolist() for e in tr.evid] == [[[25, -25, 25]], [[25, -25, 127]]]
    for m, w in zip(model.layers, weights):
        torch.testing.assert_close(m.weight, w)
    assert tr.verify_flip_stats == dict(flips_proposed=5, flips_verified=5,
                                        flips_kept=0, flips_reverted=5)
    assert tr.flips == tr.total_flip_count == 0
    assert not any(s.any() for s in tr._seen)


def test_probe_uses_live_training_rng_and_same_batch_for_both_losses(monkeypatch):
    # The held panel and fixed diagnostic loss batch have independent sources.
    # Check training/probe RNG identity and the exact fresh batches presented.
    original = lab.make_batch
    train_rng = random.Random(101)
    expected_batches = []
    captured = []
    forward_batches = []
    original_forward = lab.Tiny.forward
    def make_batch(task, rng, bs):
        batch = original(task, rng, bs)
        if bs in (5, 3):
            expected = original(task, train_rng, bs)
            assert all(torch.equal(a, b) for a, b in zip(batch, expected))
            captured.append((rng, bs, batch[0]))
            if bs == 3:
                expected_batches.append(batch[0])
        return batch
    def forward(self, x, *args, **kwargs):
        if x.shape[0] == 3 and not torch.is_grad_enabled():
            forward_batches.append(x)
        return original_forward(self, x, *args, **kwargs)
    monkeypatch.setattr(lab, "make_batch", make_batch)
    monkeypatch.setattr(lab.Tiny, "forward", forward)
    monkeypatch.setattr(lab, "held_set", lambda *args, **kwargs: [("0+0", "0")])
    result = lab.run_cell("add", "bin-bivote", 3, dim=8, bs=5, seed=101,
                          held_n=1, verify_flip=True, verify_k=2, verify_batch=3, tau=8)
    assert result["flips_verified"] == len(expected_batches) == 6
    assert all(rng is captured[0][0] for rng, _, _ in captured)
    assert len(forward_batches) == 2 * len(expected_batches)
    assert all(a is b is c for a, b, c in zip(forward_batches[::2], forward_batches[1::2], expected_batches))
    assert result["flips_kept"] == result["flips"]
    assert result["flips_proposed"] == result["flips_kept"] + result["flips_reverted"]


def test_zero_cap_and_checkpoint_resume(tmp_path):
    kw = dict(task="add", trainer="bin-muonbivote", steps=4, dim=8, bs=8,
              held_n=4, seed=101, state_digest=True)
    off = lab.run_cell(**kw)
    blind = lab.run_cell(**kw, verify_flip=True, verify_k=0)
    assert blind["flips_proposed"] == blind["flips_kept"] == off["flips"]
    assert blind["flips_verified"] == blind["flips_reverted"] == 0
    kw.update(verify_flip=True, verify_k=2, verify_batch=4)
    full = lab.run_cell(**kw)
    path = tmp_path / "verify.pt"
    lab.run_cell(**kw, checkpoint_path=path, checkpoint_step=2, stop_at_checkpoint=True)
    resumed = lab.run_cell(**kw, resume_from=path)
    assert {k: v for k, v in full.items() if k != "wall_s"} == {
        k: v for k, v in resumed.items() if k != "wall_s"}
