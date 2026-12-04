"""Deferred-combine checks on synthetic arithmetic and constant votes."""
import hashlib

import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def one_thread():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


class OneLayer(torch.nn.Module):
    def __init__(self, width=8, rows=2):
        super().__init__()
        self.linear = lab.QLinear(width, rows)

    def qlinears(self):
        return [self.linear]


@pytest.mark.parametrize("k", [2, 4])
def test_frozen_window_and_raw_sum(k, monkeypatch):
    torch.manual_seed(0)
    model = OneLayer()
    tr = lab.BiVote(model, ortho=True, gamma=.98, total_steps=k * 2,
                    combine_window=k, alpha_beta_adamw=True)
    seen, original = [], lab.ns3

    def capture(g):
        seen.append(g.clone())
        return original(g)

    monkeypatch.setattr(lab, "ns3", capture)
    def snapshot():
        return [t.detach().clone() for t in
                [*model.parameters(), *tr.state, *tr.evid, *tr.alpha,
                 *tr.beta, tr.rng.get_state()]]
    initial = snapshot()
    for window in range(2):
        expected = torch.zeros_like(model.linear.weight)
        for i in range(k):
            x = torch.arange(8, dtype=torch.float32)[None, :] + i + window
            tr.begin()
            model.linear(x).sum().backward()
            expected += x.expand_as(expected)
            tr.finish(model, done=(window*k+i+1)/(2*k))
            if i < k-1:
                assert len(seen) == window
                assert all(torch.equal(a, b) for a, b in zip(initial, snapshot()))
            else:
                assert len(seen) == window+1
                assert torch.equal(seen[-1], expected)
                assert not torch.equal(initial[3], snapshot()[3])  # alpha (after weight, bits, evidence)
                initial = snapshot()
    assert tr.gamma == pytest.approx(.98**k)
    assert tr.vote_clip == pytest.approx(3*(1-.98**k)/(1-.98))
    assert tr.effective_tau == 64
    assert tr.step_n == 2*k


@pytest.mark.parametrize("k", [2, 4])
def test_reset_only_at_window_boundary(k):
    model = OneLayer(8, 1)
    tr = lab.BiVote(model, ortho=True, gamma=.98, total_steps=k,
                    combine_window=k, eta0=12, eta_min=12,
                    alpha_beta_adamw=True)
    tr.state[0].zero_()
    tr.evid[0].fill_(63)
    tr.install()
    for step in range(k):
        tr.begin()
        (-model.linear(torch.ones(1, 8))).sum().backward()
        tr.finish(model)
        if step < k-1:
            assert torch.all(tr.state[0] == 0)
            assert torch.all(tr.evid[0] == 63)
            assert tr.flips == 0
    assert torch.all(tr.state[0] == 1)
    assert torch.all(tr.evid[0] == 32)
    assert tr.flips == 8


def test_constant_saturated_vote_ceiling_and_first_passage(monkeypatch):
    # Inject a constant post-NS matrix with a saturated positive coordinate.
    # Row RMS normalization makes its first coordinate +8, so both clips
    # engage. This isolates the leaky counter from NS and the flip governor.
    monkeypatch.setattr(lab, "ns3", lambda g: g)
    means = []
    for k in (1, 2):
        model = OneLayer(64, 2048)
        tr = lab.BiVote(model, ortho=True, gamma=.98, total_steps=200,
                        combine_window=k, alpha_beta_adamw=True)
        initial = tr.state[0].clone()
        tr.evid[0].zero_()
        g = torch.zeros_like(model.linear.weight)
        g[:, 0] = -1
        times = torch.zeros(2048)
        # Use the actual stochastic-rounded, clamped evidence path, without
        # flips, to measure leading threshold crossings in microbatch units.
        for step in range(k, 201, k):
            tr.evid[0] = tr._vote_evidence(0, g, eta=1.)
            e = tr.evid[0][:, 0]
            times[(times == 0) & (e >= 64)] = step
        assert torch.equal(initial, tr.state[0])
        assert torch.all(times > 0)
        assert torch.all(tr.evid[0][:, 0] == 127)
        # The UNCLAMPED recurrence's fixed point, not the stored int8 rail.
        ceiling = tr.vote_clip / (1-tr.gamma)
        assert ceiling == pytest.approx(150)
        means.append(times.mean().item())
        print(f"K={k}: theoretical ceiling={ceiling:.6f}, stored={e.float().mean():.6f}, mean crossing={means[-1]:.6f}")
    assert abs(means[1] - means[0]) <= 2  # one K=2 observation interval


@pytest.mark.parametrize("flags", [
    {"combine_window": 3}, {"combine_window": 2, "flip_schedule": "redblack"},
    {"combine_window": 4, "counter_bits": 4},
])
def test_invalid_window(flags):
    with pytest.raises(ValueError, match="combine_window"):
        lab.run_cell("add", "bin-muonbivote", 4, **flags)


def test_incomplete_or_wrong_trainer_window():
    with pytest.raises(ValueError, match="divisible"):
        lab.run_cell("add", "bin-muonbivote", 3, combine_window=2)
    with pytest.raises(ValueError, match="bin-muonbivote"):
        lab.run_cell("add", "bin-bivote", 4, combine_window=2)


@pytest.mark.parametrize("k", [2, 4])
def test_short_cell(k):
    r = lab.run_cell("add", "bin-muonbivote", 8, bs=8, dim=16,
                     seed=0, held_seed=42, held_n=16, gamma=.98,
                     alpha_beta_adamw=True, combine_window=k)
    assert r["window_updates"] == 8//k
    assert r["combine_window"] == k
    assert r["alpha_beta_adamw"]


def test_k1_seeded_parent_golden(monkeypatch):
    # Measured against unmodified a7fb170 (PyTorch 2.15.0+cpu).
    # Keep the default result schema and every step's state byte-identical.
    original, batch, exam = lab.BiVote, lab.make_batch, lab.exact_match
    snapshots, batches, exams = [], [], []

    def digest(tensors):
        h = hashlib.sha256()
        for tensor in tensors:
            h.update(tensor.detach().numpy().tobytes())
        return h.hexdigest()

    class Capture(original):
        def __init__(self, model, **kwargs):
            super().__init__(model, **kwargs)
            self.snapshot()

        def snapshot(self):
            snapshots.append(digest([*self.model.parameters(), *self.state,
                                     *self.evid, *self.alpha, *self.beta,
                                     self.rng.get_state()]))

        def finish(self, model, done=0., **kwargs):
            super().finish(model, done, **kwargs)
            self.snapshot()

    def capture_batch(*args, **kwargs):
        result = batch(*args, **kwargs)
        batches.append(digest(result))
        return result

    def capture_exam(model, held):
        exams.append(hashlib.sha256(repr(held).encode()).hexdigest())
        return exam(model, held)

    monkeypatch.setattr(lab, "BiVote", Capture)
    monkeypatch.setattr(lab, "make_batch", capture_batch)
    monkeypatch.setattr(lab, "exact_match", capture_exam)

    def run(flags):
        snapshots.clear()
        batches.clear()
        exams.clear()
        result = lab.run_cell("add", "bin-muonbivote", 32, bs=16, dim=16,
                              seed=0, held_seed=42, held_n=64, gamma=.98,
                              alpha_beta_adamw=True, **flags)
        result.pop("wall_s")
        return result, snapshots.copy(), batches.copy(), exams.copy()

    a = run({})
    b = run({"combine_window": 1})
    assert a == b
    result, states, batch_hashes, exam_hashes = a
    assert states[0] == "48cc47c6fbe6815d7cdcf1a3a711ec30187e3c2fa993ef47c7f550b7db41da8e"
    assert states[-1] == "4fc331609e516ce1db9ed8a1f128ef8b6da84e4135ba84893714c626dc3f586c"
    assert hashlib.sha256("".join(batch_hashes).encode()).hexdigest() == (
        "7ea7d29e25dcd7304758a797af908458afbb788743ba9db8f3b870bb9e5aa996")
    assert exam_hashes == ["28134fe931f45a0fc6ac91dec813d8207ddbc8250c65acbd72bbbe5125762b3d"]
    assert result["flips"] == 1200
    assert result["final_train_loss"] == 4.588
    assert result["curve"] == [[32, 0.0]]
