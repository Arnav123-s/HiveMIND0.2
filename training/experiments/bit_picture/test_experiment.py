import math
import numpy as np
import torch

from .model import Machine, BitWeight, Reversions, bit_modules, spread_loss
from .metrics import evaluate
from .data import bigrams, overlap_slice


def test_binary_encoder_votes_and_both_views():
    torch.manual_seed(1)
    m = Machine(16, 4, 4, True, "picture")
    assert not list(m.parameters())
    x = torch.randint(256, (3, 9))
    valid = torch.ones_like(x, dtype=torch.bool)
    raw = m.encoder(x, valid)
    assert torch.equal(raw, raw.round())
    a = m.encoder.picture(x, valid)
    b = m.encoder.picture(x.flip(1), valid)
    a.retain_grad()
    b.retain_grad()
    loss = (m.predictor(a) - b).square().mean()
    loss.backward()
    assert a.grad.abs().sum() > 0 and b.grad.abs().sum() > 0
    for mod in bit_modules(m):
        mod.update(1)
        assert mod.bits.dtype == torch.uint8 and mod.votes.dtype == torch.int16
        assert mod.transient is None and (mod.bits <= 1).all()
    assert all(not t.is_floating_point() for t in m.state_dict().values())


def test_vote_direction_and_reversions():
    m = BitWeight(2)
    m.bits[:] = torch.tensor([0, 1])
    tracker = Reversions([m], window=2)
    def vote(grad, step):
        (m.weight() * torch.tensor(grad)).sum().backward()
        flip = m.update(1)
        tracker.observe(step, [flip])
    vote([-1., 1.], 1)
    assert m.bits.tolist() == [1, 0]
    vote([1., 0.], 2)
    assert m.bits.tolist() == [0, 0]
    vote([0., 0.], 3)
    assert tracker.metrics() == dict(flips=3, eligible_flips=2, reverted_flips=1, flip_reversion_rate=.5)


def test_spread_and_cap():
    torch.manual_seed(2)
    x = torch.randn(4096, 8, requires_grad=True)
    dirs = torch.randn(8, 32)
    normal, cap = spread_loss(x, dirs, 0, 64)
    collapsed, capped = spread_loss(torch.zeros_like(x), dirs, 2., 64)
    assert cap == 5 and capped == math.pi / 4
    assert 0 <= normal < collapsed
    normal.backward()
    assert torch.isfinite(x.grad).all()


def test_causal_no_future_leak_and_frozen():
    torch.manual_seed(3)
    m = Machine(16, 4, 4, True, "picture", frozen=True)
    x = torch.randint(256, (2, 9))
    valid = torch.ones_like(x, dtype=torch.bool)
    y = x.clone()
    y[:, 5:] = (y[:, 5:] + 1) % 256
    assert torch.equal(m.encoder(x, valid, causal=True)[:, :5], m.encoder(y, valid, causal=True)[:, :5])
    before = [mod.bits.clone() for mod in bit_modules(m.encoder)]
    m.predictor(m.encoder.picture(x, valid)).square().mean().backward()
    for mod in bit_modules(m):
        mod.update(1)
    assert all(torch.equal(old, mod.bits) for old, mod in zip(before, bit_modules(m.encoder)))


def test_metrics():
    full = np.repeat(np.eye(2, dtype=np.float32), 6, axis=0)
    labels = np.repeat([0, 1], 6)
    retrieval = np.arange(12)
    result = evaluate(full, np.eye(12), np.eye(12), labels, retrieval, 2, "cpu")
    assert result["category_purity_5nn"] == 1
    assert result["retrieval_recall_at_5"] == 1
    assert abs(result["normalized_effective_rank"] - 1) < 1e-8
    low = bigrams(np.array([1, 2, 3]))
    high = bigrams(np.array([7, 8, 9]))
    order, overlap = overlap_slice([low, low], [low, high])
    assert order.tolist() == [1] and overlap[1] == 0
