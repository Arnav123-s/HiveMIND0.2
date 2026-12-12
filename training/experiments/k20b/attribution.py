"""Counterfactuals only. Never part of the primary or training forward."""
import torch
from torch.nn import functional as F

from .. import train


def far_permutation(n):
    """Reverse just slots 1..t-128. Keep null, near and future slots fixed."""
    t = torch.arange(n)
    end = t[:, None] - 128
    return torch.where((t >= 1) & (t <= end), end + 1 - t, t)


class FarShuffle:
    """Present an inference-only view without mutating any trained parameter."""

    def __init__(self, model):
        self.m = model

    def read(self, x):
        q, v = self.m.features(x)
        k = F.pad(q[:, :-1], (0, 0, 1, 0))
        v = F.pad(v[:, 1:], (0, 0, 1, 0))
        scores = 18. * (q @ k.transpose(1, 2))
        future = torch.ones_like(scores, dtype=torch.bool).triu(1)
        p = scores.masked_fill(future, -torch.inf).softmax(-1)
        # A permutation equal to its inverse. Gathering weights instead of
        # materializing B x T x T x D values gives exactly the same dot product.
        return p.gather(2, far_permutation(x.size(1)).expand_as(p)) @ v

    def __call__(self, x):
        m = self.m
        h = m.tok(x)
        rope = train.rotary_tables(x.shape[1], m.d // m.heads, x.device)
        for i, block in enumerate(m.blocks):
            if i == len(m.blocks) - 1:
                h = h + 3. * self.read(x).repeat(1, 1, 2)
            h = block(h, rope)
        return F.linear(m.lnf(h), m.tok.weight)


def reach(model, row):
    """Unscored training row after timing. Count actual far-sensitive adjoints."""
    layers = [*model.blocks[-1].qlinears(), model.memory]
    def gradients(span):
        model.span = span
        loss = train.chunked_margin_gated_loss(model, row[:, :-1], row[:, 1:])[0]
        return torch.autograd.grad(loss, [m.weight for m in layers])
    try:
        full, near = gradients(None), gradients(128)
        return [dict(size=a.numel(), changed=int(((a - b).abs() > 1e-10).sum()),
                     delta_norm=float((a-b).norm())) for a, b in zip(full, near, strict=True)]
    finally:
        model.span = None
