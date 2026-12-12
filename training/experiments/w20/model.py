"""Causal multi-rate Tiny and a learned group-unigram control for S-W20."""

import torch
import torch.nn.functional as F
from torch import nn

from .. import train


class Hourglass(train.Tiny):
    """One fast block, pooled middle blocks, then one fast block at byte rate.

    Use loss() for training. In the hostile control the extra term goes directly
    to logits, so a loss that only reads hidden states would miss the projection.
    """

    def __init__(self, stride, *, hostile=False, layers=3, dim=64, heads=4):
        if type(stride) is not int or stride not in (8, 16):
            raise ValueError("stride must be 8 or 16")
        if layers < 3:
            raise ValueError("need at least three layers for fast, slow, fast")
        super().__init__(layers=layers, dim=dim, heads=heads, rotary=True)
        self.stride, self.hostile = stride, hostile
        if hostile:
            # Draw the full model first so both fast blocks match stock exactly.
            self.omitted_shapes = [
                m.weight.shape for b in self.blocks[1:-1] for m in b.qlinears()
            ]
            del self.blocks[1:-1]
            with torch.random.fork_rng(devices=[]):
                self.bias_head = nn.Linear(dim, train.VOCAB, bias=False)
                nn.init.zeros_(self.bias_head.weight)

    def components(self, x):
        """Return first-block states, consumed group updates and byte RoPE."""
        batch, length = x.shape
        if not 1 <= length <= self.ctx:
            raise ValueError(f"sequence length must be in [1, {self.ctx}]")
        rope = train.rotary_tables(length, self.d // self.heads, x.device)
        h = self.blocks[0](self.tok(x), rope)
        s = self.stride
        # Only a group with at least one following byte can influence a logit.
        groups = (length - 1) // s
        means = h[:, :groups * s].reshape(batch, groups, s, self.d).mean(2)
        if self.hostile:
            return h, self.bias_head(means), rope
        if not groups:
            return h, means, rope
        group_rope = tuple(t[s - 1:groups * s:s] for t in rope)
        slow = means
        for i in range(1, len(self.blocks) - 1):
            slow = self.blocks[i](slow, group_rope)
        return h, slow - means, rope

    def _broadcast(self, delta, length):
        # Byte i receives delta[floor(i / stride) - 1]. Group zero is cold.
        shifted = F.pad(delta, (0, 0, 1, 0))
        return shifted.repeat_interleave(self.stride, dim=1)[:, :length]

    def _decode(self, h, delta, rope):
        return self.lnf(self.blocks[-1](h + self._broadcast(delta, h.size(1)), rope))

    def inject(self, h, delta, rope):
        """Evaluate an intervention on group updates with the fast inputs fixed."""
        if self.hostile:
            fast = self.lnf(self.blocks[-1](h, rope))
            return F.linear(fast, self.tok.weight) + self._broadcast(delta, h.size(1))
        return F.linear(self._decode(h, delta, rope), self.tok.weight)

    def hidden(self, x):
        if self.hostile:
            raise ValueError("use forward() or loss() to include the direct logit bias")
        return self._decode(*self.components(x))

    def forward(self, x):
        return self.inject(*self.components(x))

    next_piece = forward

    def loss(self, x, y):
        if not self.hostile:
            return train.chunked_margin_gated_loss(self, x, y)
        # Stock detached margin gate applied to the *combined* logits. The
        # screen has 1,024 targets, within the stock single chunk of 8,192.
        logits = self(x).flatten(0, 1)
        targets = y.reshape(-1)
        with torch.no_grad():
            valid = targets != -100
            count = valid.sum().clamp(min=1)
            indices = targets.masked_fill(~valid, 0)[:, None]
            true = logits.gather(1, indices).squeeze(1)
            best_other = logits.scatter(1, indices, -torch.inf).amax(1)
            gates = 0.05 + 0.95 * ((5.0 - (true - best_other)) / 3.0).clamp(0, 1)
            gates = gates.masked_fill(~valid, 0)
            rho = max(0.05, min(1.0, (gates.sum() / count).item()))
            scale = max(0.35, min(1.0, rho / 0.25))
        ce = F.cross_entropy(logits, targets, ignore_index=-100, reduction="none")
        return (gates * ce).sum() / count, rho, scale


class _BiasVote(train.BiVote):
    """Keep evidence and rounding draws aligned for the second fast block."""

    def _initial_state(self, weight, gen):
        if len(self.bits) == len(self.model.blocks[0].qlinears()):
            for shape in self.model.omitted_shapes:
                torch.randint(-32, 33, shape, dtype=torch.int16, generator=gen)
        return super()._initial_state(weight, gen)

    def _row_gradients(self, i, g):
        if i == len(self.model.blocks[0].qlinears()):
            for shape in self.model.omitted_shapes:
                torch.rand(shape, generator=self.rng, device=g.device)
        super()._row_gradients(i, g)


def make_trainer(model, seed=7):
    trainer = _BiasVote if getattr(model, "hostile", False) else train.BiVote
    return trainer(model, seed=seed, fast=True)
