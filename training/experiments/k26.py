"""CPU adapters for the frozen P3b boundary.

The Core interface always exposes exactly the original 48 projections. The
caller opts into additional state at store creation, never by importing this
module. No research optimizer, extra ticks, micro checkpoints or global flags.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import train
else:
    import train

# HMB_CORE_MODULE interface. The same implementation handles both flag settings.
Tiny, SequentialBatches = train.Tiny, train.SequentialBatches
QLinear = train.QLinear
CTX, VOCAB, LOCKED = train.CTX, train.VOCAB, train.LOCKED
rotary_tables = train.rotary_tables
chunked_margin_gated_loss = train.chunked_margin_gated_loss
margin_loss_from_hidden = train.margin_loss_from_hidden


def history(features):
    """Four lagged bands, from 4d2fed6 training/experiments/k20b/model.py."""
    return torch.cat([band if i == 0 else F.pad(band, (0, 0, i, 0))[:, :features.size(1)]
                      for i, band in enumerate(features.chunk(4, dim=-1))], dim=-1)


def read_delta(tokens, embedding, weight):
    """K20c. Null slot at zero, key ending at s-1, signed value at s."""
    z = F.layer_norm(embedding, (embedding.size(1),))
    address, gate = F.linear(z, weight).chunk(2, dim=-1)
    q = F.normalize(history(F.embedding(tokens, address)), dim=-1)
    left, right = z.chunk(2, dim=-1)
    v = F.embedding(tokens, (left + right) * gate.tanh() * 0.5)
    k = F.pad(q[:, :-1], (0, 0, 1, 0))
    v = F.pad(v[:, 1:], (0, 0, 1, 0))
    recall = F.scaled_dot_product_attention(
        q[:, None], k[:, None], v[:, None], is_causal=True, scale=18.)[:, 0]
    return 3. * torch.cat((recall, recall), dim=-1)


def _round(x, generator):
    low = x.floor()
    return low + (torch.rand(x.shape, generator=generator) < x - low).float()


def signed_proposal(f, q, proposal, generator):
    """bf153b2 k24/vote.py treatment. Both proposals see the OLD evidence."""
    delta = q.float().mul_(1 / 256).sub_(f)
    proposal = proposal.add(delta, alpha=1 / 128)
    raw = delta.mul_(-256 / 128).add_(q)
    q.copy_(_round(raw, generator))
    return proposal


class Votes:
    """BiVote on a fixed, evenly spaced subset of columns of the full NS-3 vote."""

    def __init__(self, name, bits, width, seed, signed):
        self.name = name
        self.columns = torch.arange(width) * bits.size(1) // width
        self.bits = bits[:, self.columns].clone()
        self.fast = torch.randint(-32, 33, self.bits.shape, dtype=torch.int16,
                                  generator=torch.Generator().manual_seed(seed)).to(torch.int8)
        self.slow = torch.zeros_like(self.fast, dtype=torch.int16) if signed else None
        self.governor = torch.ones((), dtype=torch.float64)
        self.flips = torch.zeros((), dtype=torch.uint64)

    def tensors(self):
        for field in ("bits", "fast", "slow", "governor", "flips"):
            t = getattr(self, field)
            if t is not None:
                yield f"{self.name}_{field}", t

    @torch.no_grad()
    def vote(self, grad, scale, progress, fast_rng, slow_rng=None):
        vote = train.ns3(grad)
        rms = vote.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
        g = (-vote[:, self.columns] / rms).clamp(-3, 3)
        eta = 12. - 10.5 * min(progress, 1.)
        proposal = ((1 - scale * (1 - .98)) * self.fast.float()
                    + eta * self.governor.item() * (g * scale))
        if self.slow is not None:
            proposal = signed_proposal(self.fast, self.slow, proposal, slow_rng)
        e = _round(proposal, fast_rng).clamp(-127, 127).to(torch.int8)
        up = (self.bits == 0) & (e >= 64)
        down = (self.bits == 1) & (e <= -64)
        count = int((up | down).sum())
        self.bits[up], self.bits[down] = 1, 0
        # Only the fast counter resets. q survives every crossing.
        self.fast.copy_(e.masked_fill_(up, 32).masked_fill_(down, -32))
        self.flips.fill_(self.flips.item() + count)
        rate = count / e.numel()
        if rate > .015:
            self.governor.mul_(.85)
        elif rate < .00001 and progress > .2:
            self.governor.mul_(1.05)


class ReadHead:
    """Full-width binary head. Immutable columns regenerate from a private seed."""

    def __init__(self, embedding, optimizer):
        d = embedding.shape[1]
        self.embedding = embedding.detach()
        self.bits = (torch.randn((d, d), generator=torch.Generator().manual_seed(7)) > 0).byte()
        self.votes = Votes("k20c", self.bits, 16, 7, False)
        self.weight = torch.empty(d, d, requires_grad=True)
        self.initial = torch.full((d,), math.log(2. / math.sqrt(d))).exp()
        self.alpha, self.beta = self.initial.clone(), torch.full((d,), -1. / math.sqrt(d))
        self.opt = optimizer([dict(params=[self.alpha, self.beta], lr=.015 * self.initial[0].item(),
                                   betas=(.9, .99), weight_decay=0.)])
        self.install()

    @torch.no_grad()
    def install(self):
        self.bits[:, self.votes.columns] = self.votes.bits
        self.weight.copy_(self.alpha[:, None] * self.bits + self.beta[:, None])
        self.weight.grad = None

    def tensors(self):
        for name, t in (("k20c_alpha", self.alpha), ("k20c_beta", self.beta)):
            yield name, t
            for key, moment in self.opt.state[t].items():
                yield name + "_" + key, moment

    def __call__(self, tokens):
        return read_delta(tokens, self.embedding, self.weight)

    def serving(self):
        # Do not allow an uncommitted update to leak into a live engine.
        embedding, weight = self.embedding, self.weight.detach().clone()

        @torch.no_grad()
        def read(data):
            tokens = torch.tensor([list(data)], dtype=torch.long)
            return read_delta(tokens, embedding, weight)[0].contiguous().numpy()
        return read

    @torch.no_grad()
    def learn(self, tick, scale, rng):
        grad = self.weight.grad
        self.alpha.grad = (grad * self.bits).sum(1)
        self.beta.grad = grad.sum(1)
        self.votes.vote(grad, scale, min(tick, 768) / 768, rng)
        self.opt.step()
        self.alpha.clamp_(min=.05 * self.initial, max=8 * self.initial)
        self.beta.clamp_(min=-2 * self.alpha, max=self.alpha)
        self.install()


class Adapters:
    """One shared tick per 128-target window and separate RNG streams."""

    def __init__(self, embedding, bits, k20c, k24, optimizer):
        self.head = None
        self.shadow = []
        self.generators = {}
        if k20c:
            self.head = ReadHead(embedding, optimizer)
            self.generators["k20c_rng"] = torch.Generator().manual_seed(7 ^ 0xA5A5A5A5)
        if k24:
            # K24 cannot flip deployed bits in sw9-2. Retain signed proposals
            # for two columns per active row, using the actual matrix gradients.
            self.shadow = [Votes(f"k24_{i}", b, 2, 7 + i, True)
                           for i, b in enumerate(bits[1:], 45)]
            self.generators["k24_rng"] = torch.Generator().manual_seed(8)
            self.generators["k24_slow_rng"] = torch.Generator().manual_seed(9)

    @property
    def votes(self):
        return ([self.head.votes] if self.head else []) + self.shadow

    def tensors(self):
        for votes in self.votes:
            yield from votes.tensors()
        if self.head:
            yield from self.head.tensors()

    def reserve(self, tick, steps, check):
        for bank in self.votes:
            check(bank.flips.item(), steps * bank.bits.numel())
        if self.head:
            for state in self.head.opt.state.values():
                if state["step"].item() != tick:
                    raise ValueError("inconsistent head clock")
                check(tick, steps)

    def validate(self, state, tick):
        for bank in self.votes:
            n = bank.name
            if (np.any(state[n + "_bits"] > 1) or np.any(state[n + "_fast"] < -127)
                    or state[n + "_governor"].item() <= 0
                    or state[n + "_flips"].item() > tick * bank.bits.numel()
                    or (bank.slow is not None and
                        np.any(np.abs(state[n + "_slow"].astype(np.int32)) > 127 * 256))):
                raise ValueError("invalid signed or binary evidence")
        if self.head:
            a, b = state["k20c_alpha"], state["k20c_beta"]
            init = self.head.initial.numpy()
            if np.any((a < .05 * init) | (a > 8 * init) | (b < -2 * a) | (b > a)):
                raise ValueError("invalid read scales")
            for name in ("k20c_alpha", "k20c_beta"):
                if state[name + "_step"].item() != tick or np.any(state[name + "_exp_avg_sq"] < 0):
                    raise ValueError("invalid read clock or moment")

    def learn(self, update, tick):
        if self.head:
            self.head.learn(tick, update.margin_scale, self.generators["k20c_rng"])
        for bank, layer in zip(self.shadow, update.layers[1:]):
            bank.vote(layer.weight.grad, update.margin_scale, min(tick, 416) / 416,
                      self.generators["k24_rng"], self.generators["k24_slow_rng"])
