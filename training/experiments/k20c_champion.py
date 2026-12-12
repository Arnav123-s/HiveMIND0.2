"""Full K20c adapter on the immutable P3b backbone.

Read arithmetic and publication boundary from K26 (c72c064), using the
4d2fed6 lagged head. The stock binary trainer owns every switch. Its
rounding stream and Adam moments are independent of the backbone.
"""
from __future__ import annotations

import hashlib
import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import ondevice as device, train
else:
    import ondevice as device
    import train


def history(features):
    """Four lagged bands, from 4d2fed6 training/experiments/k20b/model.py."""
    return torch.cat([band if i == 0 else F.pad(band, (0, 0, i, 0))[:, :features.size(1)]
                      for i, band in enumerate(features.chunk(4, dim=-1))], dim=-1)


def read_delta(tokens, embedding, weight):
    """K20c. Null slot at zero, key ending at s-1, signed value at s."""
    if tokens.ndim != 2 or not 1 <= tokens.shape[1] <= train.CTX:
        raise ValueError("expected 1..512 input bytes per row")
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


class _Projection(train.QLinear):
    def qlinears(self):
        return [self]


class _HeadVote(train.BiVote):
    def _optimizer(self, groups):
        # Only the two row parameter vectors belong to Adam.
        return device.ClockAdam(groups[1:])


class ReadHead:
    """Keep this adapter outside the 48 frozen projections and their optimizer."""

    def __init__(self, embedding, fixed, seed):
        self.embedding = embedding.detach()
        self.fixed = fixed
        d = self.embedding.size(1)
        # A private initialization leaves the backbone and replay generators alone.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.layer = _Projection(d, d)
        v = _HeadVote(self.layer, seed=seed)
        v.rng.manual_seed(seed ^ 0xA5A5A5A5)
        self.draw = hashlib.sha256(v.bits[0].numpy().tobytes() + v.evid[0].numpy().tobytes()).hexdigest()
        self.alpha, self.beta = v.alpha[0], v.beta[0]
        self.initial = v.alpha_0[0]
        if fixed:
            v.bits[0].copy_(torch.eye(d, dtype=torch.uint8))
            v.install()
            self.layer.requires_grad_(False)
            self._identity = v.bits[0]
            self.alpha.requires_grad_(False)
            self.beta.requires_grad_(False)
        # The fixed path has no live optimizer, evidence or stochastic updates.
        self.vote = None if fixed else v

    @property
    def bits(self):
        return self._identity if self.fixed else self.vote.bits[0]

    def __call__(self, tokens):
        return read_delta(tokens, self.embedding, self.layer.weight)

    @torch.no_grad()
    def serving(self):
        # Cache only committed byte features, never optimizer or mutable state.
        z = F.layer_norm(self.embedding, (self.embedding.size(1),))
        address, gate = self.layer(z).chunk(2, dim=-1)
        left, right = z.chunk(2, dim=-1)
        values = (left + right) * gate.tanh() * .5

        @torch.no_grad()
        def read(data, *, last=False):
            tokens = torch.tensor([list(data)], dtype=torch.long)
            q = F.normalize(history(F.embedding(tokens, address)), dim=-1)
            k = F.pad(q[:, :-1], (0, 0, 1, 0))
            v = F.pad(F.embedding(tokens[:, 1:], values), (0, 0, 1, 0))
            # Use the same reduction at each prefix length for prefill and
            # incremental decode. No suffix, padding or cross-row state.
            start = len(data) - 1 if last else 0
            result = torch.cat([
                F.scaled_dot_product_attention(q[:, None, i:i+1], k[:, None, :i+1],
                                               v[:, None, :i+1], scale=18.)
                for i in range(start, len(data))], dim=2)[0, 0]
            return (3. * torch.cat((result, result), dim=-1)).contiguous().numpy()
        return read

    def reserve(self, tick, count):
        v = self.vote
        if v is None:
            return
        device.checked_u64(v.flips, count * self.bits.numel())
        if v.step_n != tick or any(s["step"].item() != tick for s in v.opt.state.values()):
            raise ValueError("inconsistent K20c clock")

    def learn(self, tick, margin_scale):
        if not self.fixed:
            v = self.vote
            if self.layer.weight.grad is None or v.step_n != tick:
                raise RuntimeError("missing read gradient or out-of-step K20c head")
            v.margin_scale = margin_scale
            v.finish(done=min(tick, 768) / 768)
            self.layer.weight.grad = None

    def state(self):
        # Fixed weights are exactly reconstructible from the bound mode.
        if self.fixed:
            return {}
        v = self.vote
        result = dict(bits=np.packbits(self.bits.numpy(), axis=1, bitorder="big"),
                      fast=v.evid[0].numpy().copy(), governor=np.array(v.eta_mult[0], dtype="<f8"),
                      flips=np.array(v.flips, dtype="<u8"), rng=v.rng.get_state().numpy())
        for name, p in (("alpha", self.alpha), ("beta", self.beta)):
            result[name] = p.detach().numpy().copy()
            for key, value in v.opt.state[p].items():
                result[f"{name}_{key}"] = value.numpy().copy()
        return {"k20c_" + k: a for k, a in result.items()}

    def validate(self, state, tick):
        if self.fixed:
            return
        a, b = state["k20c_alpha"], state["k20c_beta"]
        initial = self.initial.numpy()
        if (np.any((a < .05 * initial) | (a > 8 * initial) | (b < -2 * a) | (b > a))
                or np.any(state["k20c_fast"] == -128)
                or state["k20c_governor"].item() <= 0
                or state["k20c_flips"].item() > tick * self.bits.numel()):
            raise ValueError("invalid K20c evidence, scales or governor")
        for name in ("k20c_alpha", "k20c_beta"):
            if state[name + "_step"].item() != tick or np.any(state[name + "_exp_avg_sq"] < 0):
                raise ValueError("invalid K20c clock or moment")
        torch.Generator().set_state(torch.from_numpy(state["k20c_rng"]))

    @torch.no_grad()
    def restore(self, state, tick):
        if self.fixed:
            return
        v = self.vote
        bits = np.unpackbits(state["k20c_bits"], axis=1, bitorder="big")
        self.bits.copy_(torch.from_numpy(bits))
        v.evid[0].copy_(torch.from_numpy(state["k20c_fast"]))
        v.eta_mult[0] = state["k20c_governor"].item()
        v.step_n, v.flips = tick, state["k20c_flips"].item()
        v.rng.set_state(torch.from_numpy(state["k20c_rng"]))
        for name, p in (("alpha", self.alpha), ("beta", self.beta)):
            p.copy_(torch.from_numpy(state["k20c_" + name]))
            for key, value in v.opt.state[p].items():
                value.copy_(torch.from_numpy(state[f"k20c_{name}_{key}"]))
        self.layer.weight.grad = None
        v.install()
