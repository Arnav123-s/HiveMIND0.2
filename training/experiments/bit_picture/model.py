"""Bit-only stored parameters; floating arithmetic is transient, not master weights."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class BitWeight(nn.Module):
    def __init__(self, *shape):
        super().__init__()
        self.register_buffer("bits", torch.randint(0, 2, shape, dtype=torch.uint8))
        self.register_buffer("votes", torch.zeros(shape, dtype=torch.int16))
        self.trainable = True
        self.transient = None

    def weight(self):
        if self.transient is None:
            self.transient = self.bits.float().requires_grad_(self.trainable and torch.is_grad_enabled())
        return self.transient

    def clear(self):
        self.transient = None

    @torch.no_grad()
    def update(self, threshold, check_finite=True):
        w = self.transient
        self.clear()
        if not self.trainable or w is None or w.grad is None:
            return None
        if check_finite and not torch.isfinite(w.grad).all():
            raise FloatingPointError("nonfinite bit gradient")
        # Positive gradient votes for 0, negative gradient votes for 1.
        self.votes.add_(-w.grad.sign().to(torch.int16))
        up = (self.bits == 0) & (self.votes >= threshold)
        down = (self.bits == 1) & (self.votes <= -threshold)
        flips = up | down
        self.bits.bitwise_xor_(flips.to(torch.uint8))
        # Saturate evidence for the current value; reset on a flip.
        self.votes.clamp_(-threshold, threshold)
        self.votes.masked_fill_(flips, 0)
        return flips


def bit_modules(model):
    return [m for m in model.modules() if isinstance(m, BitWeight)]


def binary_gate(x):
    # Hard threshold forward, clipped straight-through derivative backward.
    soft = (x * 0.5 + 0.5).clamp(0, 1)
    hard = (x >= 0).to(x.dtype)
    return hard + (soft - soft.detach())


class Linear(nn.Module):
    def __init__(self, fan_in, fan_out, bit):
        super().__init__()
        self.bit = bit
        self.fan_in = fan_in
        if bit:
            self.storage = BitWeight(fan_out, fan_in)
        else:
            self.storage = nn.Linear(fan_in, fan_out, bias=False)

    def raw(self, x):
        if not self.bit:
            return self.storage(x)
        return F.linear(x, self.storage.weight())

    def binary_input(self, x):
        if not self.bit:
            return self.raw(x)
        # Bipolar correlation computed from 0/1 dot counts; removes the fixed
        # row/column biases of uncentered Bernoulli projections.
        raw = self.raw(x).float()
        return (4 * raw - 2 * x.float().sum(-1, keepdim=True)
                - 2 * self.storage.weight().sum(-1) + self.fan_in) / math.sqrt(self.fan_in)

    def forward(self, x):
        if not self.bit:
            return self.raw(x)
        # Center the learned weights at .5 algebraically, no master weights.
        return (self.raw(x).float() - 0.5 * x.float().sum(-1, keepdim=True)) * (2 / math.sqrt(self.fan_in))


class Block(nn.Module):
    def __init__(self, width, heads, bit, final):
        super().__init__()
        self.heads, self.bit, self.final = heads, bit, final
        self.qkv = Linear(width, width * 3, bit)
        self.out = Linear(width, width, bit)
        self.ff1 = Linear(width, width * 2, bit)
        self.ff2 = Linear(width * 2, width, bit)

    def forward(self, x, valid, causal):
        b, n, w = x.shape
        qkv = self.qkv.binary_input(x) if self.bit else self.qkv(x)
        q, k, v = qkv.view(b, n, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4).unbind()
        mask = valid[:, None, None, :]
        if causal:
            mask = mask & torch.ones(n, n, device=x.device, dtype=torch.bool).tril()
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(b, n, w)
        if self.bit:
            y = binary_gate(y.float())
            h = binary_gate(self.out.binary_input(y) + (2 * x - 1))
            hidden = binary_gate(self.ff1.binary_input(h))
            if self.final:
                return self.ff2.raw(hidden).float()
            return binary_gate(self.ff2.binary_input(hidden) + (2 * h - 1))
        h = F.layer_norm(x + self.out(y), (w,))
        hidden = F.gelu(self.ff1(h))
        if self.final:
            return self.ff2.raw(hidden)
        return F.layer_norm(h + self.ff2(hidden), (w,))


class Encoder(nn.Module):
    def __init__(self, width=256, layers=4, heads=4, bit=True):
        super().__init__()
        self.width, self.bit = width, bit
        self.fan_in = 2 * width
        self.picture_scale = 4 / math.sqrt(self.fan_in) if bit else 1.0
        if bit:
            self.token = BitWeight(256, width)
            self.position = BitWeight(256, width)
        else:
            self.token = nn.Embedding(256, width)
            self.position = nn.Embedding(256, width)
        self.blocks = nn.ModuleList(Block(width, heads, bit, i == layers - 1) for i in range(layers))

    def forward(self, ids, valid, causal=False):
        pos = torch.arange(ids.shape[1], device=ids.device)
        if self.bit:
            token = F.embedding(ids, self.token.weight())
            position = self.position.weight()[pos]
            # Both bits are learnable; XOR is exactly binary and balanced.
            x = token + position - 2 * token * position
        else:
            x = self.token(ids) + self.position(pos)
        for block in self.blocks:
            x = block(x, valid, causal)
        return x

    def centered(self, raw):
        return (raw - self.fan_in / 4) * self.picture_scale if self.bit else raw

    def picture(self, ids, valid):
        raw = self(ids, valid)
        return self.centered((raw * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True))


class Machine(nn.Module):
    def __init__(self, width, layers, heads, bit, objective, predictor=True, frozen=False):
        super().__init__()
        self.encoder = Encoder(width, layers, heads, bit)
        self.predictor = Linear(width, width, bit) if objective == "picture" and predictor else None
        self.head = Linear(width, 256, bit) if objective == "next" else None
        if frozen:
            for module in bit_modules(self.encoder):
                module.trainable = False

    def clear(self):
        for m in bit_modules(self):
            m.clear()


def spread_loss(pictures, directions, lattice_step, frequencies=32):
    """Truncated Epps–Pulley: integral |empirical CF - exp(-t²/2)|² phi(t) dt."""
    directions = F.normalize(directions.float(), dim=0)
    shadow = pictures.float() @ directions
    cap = min(5.0, math.pi / (2 * lattice_step)) if lattice_step > 0 else 5.0
    # Midpoint quadrature, symmetric integrand (factor 2).
    t = (torch.arange(frequencies, device=pictures.device, dtype=torch.float32) + .5) * (cap / frequencies)
    normal = (-t.square() / 2).exp()
    phase = shadow.unsqueeze(-1) * t
    real = phase.cos().mean(0)
    imag = phase.sin().mean(0)
    weights = normal * (2 * cap / frequencies / math.sqrt(2 * math.pi))
    return (((real - normal).square() + imag.square()) * weights).sum(-1).mean(), cap


class Reversions:
    """Count flip events with a full 100-step observation window, each once."""
    def __init__(self, modules, window=100):
        self.window = window
        self.last = [torch.zeros_like(m.bits, dtype=torch.int32) for m in modules]
        self.events = []  # per-step counts, not weight histories
        self.reverted_at = torch.zeros(window + 1, dtype=torch.int64, device=modules[0].bits.device)
        self.eligible = self.reverted = 0

    @torch.no_grad()
    def observe(self, step, flips):
        total = torch.zeros((), device=self.reverted_at.device, dtype=torch.int64)
        for last, flip in zip(self.last, flips):
            if flip is None:
                continue
            prior = last[flip]
            recent = (prior > 0) & (step - prior <= self.window)
            # Reversion credited to original event's step (ring buffer).
            slots = prior[recent].long() % (self.window + 1)
            self.reverted_at.scatter_add_(0, slots, torch.ones_like(slots))
            last[flip] = step
            total += flip.sum()
        self.events.append(int(total))
        mature = step - self.window
        if mature >= 1:
            slot = mature % (self.window + 1)
            self.eligible += self.events[mature - 1]
            self.reverted += int(self.reverted_at[slot])
            self.reverted_at[slot] = 0

    def state_dict(self):
        return dict(last=self.last, events=self.events, reverted_at=self.reverted_at,
                    eligible=self.eligible, reverted=self.reverted)

    def load_state_dict(self, state):
        self.__dict__.update(state)

    def metrics(self):
        return {"flips": sum(self.events), "eligible_flips": self.eligible,
                "reverted_flips": self.reverted,
                "flip_reversion_rate": self.reverted / self.eligible if self.eligible else None}
