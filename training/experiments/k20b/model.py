"""One learned, causal, lagged attention head on the binary chassis."""
import math

import torch
from torch.nn import functional as F

from .. import train


def history(features):
    """Four independently projected bands, with zero history at row start."""
    return torch.cat([band if i == 0 else F.pad(band, (0, 0, i, 0))[:, :features.size(1)]
                      for i, band in enumerate(features.chunk(4, dim=-1))], dim=-1)


class Induction(train.Tiny):
    """An extra binary projection makes both the address and the signed value gate.

    Slot s holds a key ending at s-1 and a gated feature of input s. At t we
    have only slots s <= t. Insert the read before the last complete block.
    """
    def __init__(self, layers, dim):
        super().__init__(layers, dim)
        self.memory = train.QLinear(dim, dim)
        self.span = None  # diagnostics only

    def features(self, tokens):
        z = F.layer_norm(self.tok.weight, (self.d,))
        address, gate = self.memory(z).chunk(2, dim=-1)
        q = F.normalize(history(F.embedding(tokens, address)), dim=-1)
        left, right = z.chunk(2, dim=-1)
        v = F.embedding(tokens, (left + right) * gate.tanh() * 0.5)
        return q, v

    def read(self, tokens):
        q, v = self.features(tokens)
        # slot zero is a null with no predecessor
        k = F.pad(q[:, :-1], (0, 0, 1, 0))
        v = F.pad(v[:, 1:], (0, 0, 1, 0))
        mask = None
        if self.span is not None:
            i = torch.arange(tokens.size(1))
            age = i[:, None] - i
            mask = (age >= 0) & (age < self.span)
            mask[:, 0] = True  # The null slot has no age.
        return F.scaled_dot_product_attention(
            q[:, None], k[:, None], v[:, None], attn_mask=mask,
            is_causal=mask is None, scale=18.)[:, 0]

    def hidden(self, x):
        if not 1 <= x.size(1) <= self.ctx:
            raise ValueError("expected 1..512 bytes per row")
        h = self.tok(x)
        rope = train.rotary_tables(x.size(1), self.d // self.heads, x.device)
        for i, block in enumerate(self.blocks):
            if i == len(self.blocks) - 1 and self.span != 0:
                recall = self.read(x)
                h = h + 3. * torch.cat((recall, recall), dim=-1)
            h = block(h, rope)
        return self.lnf(h)


def start(seed, treated, *, full=False):
    from .clocks import Trainer
    torch.manual_seed(seed)
    shape = (12, 768) if full else (4, 128)
    model = (Induction if treated else train.Tiny)(*shape)
    trainer = Trainer(model, seed=seed, extra=treated, fast_sync=True, fast_ns3=True)
    return model, trainer


def update(model, trainer, w, i):
    loss, _, trainer.margin_scale = train.chunked_margin_gated_loss(model, w[:, :-1], w[:, 1:])
    trainer.step(loss, done=i / 768)
    if not math.isfinite(loss.item()):
        raise FloatingPointError("nonfinite training loss")
    return loss.item()
