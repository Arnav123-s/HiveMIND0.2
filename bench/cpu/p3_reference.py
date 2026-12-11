"""Reference model definitions copied from training/experiments/train.py at cb3909ea.

Independent dense oracle for S-W2, with the original forward arithmetic intact.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB, CTX = 256, 512

class QLinear(nn.Module):
    """A bias-free projection whose weight the trainer overwrites with W = alpha*B + beta."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        nn.init.normal_(self.weight, std=d_in ** -0.5)

    def forward(self, x):
        return F.linear(x, self.weight, None)


def rotary_tables(T, head_dim, device, base=10000.0):
    half = head_dim // 2
    inv = 1.0 / (base ** (torch.arange(half, device=device, dtype=torch.float32) / half))
    ang = torch.arange(T, device=device, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos(), ang.sin()


def apply_rotary(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Block(nn.Module):
    def __init__(self, d, heads, rotary):
        super().__init__()
        if d % heads or (rotary and (d // heads) % 2):
            raise ValueError(f"dim {d} does not split into {heads} heads for rotary")
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = QLinear(d, 3 * d)
        self.proj = QLinear(d, d)
        self.fc1 = QLinear(d, 4 * d)
        self.fc2 = QLinear(4 * d, d)
        self.heads, self.d, self.rotary = heads, d, rotary

    def forward(self, x, rope=None):
        B, T, d = x.shape
        hd = d // self.heads
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, hd)
        q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        if self.rotary:
            q, k = apply_rotary(q, *rope), apply_rotary(k, *rope)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(h.transpose(1, 2).reshape(B, T, d))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class Tiny(nn.Module):
    """Byte-level decoder. Full scale: Tiny(layers=12, dim=768, rotary=True) with
    VOCAB 256, CTX 512 -> 84,934,656 binary linear weights. Heads default to
    max(4, dim // 64): 4 at dim 64 (micro_lab), 12 at 768, 17 at 1088.

    The tied byte embedding starts at std ``emb_std`` (default dim ** -0.5) so the
    first logits are near uniform (loss ~ ln 256). micro_lab's Tiny keeps PyTorch's
    N(0, 1) embedding, whose tied logits grow with sqrt(dim): first loss ~38 nats
    at dim 64 but ~233 at dim 768. Pass emb_std=1.0 for micro_lab's init."""

    def __init__(self, layers=12, dim=768, heads=None, rotary=True, emb_std=None):
        super().__init__()
        heads = heads or max(4, dim // 64)
        self.ctx, self.rotary, self.d, self.heads = CTX, rotary, dim, heads
        self.tok = nn.Embedding(VOCAB, dim)
        nn.init.normal_(self.tok.weight, std=dim ** -0.5 if emb_std is None else emb_std)
        self.pos = None if rotary else nn.Embedding(CTX, dim)
        self.blocks = nn.ModuleList(Block(dim, heads, rotary) for _ in range(layers))
        self.lnf = nn.LayerNorm(dim)

    def hidden(self, x):
        T = x.shape[1]
        if T > self.ctx:
            raise ValueError(f"sequence {T} longer than context {self.ctx}")
        h = self.tok(x)
        rope = None
        if self.rotary:
            rope = rotary_tables(T, self.d // self.heads, x.device)
        else:
            h = h + self.pos(torch.arange(T, device=x.device)[None, :])
        for b in self.blocks:
            h = b(h, rope)
        return self.lnf(h)

    def forward(self, x):
        return F.linear(self.hidden(x), self.tok.weight)

    next_piece = forward

    def qlinears(self):
        return [m for m in self.modules() if isinstance(m, QLinear)]
