"""Opt-in rectangular quintic NS-3 in coupled Gram/multiplier space.

Storage uses symmetric, per-matrix scaled signed INT16 codes. Dot products are exact
integer accumulations before round-to-nearest-even requantization. The
implementation uses signed INT8 limbs because T4 has no INT16 tensor-core GEMM.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

A, B, C = 3.4445, -4.7750, 2.0315
# A centered base-256 split must fit both signed INT8 limbs, including rounding
# the high limb. Reserve the extreme INT16 codes for this purpose.
LIMIT = 32639


def pruned_coupled(gram, multiplier, mm, transpose):
    """Return P3 for X3=P3 X0, where G0=X0 X0^T.

    M_i = aI + bG_i + cG_i^2; G_{i+1}=M_i G_i M_i^T;
    P_{i+1}=M_i P_i. P0=I. Skip M0 I and the terminal G3.
    For the *quintic* chassis polynomial: 3 + 4 + 2 = 9 small products
    (three G^2 products plus six recurrence products). Generic operations
    allow the very same schedule to be tested over exact rationals.
    """
    p = None
    for i in range(3):
        m = multiplier(gram, mm(gram, gram))
        p = m if i == 0 else mm(m, p)
        if i != 2:
            gram = mm(mm(m, gram), transpose(m))
    return p


def _quantize(x, limit, dtype):
    peak = x.abs().amax()
    scale = torch.where(peak == 0, torch.ones_like(peak), peak / limit)
    return torch.round(x / scale).clamp(-limit, limit).to(dtype), scale


def _int8_mm(a, b):
    """Signed INT8 -> INT32. Small CUDA fixtures are padded for cuBLAS."""
    if a.shape[1] > 131071:
        raise ValueError("INT32 accumulator bound exceeded")
    if a.device.type == "cuda":
        m, k = a.shape
        n = b.shape[1]
        pm, pk, pn = (-m) % 32, (-k) % 32, (-n) % 32
        if pm or pk or pn:
            a = F.pad(a, (0, pk, 0, pm))
            b = F.pad(b, (0, pn, 0, pk))
        return torch._int_mm(a.contiguous(), b)[:m, :n]
    return torch._int_mm(a.contiguous(), b)


def _limbs(q):
    # This is exact radix decomposition, NOT a fixed-point requantization.
    # q = 256*hi + lo, lo in [-128,127]; no value is thrown away.
    x = q.to(torch.int32)
    lo = x.to(torch.int8)
    hi = torch.div(x - lo.int(), 256, rounding_mode="trunc")  # exact division
    return hi.to(torch.int8), lo


def _int16_mm(a, b):
    ah, al = _limbs(a)
    bh, bl = _limbs(b)
    # Pack the four limb products into a single INT8 GEMM launch. Each
    # block accumulates in INT32; recombination is exact in INT64.
    m, n = a.shape[0], b.shape[1]
    blocks = _int8_mm(torch.cat((ah, al), dim=0), torch.cat((bh, bl), dim=1))
    hh, hl = blocks[:m, :n].long(), blocks[:m, n:].long()
    lh, ll = blocks[m:, :n].long(), blocks[m:, n:].long()
    return hh * 65536 + (hl + lh) * 256 + ll


@dataclass(frozen=True)
class Fixed16:
    codes: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def quantize(cls, x):
        return cls(*_quantize(x.double(), LIMIT, torch.int16))

    def value(self):
        return self.codes.double() * self.scale

    def transpose(self):
        return Fixed16(self.codes.T, self.scale)

    def mm(self, other):
        accum = _int16_mm(self.codes, other.codes)
        return Fixed16.quantize(accum.double() * (self.scale * other.scale))


@torch.no_grad()
def rectangular_ns3(g, steps=3):
    """Quantize raw evidence once, normalize from trace, fold, apply once.

    Return the original orientation/dtype. Row RMS and all counter arithmetic
    remain in the caller. The final multiplier is requantized to INT8 for one
    full rectangular INT8 x INT8 -> INT32 product.
    """
    if g.ndim != 2 or g.shape[0] == g.shape[1] or steps != 3:
        raise ValueError("rectangular fold requires a nonsquare matrix and NS-3")
    tall = g.shape[0] > g.shape[1]
    x = g.T if tall else g
    q, table_scale = _quantize(x.float(), 127, torch.int8)
    raw = _int8_mm(q, q.T)
    # Frobenius norm of the quantized evidence, not the norm of its Gram.
    # Keep the physical normalization scalar separate, including chassis eps.
    norm = raw.diagonal().sum(dtype=torch.int64).double().sqrt() * table_scale.double() + 1e-8
    input_scale = table_scale.double() / norm
    gram = Fixed16.quantize(raw.double() * input_scale.square())
    eye = torch.eye(gram.codes.shape[0], dtype=torch.float64, device=g.device)

    def multiplier(v, v2):
        return Fixed16.quantize(A * eye + B * v.value() + C * v2.value())

    p = pruned_coupled(gram, multiplier, Fixed16.mm, Fixed16.transpose)
    p8, p_scale = _quantize(p.value(), 127, torch.int8)
    result = (_int8_mm(p8, q).double() * (p_scale * input_scale)).to(g.dtype)
    return result.T if tall else result
