"""S-W26 FP32 rotary Q/K and its adjoint, with W22's exact SDPA layouts."""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _pair(a, b, c, s, BACKWARD: tl.constexpr):
    if BACKWARD:
        u = a * c + b * s
        v = b * c + (-a) * s
        # In eager autograd the two disjoint slice gradients each add a
        # zero-filled complement. Account for the sign of zero as well.
        return tl.where(u == 0., 0., u), tl.where(v == 0., 0., v)
    else:
        return a * c - b * s, a * s + b * c


@triton.jit
def _rotary(QKV, Q, K, V, COS, SIN, N, T: tl.constexpr, H: tl.constexpr,
            D: tl.constexpr, BACKWARD: tl.constexpr, QS: tl.constexpr,
            KS: tl.constexpr, VS: tl.constexpr, BLOCK: tl.constexpr):
    # Consecutive lanes process the two halves of a head in parallel.
    half: tl.constexpr = D // 2
    width: tl.constexpr = H * D
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    lane = i % half
    head = (i // half) % H
    token = i // (H * half)
    t = token % T
    b = token // T
    src = token * (3 * width) + head * D + lane
    qi = b * QS[0] + head * QS[1] + t * QS[2] + lane * QS[3]
    ki = b * KS[0] + head * KS[1] + t * KS[2] + lane * KS[3]
    c = tl.load(COS + t * half + lane, mask, other=0.)
    s = tl.load(SIN + t * half + lane, mask, other=0.)
    if BACKWARD:
        q0 = tl.load(Q + qi, mask, other=0.)
        q1 = tl.load(Q + qi + half * QS[3], mask, other=0.)
        k0 = tl.load(K + ki, mask, other=0.)
        k1 = tl.load(K + ki + half * KS[3], mask, other=0.)
    else:
        q0 = tl.load(QKV + src, mask, other=0.)
        q1 = tl.load(QKV + src + half, mask, other=0.)
        k0 = tl.load(QKV + src + width, mask, other=0.)
        k1 = tl.load(QKV + src + width + half, mask, other=0.)
    qx, qy = _pair(q0, q1, c, s, BACKWARD)
    kx, ky = _pair(k0, k1, c, s, BACKWARD)
    if BACKWARD:
        vi = b * VS[0] + head * VS[1] + t * VS[2] + lane * VS[3]
        v0 = tl.load(V + vi, mask, other=0.)
        v1 = tl.load(V + vi + half * VS[3], mask, other=0.)
        tl.store(QKV + src, qx, mask)
        tl.store(QKV + src + half, qy, mask)
        tl.store(QKV + src + width, kx, mask)
        tl.store(QKV + src + width + half, ky, mask)
        tl.store(QKV + src + 2 * width, v0, mask)
        tl.store(QKV + src + 2 * width + half, v1, mask)
    else:
        tl.store(Q + qi, qx, mask)
        tl.store(Q + qi + half, qy, mask)
        tl.store(K + ki, kx, mask)
        tl.store(K + ki + half, ky, mask)


def _launch(qkv, q, k, v, cos, sin):
    batch, tokens, _, heads, dim = qkv.shape
    n = batch * tokens * heads * (dim // 2)
    block = 256
    _rotary[(triton.cdiv(n, block),)](
        qkv, q, k, v, cos, sin, n, tokens, heads, dim, v is not None,
        q.stride(), k.stride(), v.stride() if v is not None else (), block,
        num_warps=4, enable_fp_fusion=False)


class _RotaryQKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, cos, sin):
        batch, tokens, parts, heads, dim = qkv.shape
        if (parts != 3 or dim % 2 or min(qkv.shape) < 1
                or cos.shape != (tokens, dim // 2) or sin.shape != cos.shape
                or cos.requires_grad or sin.requires_grad
                or any(x.dtype != torch.float32 or not x.is_contiguous() or x.device != qkv.device
                       for x in (qkv, cos, sin))):
            raise ValueError("Expected dense FP32 [B,T,3,H,D] with fixed rotary tables")
        ctx.save_for_backward(cos, sin)
        ctx.shape = qkv.shape
        q = qkv.new_empty((batch, heads, tokens, dim))
        k = torch.empty_like(q)
        _launch(qkv, q, k, None, cos, sin)
        return q, k, qkv[:, :, 2].transpose(1, 2)

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dk, dv):
        dqkv = dq.new_empty(ctx.shape)
        _launch(dqkv, dq, dk, dv, *ctx.saved_tensors)
        return dqkv, None, None


rotary_qkv = _RotaryQKV.apply
