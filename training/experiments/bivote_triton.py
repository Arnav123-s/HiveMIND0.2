"""Explicit CUDA fallback; import only for an opt-in Triton stage."""
import torch
import triton
import triton.language as tl


@triton.jit
def _vote(ST, EVID, GT, RND, BITS, E, COUNT, N: tl.constexpr,
          COLS: tl.constexpr, GS0: tl.constexpr, GS1: tl.constexpr,
          GAMMA, ETA, SCALE, TAU: tl.constexpr, RESET: tl.constexpr,
          MARGIN: tl.constexpr, BLOCK: tl.constexpr):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ix < N
    st = tl.load(ST + ix, valid, other=0)
    ev = tl.load(EVID + ix, valid, other=0).to(tl.float32)
    gt = tl.load(GT + (ix // COLS) * GS0 + (ix % COLS) * GS1, valid, other=0)
    u = tl.load(RND + ix, valid, other=0)
    if MARGIN:
        gt = gt * SCALE
    val = GAMMA * ev + ETA * gt
    fl = tl.floor(val)
    sr = fl + (u < val - fl).to(tl.float32)
    e = tl.minimum(tl.maximum(sr, -127.), 127.).to(tl.int8)
    up = (st == 0) & (e >= TAU)
    dn = (st == 1) & (e <= -TAU)
    bits = tl.where(up, 1, tl.where(dn, 0, st))
    e = tl.where(up, RESET, tl.where(dn, -RESET, e))
    tl.store(BITS + ix, bits, valid)
    tl.store(E + ix, e, valid)
    tl.atomic_add(COUNT, tl.sum(((up | dn) & valid).to(tl.int32), 0), sem='relaxed')


@triton.jit
def _install(W, B, A, OFFSET, N: tl.constexpr, COLS: tl.constexpr, BLOCK: tl.constexpr):
    ix = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ok = ix < N
    row = ix // COLS
    b = tl.load(B + ix, ok, other=0).to(tl.float32)
    a = tl.load(A + row, ok, other=0)
    beta = tl.load(OFFSET + row, ok, other=0)
    tl.store(W + ix, a * b + beta, ok)


def vote(st, evid, gt, rnd, gamma, eta, scale, tau, reset, margin):
    if not (st.is_cuda and st.is_contiguous() and evid.is_contiguous() and rnd.is_contiguous()):
        raise ValueError('Triton vote requires contiguous CUDA bit, evidence and RNG tensors')
    bits, e = torch.empty_like(st), torch.empty_like(evid)
    # Zero-initialize one scalar before the fused reduction. No matrix-sized
    # temporaries or copies. The count is consumed by the unchanged governor.
    count = torch.zeros((), dtype=torch.int32, device=st.device)
    _vote[(triton.cdiv(st.numel(), 1024),)](
        st, evid, gt, rnd, bits, e, count, st.numel(), st.shape[1], *gt.stride(),
        gamma, eta, scale, tau, reset, margin, BLOCK=1024, enable_fp_fusion=False)
    return bits, e, count


def install(weight, bits, alpha, beta):
    if not (weight.is_cuda and weight.dtype == torch.float32 and weight.is_contiguous()
            and bits.is_contiguous() and alpha.is_contiguous() and beta.is_contiguous()):
        raise ValueError('Triton install requires contiguous CUDA FP32 weights/scales and bits')
    _install[(triton.cdiv(weight.numel(), 1024),)](
        weight, bits, alpha, beta, weight.numel(), weight.shape[1], BLOCK=1024, enable_fp_fusion=False)
