"""S-W7 CUDA kernel, imported only when the fused CUDA path is selected."""
import torch
import triton
import triton.language as tl


@triton.jit
def _update(ST, EVID, GT, RND, BITS, EVID_OUT, COUNT,
            N: tl.constexpr, COLS: tl.constexpr, GS0: tl.constexpr, GS1: tl.constexpr,
            GAMMA, AMOUNT, SCALE, UPPER: tl.constexpr, LOWER: tl.constexpr,
            RESET: tl.constexpr, MARGIN: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    st = tl.load(ST + i, valid, other=0)
    ev = tl.load(EVID + i, valid, other=0).to(tl.float32)
    # NS-3 can return a transposed (non-contiguous) gradient. Read its logical
    # row/column positions directly, with no extra matrix copy.
    g = tl.load(GT + (i // COLS) * GS0 + (i % COLS) * GS1, valid, other=0)
    u = tl.load(RND + i, valid, other=0)
    if MARGIN:
        g = g * SCALE
    leaked = GAMMA * ev
    added = AMOUNT * g
    val = leaked + added
    fl = tl.floor(val)
    sr = fl + (u < (val - fl)).to(tl.float32)
    sr = tl.where(sr == sr, sr, 0.0)
    e = tl.minimum(tl.maximum(sr, -127.0), 127.0).to(tl.int8)
    up = (st == 0) & (e >= UPPER)
    dn = (st == 1) & (e <= LOWER)
    tl.store(BITS + i, tl.where(up, 1, tl.where(dn, 0, st)), valid)
    tl.store(EVID_OUT + i, tl.where(up, RESET, tl.where(dn, -RESET, e)), valid)
    # Exact integer block reduction, fused with the stores. Atomic sums are
    # order-independent, and each layer fits in int32 (checked by the wrapper).
    flips = tl.sum(((up | dn) & valid).to(tl.int32), 0)
    tl.atomic_add(COUNT, flips, sem="relaxed")


def update(st, evid, gt, rnd, gamma, amount, scale, margin, upper, lower, reset):
    bits = torch.empty_like(st)
    evidence = torch.empty_like(evid)
    # Initialize only a scalar. One update kernel reads/writes all matrix
    # elements and accumulates its flip count; no extra mask/reduction pass.
    count = torch.zeros((), dtype=torch.int32, device=st.device)
    n = st.numel()
    if n:
        with torch.cuda.device(st.device):
            _update[(triton.cdiv(n, 1024),)](
                st, evid, gt, rnd, bits, evidence, count, n, st.shape[1], *gt.stride(),
                gamma, amount, scale, upper, lower, reset, margin, BLOCK=1024,
                num_warps=4, enable_fp_fusion=False)
    return bits, evidence, count
