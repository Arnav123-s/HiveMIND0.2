"""S-W22. Fuse existing GEMM casts, polynomial passes and their numerical checks."""
import torch
import triton
import triton.language as tl

import fp16_matmul as fp16


@triton.jit
def _alarm(value, flags):
    # Inspect the rounded operand (including a cast overflow), before its GEMM.
    # Both flags can fire, even in one block. Masked loads feed zero on the tail.
    nan = tl.max((value != value).to(tl.int32), axis=None)
    inf = tl.max((tl.abs(value) == float('inf')).to(tl.int32), axis=None)
    tl.atomic_or(flags, 1, mask=nan != 0, sem="relaxed")
    tl.atomic_or(flags + 1, 1, mask=inf != 0, sem="relaxed")


@triton.jit
def _cast(X, HALF, FLAGS, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, other=0.).to(tl.float16)
    tl.store(HALF + i, x, i < N)
    _alarm(x, FLAGS)


@triton.jit
def _mix(X, PRODUCT, FULL, HALF, FLAGS, ROWS: tl.constexpr, COLS: tl.constexpr,
         TRANSPOSED: tl.constexpr, POLY: tl.constexpr, LAST: tl.constexpr,
         TILE: tl.constexpr):
    # Preserve the eager X layout for the following cuBLAS call. Both source
    # matrices can still be read in coalesced tiles when X is transposed.
    row = tl.program_id(1) * TILE + tl.arange(0, TILE)
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    j = row[:, None] * COLS + col[None, :]
    mask = (row[:, None] < ROWS) & (col[None, :] < COLS)
    prod = tl.load(PRODUCT + j, mask, other=0.)
    if TRANSPOSED:
        i = col[:, None] * ROWS + row[None, :]
        valid = tl.trans(mask)
        prod = tl.trans(prod)
    else:
        i = j
        valid = mask
    x = tl.load(X + i, valid, other=0.)
    if POLY:
        z = -4.7750 * x + 2.0315 * prod
    else:
        z = 3.4445 * x + prod
        tl.store(FULL + i, z, valid)
    if LAST:
        _alarm(z, FLAGS)
    else:
        h = z.to(tl.float16)
        tl.store(HALF + i, h, valid)
        _alarm(h, FLAGS)


class FusedAudit(fp16.StepAudit):
    """Keep both W3 check boundaries, including the pre-update gradient veto."""

    def __init__(self, trainer):
        super().__init__(trainer)
        self.flags = torch.zeros((3, 2), dtype=torch.int32, device=trainer.bits[0].device)
        self.cast_flags, self.result_flags, self.vote_flags = self.flags.unbind()
        self.casts = self.votes = 0

    def check(self):
        for name, pair in zip(("fp16_operand_cast", "ns3_result", "vote_before_int8"),
                              self.flags.bool().unbind()):
            nans, infs = self.pending.setdefault(name, ([], []))
            nans.append(pair[0])
            infs.append(pair[1])
        self.flags.zero_()
        super().check()

    def cast(self, x):
        # The half result must have the exact eager strides. A sliced or expanded
        # gradient needs materializing before it can be addressed as a flat array.
        if x.dtype != torch.float32 or x.ndim != 2:
            raise ValueError("W22 requires a two-dimensional FP32 GEMM operand")
        if not x.is_contiguous() and not x.T.is_contiguous():
            x = x.contiguous()
        half = torch.empty_like(x, dtype=torch.float16)
        _cast[(triton.cdiv(x.numel(), 1024),)](
            x, half, self.cast_flags, x.numel(), 1024, num_warps=4, enable_fp_fusion=False)
        self.casts += 1
        return half

    def mix(self, x, product, *, poly=False, last=False):
        transposed = not x.is_contiguous()
        if ((transposed and not x.T.is_contiguous()) or not product.is_contiguous()
                or x.shape != product.shape or x.dtype != torch.float32 or product.dtype != x.dtype):
            raise ValueError("Invalid NS-3 product or layout")
        full = None if poly else torch.empty_like(x)
        half = None if last else torch.empty_like(x, dtype=torch.float16)
        flags = self.result_flags if last else self.cast_flags
        rows, cols = x.shape
        _mix[(triton.cdiv(cols, 32), triton.cdiv(rows, 32))](
            x, product, full, half, flags, rows, cols, transposed,
            poly, last, 32, num_warps=4, enable_fp_fusion=False)
        self.casts += int(not last)
        return full, half

    def ns3(self, g, steps):
        norm = g.norm()
        self.record("ns3_norm", norm)
        x = g / (norm + 1e-8)
        tall = x.shape[0] > x.shape[1]
        if tall:
            x = x.T
        x16 = self.cast(x)
        for i in range(steps):
            a = fp16.mm_fp32(x16, x16.T)
            a16 = self.cast(a)
            _, b16 = self.mix(a, fp16.mm_fp32(a16, a16), poly=True)
            x, x16 = self.mix(x, fp16.mm_fp32(b16, x16), last=i == steps - 1)
        return x.T if tall else x
