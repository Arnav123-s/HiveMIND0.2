"""S-W26. Prepare the FP32 scale gradient and first NS-3 operands in one pass."""
from contextlib import contextmanager

import torch
import triton
import triton.language as tl

import fp16_matmul as fp16
from w22_kernels import FusedAudit, _alarm


@contextmanager
def training_buffers(trainer):
    """Scope to one update in a dedicated worker. Never change algorithm selection.

    All scratch outputs are fully written before use. Explicit zeros (including
    the alarm flags and flip counters) still run. Avoid the extra NaN/sentinel
    write to newly allocated buffers. PyTorch exposes this as a process setting.
    """
    # No gradient accumulation in the fixed-step protocol. Free the previous
    # projections before building activations, instead of waiting for backward.
    for layer in trainer.layers:
        layer.weight.grad = None
    previous = torch.utils.deterministic.fill_uninitialized_memory
    try:
        torch.utils.deterministic.fill_uninitialized_memory = False
        yield
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = previous


@triton.jit
def _prepare(G, BITS, DENOM, PRODUCT, X, HALF, FLAGS, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    g = tl.load(G + i, valid, other=0.)
    bit = tl.load(BITS + i, valid, other=0).to(tl.float32)
    tl.store(PRODUCT + i, g * bit, valid)
    # Do not multiply by a reciprocal. Round once to FP32 before casting.
    x = tl.div_rn(g, tl.broadcast_to(tl.load(DENOM), BLOCK))
    h = x.to(tl.float16)
    tl.store(X + i, x, valid)
    tl.store(HALF + i, h, valid)
    _alarm(h, FLAGS)


class PreparedAudit(FusedAudit):
    def __init__(self, trainer):
        super().__init__(trainer)
        self.prepared = 0
        self.norms = []

    def check(self):
        if self.norms:
            self.record("ns3_norm", torch.stack(self.norms))
            self.norms.clear()
        super().check()

    def prepare(self, g, bits):
        if (g.dtype != torch.float32 or bits.dtype != torch.uint8 or g.ndim != 2
                or g.shape != bits.shape or not g.is_contiguous() or not bits.is_contiguous()
                or g.device != bits.device):
            raise ValueError("Expected matching contiguous FP32 gradients and uint8 bits")
        norm = g.norm()
        self.norms.append(norm)
        product, x = torch.empty_like(g), torch.empty_like(g)
        h = torch.empty_like(g, dtype=torch.float16)
        block = 1024
        _prepare[(triton.cdiv(g.numel(), block),)](
            g, bits, norm + 1e-8, product, x, h, self.cast_flags, g.numel(), block,
            num_warps=4, enable_fp_fusion=False)
        self.casts += 1
        self.prepared += 1
        return product.sum(dim=1), x, h

    def scale_grad_and_vote_direction(self, g, bits, steps):
        # Same reductions, GEMM shapes/strides, and polynomial as W22. Keep the
        # initial transpose as a view on BOTH operands, including tall matrices.
        alpha_grad, x, x16 = self.prepare(g, bits)
        tall = x.shape[0] > x.shape[1]
        if tall:
            x, x16 = x.T, x16.T
        for i in range(steps):
            a = fp16.mm_fp32(x16, x16.T)
            a16 = self.cast(a)
            _, b16 = self.mix(a, fp16.mm_fp32(a16, a16), poly=True)
            x, x16 = self.mix(x, fp16.mm_fp32(b16, x16), last=i == steps - 1)
        return alpha_grad, (x.T if tall else x)
