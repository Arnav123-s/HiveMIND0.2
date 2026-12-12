"""FP32 S-W10 operations. Never substitute W2's quantized logits in training."""
import ctypes as C
import mmap

import numpy as np
import torch

from p3_engine import BACKENDS, NativeLibrary, P3


class VoteTiles:
    """Per-learner scratch. One stream advances strictly in row-major order."""

    elements = 512 * 768

    def __init__(self, lib):
        self.work = torch.empty(self.elements, dtype=torch.float32)
        self.rows = torch.empty_like(self.work)
        self.rms = torch.empty((3072, 1), dtype=torch.float32)
        self.uniform = getattr(lib, "hm_uniform_tile", None)
        if self.uniform is not None:
            self.uniform.argtypes = (C.c_void_p, C.c_int, C.c_void_p, C.c_int)
            if not self._compatible():
                self.uniform = None

    def _compatible(self):
        # Generator serialization isn't a public ABI. Require exact output AND
        # state across twists and partial blocks before using a private copy.
        probe = torch.Generator().manual_seed(1709)
        state = probe.get_state()
        for size in (1, 623, 4099, 1024):
            expected = torch.rand(size, generator=probe, dtype=torch.float32)
            if (self.uniform(state.data_ptr(), state.numel(), self.work.data_ptr(), size)
                    or not torch.equal(expected, self.work[:size])
                    or not torch.equal(state, probe.get_state())):
                return False
        return True

    @classmethod
    def slices(cls, n, k):
        # 512 rows at 768 columns, 128 at 3072. Avoid a singleton tail
        # whose transpose would change the RMS reduction order.
        rows = cls.elements // k
        tile = rows // 64 * 64 or rows or 1
        start = 0
        while start < n:
            end = min(start + tile, n)
            if tile > 64 and end == n - 1:
                end -= 64
            yield slice(start, end)
            start = end

    def cast(self, vote, bits, evidence, gv, rng, gamma, eta, scale):
        n, k = bits.shape
        if (gv.shape != bits.shape or evidence.shape != bits.shape
                or gv.device.type != "cpu" or gv.dtype != torch.float32
                or not 0 < n <= 3072 or not 0 < k <= 3072 or k % 16):
            raise ValueError("invalid vote tile input")
        state = rng.get_state() if self.uniform is not None else None
        flips = 0
        for sl in self.slices(n, k):
            src = gv[sl]
            size = src.numel()
            draws = self.work[:size].view_as(src)
            rms = self.rms[:len(src)]
            # NS-3 can return a transpose for tall G. Preserve the square's layout
            # through mean() to keep PyTorch's reduction order bit-identical.
            square = draws.view(k, -1).T if gv.stride(0) == 1 else draws
            torch.square(src, out=square)
            torch.mean(square, dim=1, keepdim=True, out=rms)
            rms.sqrt_().clamp_(min=1e-8)
            # The square is dead now. Refill its storage with this tile's draws.
            if state is None:
                torch.rand(src.shape, out=draws, generator=rng)
            elif self.uniform(state.data_ptr(), state.numel(), draws.data_ptr(), size):
                raise ValueError("unsupported vote RNG state")
            if not src.is_contiguous():
                src = self.rows[:size].view_as(src).copy_(src)
            flips += vote(bits[sl], evidence[sl], src, rms, draws, gamma, eta, scale)
        if state is not None:
            rng.set_state(state)
        return flips


class UpdateKernels:
    def __init__(self, backend):
        native = NativeLibrary()
        self.backend = native.backend(backend)
        self.lib = native.lib
        self.lib.hm_install_rows.argtypes = (C.c_void_p,) * 4 + (C.c_int,) * 4
        self.lib.hm_mask_gradient.argtypes = (C.c_void_p,) * 3 + (C.c_int,) * 4
        self.lib.hm_update_mm.argtypes = (C.c_void_p,) * 3 + (C.c_int,) * 4
        self.lib.hm_prefix_mm.argtypes = (C.c_void_p,) * 5 + (C.c_int,) * 3
        self.lib.hm_single_mm.argtypes = (C.c_void_p,) * 6 + (C.c_int,) * 3
        self.check_forward = False
        self.frozen = {}
        self.scratch = None
        self.vote_tiles = None
        self.verified = set()
        self.disabled = set()
        self.fast_prefix = (self.backend == "avx512" and torch.backends.mkl.is_available()
                            and torch.get_float32_matmul_precision() == "highest"
                            and not torch.is_autocast_enabled("cpu"))

    @staticmethod
    def allocate_projections(layers):
        # A single private allocation keeps all 48 FP32 matrices contiguous.
        # Hint huge pages where available, before the parallel first touch.
        if not hasattr(mmap, "MADV_HUGEPAGE"):
            return
        count = sum(q.weight.numel() for q in layers)
        try:
            slab = mmap.mmap(-1, count * 4, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
            slab.madvise(mmap.MADV_HUGEPAGE)
        except OSError:
            return
        storage = torch.frombuffer(slab, dtype=torch.float32)
        pos = 0
        for q in layers:
            end = pos + q.weight.numel()
            q.weight.set_(storage[pos:end].view_as(q.weight))
            pos = end

    @staticmethod
    def _ptr(t, shape, dtype=torch.float32):
        if (t.device.type != "cpu" or t.dtype != dtype or t.shape != shape or
                not t.is_contiguous() or t.is_neg()):
            raise ValueError("expected contiguous CPU update buffer with matching shape and dtype")
        return t.data_ptr()

    @staticmethod
    def _check(rc):
        if rc:
            raise RuntimeError(f"native update kernel failed ({rc})")

    def install(self, bits, alpha, beta, weight):
        n, k = bits.shape
        self._check(self.lib.hm_install_rows(
            self._ptr(bits, (n, k), torch.uint8), self._ptr(alpha, (n,)),
            self._ptr(beta, (n,)), self._ptr(weight, (n, k)), n, k,
            torch.get_num_threads(), BACKENDS[self.backend]))

    def install_frozen(self, layer, raw, alpha, beta, *, defer=False):
        n, k = layer.weight.shape
        if raw.dtype != np.uint8 or raw.shape != (n, k//8) or not raw.flags.c_contiguous:
            raise ValueError("invalid packed projection")
        if self.fast_prefix:
            # Only the packed kernel bypasses QLinear.forward. If the probe
            # fails, restore each dense matrix before its first ordinary use.
            self.frozen[layer.weight] = (layer.weight._version, raw, alpha, beta)
            if defer:
                layer.register_forward_pre_hook(self._restore_frozen)
                return
        self._unpack(layer.weight, raw, alpha, beta)

    def _unpack(self, weight, raw, alpha, beta):
        bits = torch.from_numpy(np.unpackbits(raw, axis=1, bitorder="big"))
        self.install(bits, alpha, beta, weight)

    def _restore_frozen(self, layer, inputs):
        packed = self.frozen.pop(layer.weight, None)
        if packed is not None:
            self._unpack(layer.weight, *packed[1:])

    def frozen_mm(self, layer, x):
        n, k = layer.weight.shape
        if layer.weight.is_meta:
            if x.shape == (1, 128, k):
                return self._single_mm(x[0], n, k, packed=layer.packed).unsqueeze(0)
            raw, alpha, beta = layer.packed
        else:
            packed = self.frozen.get(layer.weight)
            if packed is None or packed[0] != layer.weight._version:
                return self.mm(x.flatten(0, 1), layer.weight.T).view(8, 128, n)
            _, raw, alpha, beta = packed
        return self.packed_mm(x, raw, alpha, beta)

    def _single_mm(self, x, n, k, *, weight=None, packed=None):
        """Keep the 192-term FP32 panel order of the eight-window kernel."""
        if weight is None:
            raw, alpha, beta = packed
            if raw.dtype != np.uint8 or raw.shape != (n, k//8) or not raw.flags.c_contiguous:
                raise ValueError("invalid packed projection")
            args = (None, raw.ctypes.data, self._ptr(alpha, (n,)), self._ptr(beta, (n,)))
        else:
            args = (self._ptr(weight, (n, k)), None, None, None)
        x = x.contiguous()
        y = x.new_empty(128, n)
        self._check(self.lib.hm_single_mm(
            self._ptr(x, (128, k)), *args, self._ptr(y, (128, n)), n, k, torch.get_num_threads()))
        return y

    def packed_mm(self, x, raw, alpha, beta):
        """1,024 independent rows, either 8×128 training or 2×512 offline."""
        n, k = alpha.numel(), x.shape[-1]
        if (x.shape[:-1] not in ((8, 128), (2, 512)) or raw.dtype != np.uint8
                or raw.shape != (n, k//8) or not raw.flags.c_contiguous):
            raise ValueError("invalid packed projection shape or storage")
        x = x.contiguous()
        y = x.new_empty(*x.shape[:-1], n)
        self._check(self.lib.hm_prefix_mm(
            self._ptr(x, x.shape), raw.ctypes.data, self._ptr(alpha, (n,)),
            self._ptr(beta, (n,)), self._ptr(y, (*x.shape[:-1], n)), n, k, torch.get_num_threads()))
        return y

    def masked_sum(self, bits, g):
        # The anchored update has no evidence or RNG draws. Use the same
        # bounded tiles for its active masked reduction, borrowing the W15
        # scratch if a previous product already allocated it.
        n, k = bits.shape
        if not n or not k:
            raise ValueError("empty gradient")
        self._ptr(bits, (n, k), torch.uint8)
        self._ptr(g, (n, k))
        size = min(n * k, max(k, VoteTiles.elements))
        if self.scratch is None or self.scratch.numel() < size:
            self.scratch = torch.empty(size, dtype=torch.float32)
        out = g.new_empty(n)
        for sl in VoteTiles.slices(n, k):
            rows = sl.stop - sl.start
            tmp = self.scratch[:rows*k].view(rows, k)
            self._check(self.lib.hm_mask_gradient(
                bits[sl].data_ptr(), g[sl].data_ptr(), tmp.data_ptr(),
                rows, k, torch.get_num_threads(), BACKENDS[self.backend]))
            torch.sum(tmp, dim=1, out=out[sl])  # preserve PyTorch's row reduction tree
        return out

    def tiled_vote(self, bits, evidence, gv, rng, gamma, eta, scale):
        if self.vote_tiles is None:
            self.vote_tiles = VoteTiles(self.lib)
        return self.vote_tiles.cast(self.vote, bits, evidence, gv, rng, gamma, eta, scale)

    def vote(self, bits, evidence, vote, rms, random, gamma, eta, scale):
        n, k = bits.shape
        if self.backend != "avx512":
            raise ValueError("native voting requires AVX-512")
        fn = self.lib.hm_vote_rows
        fn.argtypes = (C.c_void_p,) * 5 + (C.c_int,) * 3 + (C.c_float,) * 3
        count = fn(self._ptr(bits, (n, k), torch.uint8),
                   self._ptr(evidence, (n, k), torch.int8), self._ptr(vote, (n, k)),
                   self._ptr(rms, (n, 1)), self._ptr(random, (n, k)),
                   n, k, torch.get_num_threads(), gamma, eta, scale)
        if count < 0:
            self._check(count)
        return count

    def mm(self, a, b):
        """One matrix product. Pack B by the 48 independent output columns."""
        if self.backend != "avx512" or a.shape[1] != b.shape[0]:
            raise ValueError("expected compatible matrices and the AVX-512 backend")
        m, k = a.shape
        _, n = b.shape
        if m == 128 and b.T.is_contiguous() and (n, k) in P3.shapes[:4]:
            return self._single_mm(a, n, k, weight=b.T)
        a = a.contiguous()
        # The packed RHS dies before the next product or masked reduction.
        if self.scratch is None or self.scratch.numel() < k*n:
            self.scratch = a.new_empty(768 * 3072)
        w = self.scratch[:k*n].view(n//48, k, 48)
        w.copy_(b.detach().view(k, n//48, 48).transpose(0, 1))
        y = a.new_empty(m, n)
        self._check(self.lib.hm_update_mm(
            self._ptr(a, (m, k)), self._ptr(w, (n//48, k, 48)),
            self._ptr(y, (m, n)), m, n, k, torch.get_num_threads()))
        return y

    def backward_mm(self, a, b):
        # As for forward, fall back on a different BLAS accumulation order.
        key = (a.shape, b.shape, a.stride(), b.stride(), torch.get_num_threads())
        if key in self.disabled:
            return a @ b
        result = self.mm(a, b)
        if key not in self.verified:
            expected = a @ b
            if not torch.equal(result.view(torch.int32), expected.view(torch.int32)):
                self.disabled.add(key)
                return expected
            # A zero gradient cannot distinguish accumulation orders.
            if torch.count_nonzero(expected):
                self.verified.add(key)
        return result

    def project(self, layer, x):
        """Check each SGEMM shape against the active BLAS on real inputs."""
        n, k = layer.weight.shape
        batch = 1 if layer.weight.requires_grad or (layer.weight.is_meta and len(x) == 1) else 8
        if (not self.fast_prefix or (n, k) not in P3.shapes[:4]
                or x.shape != (batch, 128, k)):
            return layer(x)
        if layer.weight.requires_grad:
            return _Projection.apply(x, layer.weight, self)
        y = self.frozen_mm(layer, x)
        key = (batch, n, k, torch.get_num_threads())
        if key not in self.verified:
            if not torch.equal(layer(x[:1]).view(torch.int32), y[:1].view(torch.int32)):
                self.fast_prefix = False
                return layer(x)
            self.verified.add(key)
        return y


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, kernels):
        ctx.kernels = kernels
        ctx.save_for_backward(x, weight)
        # Full-model training has no frozen prefix to probe for exact BLAS order.
        mm = kernels.backward_mm if kernels.check_forward else kernels.mm
        return mm(x[0], weight.T).unsqueeze(0)

    @staticmethod
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        mm = ctx.kernels.backward_mm
        dx = mm(grad[0], weight).unsqueeze(0) if ctx.needs_input_grad[0] else None
        return dx, mm(grad[0].T, x[0]), None
