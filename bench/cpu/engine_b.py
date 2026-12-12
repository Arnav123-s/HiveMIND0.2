"""Single-owner Engine B with W11 dispatch and durable snapshot bridges."""
import ctypes as C
import os
from pathlib import Path
import tempfile
import weakref

import numpy as np

from p3b_gate import prepare
from portable import library_path


class _Plan(C.Structure):
    _fields_ = [
        ("prefill_threads", C.c_int), ("decode_threads", C.c_int),
        ("prefill_backend", C.c_int), ("decode_backend", C.c_int),
        ("cap_bytes", C.c_uint64), ("autotune_s", C.c_double),
    ]


def _check(error, fn, args):
    if error is not None:
        raise RuntimeError(error.decode(errors="replace"))


def _library():
    lib = C.CDLL(str(library_path("libengine_b")))
    handle, path, floats = C.c_void_p, C.c_char_p, C.POINTER(C.c_float)
    lib.hmb_open.argtypes = [C.POINTER(handle), path, path, path, C.c_int, C.c_int,
                             C.c_uint64, C.POINTER(_Plan)]
    lib.hmb_swap.argtypes = [handle, floats, C.c_size_t]
    lib.hmb_swap_full.argtypes = [handle, C.POINTER(C.c_uint8), C.c_size_t, floats, C.c_size_t]
    lib.hmb_forward.argtypes = [handle, path, C.c_size_t, floats]
    lib.hmb_step.argtypes = [handle, C.c_uint8, C.c_size_t, floats]
    for fn in (lib.hmb_open, lib.hmb_swap, lib.hmb_swap_full, lib.hmb_forward, lib.hmb_step):
        fn.restype = C.c_char_p
        fn.errcheck = _check
    lib.hmb_close.argtypes = [handle]
    lib.hmb_close.restype = None
    return lib


def _floats(array):
    return array.ctypes.data_as(C.POINTER(C.c_float))


# Keep this in the same order as LastBlockOverlay::swap.
_FIELDS = {f"{key}_{i}": n for i, n in enumerate((2304, 768, 3072, 768), 44)
           for key in ("alpha", "beta")}
_FIELDS.update({f"blocks.11.ln{i}.{key}": 768 for i in (1, 2) for key in ("weight", "bias")})


class EngineB:
    """Load the authenticated P3b export. Use one instance per active sequence."""

    def __init__(self, export, *, threads=0, backend="auto", cap_bytes=9_500_000_000):
        modes = ("auto", "scalar", "avx512", "avx2", "neon")
        if backend not in modes or not 0 <= threads < 2**31 or not 0 < cap_bytes < 2**64:
            raise ValueError("invalid backend, thread count or RAM cap")
        self._lib = _library()
        self._handle = C.c_void_p()
        info = _Plan()
        export = Path(export)
        with tempfile.TemporaryDirectory() as tmp:
            shared = Path(tmp) / "shared.bin"
            prepare(export, shared)
            self._lib.hmb_open(C.byref(self._handle), os.fsencode(export / "p3b_packed_weights.bin"),
                               os.fsencode(export / "p3b_scales.json"), os.fsencode(shared),
                               threads, modes.index(backend), cap_bytes, C.byref(info))
        self.close = weakref.finalize(self, self._lib.hmb_close, self._handle)
        self._cached = 0
        self.plan = dict(prefill_threads=info.prefill_threads, decode_threads=info.decode_threads,
                         cap_bytes=info.cap_bytes, autotune_s=info.autotune_s,
                         prefill_backend=modes[info.prefill_backend],
                         decode_backend=modes[info.decode_backend])
        self.plan["backend"] = self.plan["prefill_backend"]

    @property
    def _engine(self):
        if not self.close.alive:
            raise RuntimeError("Engine B is closed")
        return self._handle

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def swap_last_block(self, overlay):
        """Install an authenticated UpdateStore overlay or None for the original export."""
        if overlay is None:
            self._lib.hmb_swap(self._engine, None, 0)
        else:
            if set(overlay) != set(_FIELDS):
                raise ValueError("invalid overlay fields")
            fields = []
            for name, width in _FIELDS.items():
                item = overlay[name]
                array = item.detach().numpy() if hasattr(item, "detach") else np.asarray(item)
                if array.shape != (width,) or array.dtype != np.float32:
                    raise ValueError(f"invalid overlay shape or dtype for {name}")
                fields.append(array)
            values = np.concatenate(fields)
            self._lib.hmb_swap(self._engine, _floats(values), values.size)
        self._cached = 0

    def swap_full(self, bits, alpha, beta):
        """Install a verified S-W12b boundary, including all cached weight layouts."""
        from p3_engine import P3

        def array(t):
            return t.detach().numpy() if hasattr(t, "detach") else np.asarray(t)

        packed, levels = [], []
        for shape, raw, scale, bias in zip(P3.shapes, bits, alpha, beta, strict=True):
            matrix = array(raw)
            if matrix.shape != shape or matrix.dtype != np.uint8 or matrix.max() > 1:
                raise ValueError("invalid full-model bits")
            packed.append(np.packbits(matrix, bitorder="big"))
            for item in (scale, bias):
                values = array(item)
                if values.shape != (shape[0],) or values.dtype != np.float32:
                    raise ValueError("invalid full-model scale layout")
                levels.append(values)
        raw, values = np.concatenate(packed), np.concatenate(levels)
        self._lib.hmb_swap_full(self._engine, raw.ctypes.data_as(C.POINTER(C.c_uint8)),
                                raw.size, _floats(values), values.size)
        self._cached = 0

    def forward(self, data: bytes):
        """Prefill positions 0..len(data)-1. Return all FP32 vocabulary logits."""
        if not isinstance(data, bytes) or not 1 <= len(data) <= 512:
            raise ValueError("expected 1..512 bytes")
        logits = np.empty((len(data), 256), dtype=np.float32)
        self._lib.hmb_forward(self._engine, data, len(data), _floats(logits))
        self._cached = len(data)
        return logits

    def forward_step(self, token: int, pos: int):
        if not 0 <= token <= 255 or not 0 <= pos < 512 or pos > self._cached:
            raise ValueError("invalid token or missing KV prefix")
        logits = np.empty(256, dtype=np.float32)
        self._lib.hmb_step(self._engine, token, pos, _floats(logits))
        self._cached = pos + 1
        return logits
