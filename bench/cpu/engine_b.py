"""Single-owner Engine B with W11 dispatch and an in-place W9b snapshot bridge."""
import ctypes as C
from pathlib import Path
import tempfile
import weakref

import numpy as np

from p3b_gate import prepare
from checkpoint_inputs import p3b_inputs


class _Request(C.Structure):
    _fields_ = [(name, C.c_uint32) for name in (
        "struct_size", "version", "prefill_threads", "prefill_backend",
        "decode_threads", "decode_backend", "training_threads", "training_backend",
    )] + [("cap_bytes", C.c_uint64)]


class _Plan(C.Structure):
    _fields_ = _Request._fields_ + [("tune_seconds", C.c_double)]


class _Spans(C.Structure):
    _fields_ = [(key, kind) for name in ("packed", "scales", "shared")
                for key, kind in ((name, C.c_char_p), (name + "_size", C.c_uint64))]


_F = C.POINTER(C.c_float)
_H = C.c_void_p


class _Owner(C.Structure):
    _fields_ = [
        ("swap", C.CFUNCTYPE(C.c_char_p, _H, _F, C.c_size_t)),
        ("step", C.CFUNCTYPE(C.c_char_p, _H, C.c_uint8, C.c_size_t, _F)),
        ("read", C.CFUNCTYPE(C.c_char_p, _H, C.c_char_p, C.c_size_t, _F, _F)),
        ("admit", C.CFUNCTYPE(C.c_char_p, _H, C.c_uint64)),
    ]


def _check(error, *args):
    if error is not None:
        raise RuntimeError(error.decode(errors="replace"))


def _library():
    lib = C.CDLL(str(Path(__file__).resolve().with_name("libengine_b.so")))
    lib.hmb_open_v1.argtypes = [C.POINTER(_H), C.POINTER(_Spans), C.POINTER(_Request), C.POINTER(_Plan)]
    lib.hmb_forward_v1.argtypes = [_H, C.c_char_p, C.c_uint64, _F]
    for fn in (lib.hmb_open_v1, lib.hmb_forward_v1):
        fn.restype = C.c_char_p
        fn.errcheck = _check
    lib.hmb_close_v1.argtypes = [_H]
    lib.hmb_close_v1.restype = None
    return lib


def _floats(array):
    return array.ctypes.data_as(C.POINTER(C.c_float))


# Keep this in the same order as LastBlockOverlay::swap.
_FIELDS = {f"{key}_{i}": n for i, n in enumerate((2304, 768, 3072, 768), 44)
           for key in ("alpha", "beta")}
_FIELDS.update({f"blocks.11.ln{i}.{key}": 768 for i in (1, 2) for key in ("weight", "bias")})


class EngineB:
    """Load the authenticated P3b export. Use one instance per active sequence."""

    def __init__(self, export, *, threads=0, backend="auto", cap_bytes=2_000_000_000):
        modes = ("auto", "scalar", "avx512")
        if backend not in modes or not 0 <= threads <= 4 or not 0 < cap_bytes <= 2_000_000_000:
            raise ValueError("invalid backend, thread count or RAM cap")
        self._lib = _library()
        self._handle = _H()
        info = _Plan(C.sizeof(_Plan), 1)
        mode = modes.index(backend)
        request = _Request(C.sizeof(_Request), 1, threads, mode, threads, mode, 0, 0, cap_bytes)
        export = Path(export)
        files, manifest = p3b_inputs(export)
        self.packed = manifest["packed_sha256"]
        with tempfile.TemporaryDirectory() as tmp:
            shared = Path(tmp) / "shared.bin"
            prepare(export, shared)
            raw = [path.read_bytes() for path in (files["packed"], files["scales"], shared)]
            spans = _Spans(*(v for data in raw for v in (data, len(data))))
            self._lib.hmb_open_v1(C.byref(self._handle), C.byref(spans), C.byref(request), C.byref(info))
        self.close = weakref.finalize(self, self._lib.hmb_close_v1, self._handle)
        self._owner = C.cast(self._handle, C.POINTER(_Owner)).contents
        self._prefix = b""
        self.read = None
        self.plan = dict(prefill_threads=info.prefill_threads, decode_threads=info.decode_threads,
                         training_threads=0, training_backend="unresolved",
                         cap_bytes=info.cap_bytes, autotune_s=info.tune_seconds,
                         prefill_backend=modes[info.prefill_backend], decode_backend=modes[info.decode_backend])
        self.plan["backend"] = self.plan["prefill_backend"]

    @property
    def _engine(self):
        if not self.close.alive:
            raise RuntimeError("Engine B is closed")
        return self._handle

    def __enter__(self):
        return self

    def check_memory(self, delta):
        """Charge extra nonresident trainer pages against the same engine budget."""
        _check(self._owner.admit(self._engine, delta))

    def __exit__(self, *args):
        self.close()

    def swap_last_block(self, overlay):
        """Install an authenticated UpdateStore overlay or None for the original export."""
        if overlay is None:
            _check(self._owner.swap(self._engine, None, 0))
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
            _check(self._owner.swap(self._engine, _floats(values), values.size))
        self._prefix = b""

    def forward(self, data: bytes):
        """Prefill positions 0..len(data)-1. Return all FP32 vocabulary logits."""
        if not isinstance(data, bytes) or not 1 <= len(data) <= 512:
            raise ValueError("expected 1..512 bytes")
        logits = np.empty((len(data), 256), dtype=np.float32)
        handle = self._engine
        self._prefix = b""
        if self.read is None:
            self._lib.hmb_forward_v1(handle, data, len(data), _floats(logits))
        else:
            delta = self.read(data)
            if (delta.shape != (len(data), 768) or delta.dtype != np.float32
                    or not delta.flags.c_contiguous or not np.isfinite(delta).all()):
                raise ValueError("invalid read residual")
            _check(self._owner.read(handle, data, len(data), _floats(logits), _floats(delta)))
        self._prefix = data
        return logits

    def _append(self, prefix, token):
        """Only the sequence owner appends. Refill after a slide, swap or changed prefix."""
        data = (prefix + bytes([token]))[-512:]
        if self.read is not None or prefix != self._prefix or len(prefix) >= 512:
            return self.forward(data)[-1]
        logits = np.empty(256, dtype=np.float32)
        _check(self._owner.step(self._engine, token, len(prefix), _floats(logits)))
        self._prefix = data
        return logits


class StandaloneEngine(EngineB):
    """W13 diagnostic compatibility. Only repeat the last verified position."""

    def forward_step(self, token, pos):
        if not self._prefix or pos != len(self._prefix) - 1 or token != self._prefix[-1]:
            raise ValueError("invalid token or missing KV prefix")
        if self.read is not None:
            return self.forward(self._prefix)[-1]
        logits = np.empty(256, dtype=np.float32)
        _check(self._owner.step(self._engine, token, pos, _floats(logits)))
        return logits
