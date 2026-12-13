"""Single-owner Engine B with v1 spans, laptop dispatch and durable snapshot bridges."""
import ctypes as C
import hashlib
from pathlib import Path
import tempfile
import weakref

import numpy as np

import p3b_gate
from checkpoint_inputs import p3b_inputs
from portable import library_path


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
_U8 = C.POINTER(C.c_uint8)


class _Owner(C.Structure):
    _fields_ = [
        ("swap", C.CFUNCTYPE(C.c_char_p, _H, _F, C.c_size_t)),
        ("step", C.CFUNCTYPE(C.c_char_p, _H, C.c_uint8, C.c_size_t, _F)),
        ("read", C.CFUNCTYPE(C.c_char_p, _H, C.c_char_p, C.c_size_t, _F, _F)),
        ("admit", C.CFUNCTYPE(C.c_char_p, _H, C.c_uint64)),
        ("swap_full", C.CFUNCTYPE(C.c_char_p, _H, _U8, C.c_size_t, _F, C.c_size_t)),
    ]


def _check(error, *args):
    if error is not None:
        raise RuntimeError(error.decode(errors="replace"))


def _library():
    lib = C.CDLL(str(library_path("libengine_b")))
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
        modes = ("auto", "scalar", "avx512", "avx2", "neon")
        if (backend not in modes or type(threads) is not int or not 0 <= threads <= 4
                or type(cap_bytes) is not int or not 0 < cap_bytes <= 2_000_000_000):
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
            p3b_gate.prepare(export, shared)
            # Bound reads even if a path was replaced after manifest verification.
            raw = []
            for path, limit in ((files["packed"], 10_616_832), (files["scales"], 8 << 20),
                                (shared, 28 + 235_008 * 4)):
                with path.open("rb") as f:
                    data = f.read(limit + 1)
                if len(data) > limit:
                    raise ValueError(f"oversize model span: {path.name}")
                if path != shared and hashlib.sha256(data).hexdigest() != p3b_gate.HASHES[path.name]:
                    raise ValueError(f"{path.name} SHA-256 mismatch")
                raw.append(data)
            spans = _Spans(*(v for data in raw for v in (data, len(data))))
            self._lib.hmb_open_v1(C.byref(self._handle), C.byref(spans), C.byref(request), C.byref(info))
        self.close = weakref.finalize(self, self._lib.hmb_close_v1, self._handle)
        # Copy function addresses while the native handle is alive. Python
        # must never dereference a freed handle even to resolve an operation.
        self._owner = _Owner.from_buffer_copy(C.string_at(self._handle, C.sizeof(_Owner)))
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
        if type(delta) is not int or not 0 <= delta < 2**64:
            raise ValueError("invalid memory reservation")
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
        _check(self._owner.swap_full(self._engine, raw.ctypes.data_as(_U8),
                                     raw.size, _floats(values), values.size))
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
        if not np.isfinite(logits).all():
            raise RuntimeError("nonfinite Engine B logits")
        self._prefix = data
        return logits

    def _append(self, prefix, token):
        """Only the sequence owner appends. Refill after a slide, swap or changed prefix."""
        if not isinstance(prefix, bytes) or len(prefix) > 512 or not 0 <= token <= 255:
            raise ValueError("invalid token or prefix")
        data = (prefix + bytes([token]))[-512:]
        # A new sequence overwrites row zero before any K/V is read. All
        # subsequent rows require an exact match to the owner's live prefix.
        if self.read is not None or (prefix and prefix != self._prefix) or len(prefix) == 512:
            return self.forward(data)[-1]
        return self._decode_last(data)

    def _decode_last(self, data):
        self._prefix = b""
        logits = np.empty(256, dtype=np.float32)
        _check(self._owner.step(self._engine, data[-1], len(data) - 1, _floats(logits)))
        if not np.isfinite(logits).all():
            raise RuntimeError("nonfinite Engine B logits")
        self._prefix = data
        return logits


class StandaloneEngine(EngineB):
    """W13 diagnostic compatibility. Only repeat the last verified position."""

    def forward_step(self, token, pos):
        if not self._prefix or pos != len(self._prefix) - 1 or token != self._prefix[-1]:
            raise ValueError("invalid token or missing KV prefix")
        if self.read is not None:
            return self.forward(self._prefix)[-1]
        return self._decode_last(self._prefix)
