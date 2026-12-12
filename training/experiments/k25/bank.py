"""Sparse append-only sign codes with a disposable collision-resolving index."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import require


@lru_cache(maxsize=1)
def native():
    require(sys.byteorder == "little", "little endian required")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "bank.so"
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-O3", "-fPIC",
                        "-shared", str(Path(__file__).with_suffix(".cpp")), "-o", str(path)],
                       check=True)
        dll = ct.CDLL(str(path))
    ptr, u64 = ct.c_void_p, ct.c_uint64
    dll.insert_rows.argtypes = [ptr, u64, ptr, u64, ptr, ptr, u64]
    dll.insert_rows.restype = u64
    dll.read_rows.argtypes = [ptr, u64, ptr, ptr, u64, u64, ptr]
    dll.read_rows.restype = None
    return dll


def keys(x):
    """One lossless little-endian suffix per eligible token, restarting each row."""
    require(x.ndim == 2 and x.dtype == torch.int64 and x.device.type == "cpu"
            and 0 < x.shape[1] <= 512 and len(x) > 0, "invalid inputs")
    # Embedding lookup validates the byte range in the model before this call.
    raw = x.byte().numpy()
    if x.shape[1] < 8:
        return np.empty(0, np.uint64)
    windows = np.lib.stride_tricks.sliding_window_view(raw, 8, axis=1)
    return windows.copy().view(np.uint64).reshape(-1)


class BankFull(ValueError):
    """The entire write set was refused. Reads and training can continue."""


class Bank:
    def __init__(self, bits=24, *, frozen=False):
        require(type(bits) is int and 4 <= bits <= 24, "invalid index size")
        self.dll = native()
        self.frozen = frozen
        self.slots = 1 << bits
        self.capacity = self.slots * 5 // 8
        self.index = np.zeros(self.slots, dtype=np.uint32)
        self.rows = np.empty((self.capacity, 2), dtype=np.uint64)
        self.size = np.uint64(0)

    @property
    def live(self):
        return self.rows[:int(self.size)]

    @property
    def reserved_bytes(self):
        return self.index.nbytes + self.rows.nbytes + self.size.nbytes

    def read(self, x):
        k = keys(x)
        out = torch.empty((*x.shape, 64), dtype=torch.float32, device="cpu")
        self.dll.read_rows(self.index.ctypes.data, self.slots, self.rows.ctypes.data,
                           k.ctypes.data, *x.shape, out.data_ptr())
        return out

    def learn(self, x, gradient):
        k = keys(x)
        room = self.capacity - int(self.size)
        if len(k) > room:
            # Only the edge needs exact counting. A hit always has a nonzero
            # lane, even for key or code zero. Keep the original insertion order.
            missing = self.read(x)[:, 7:, 0].reshape(-1).numpy() == 0
            if np.unique(k[missing]).size > room:
                raise BankFull("bank capacity exhausted")
        code_ptr = None
        if not self.frozen:
            require(gradient.shape == (*x.shape, 64) and gradient.dtype == torch.float32
                    and gradient.device.type == "cpu", "invalid gradient")
            grad = gradient.detach().numpy()[:, 7:]
            require(np.isfinite(grad).all(), "nonfinite gradient")
            codes = np.packbits(grad < 0, axis=-1, bitorder="little").view(np.uint64).reshape(-1)
            code_ptr = codes.ctypes.data
        self.size = np.uint64(self.dll.insert_rows(
            self.index.ctypes.data, self.slots, self.rows.ctypes.data, int(self.size),
            k.ctypes.data, code_ptr, len(k)))

    def clear(self):
        self.index.fill(0)
        self.live.fill(0)
        self.size = np.uint64(0)

    def shuffle(self, seed):
        # Reassign values once. Preserve all keys, hit opportunities and code multiset.
        codes = self.live[:, 1]
        before = codes.copy()
        np.random.default_rng(seed + 50000).shuffle(codes)
        return float(np.mean(codes != before))
