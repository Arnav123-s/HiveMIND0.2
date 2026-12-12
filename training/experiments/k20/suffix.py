"""One sparse addition per position, with an independent slow oracle."""
import ctypes as c
import os
from pathlib import Path

import torch

_native = c.CDLL(str(Path(os.environ["K20_TEMP"]) / "suffix.so")).evidence
_native.argtypes = (c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_void_p, c.c_void_p)
_native.restype = None


def apply(x, logits, begin=0):
    """x includes the prefix. logits covers [begin,T), in fresh FP32 storage."""
    rows, length = x.shape
    if not (type(begin) is int and 0 <= begin < length <= 512 and rows > 0
            and x.device.type == logits.device.type == "cpu" and logits.dtype == torch.float32
            and logits.shape == (rows, length - begin, 256)):
        raise ValueError("invalid CPU byte context")
    raw = x.to(torch.uint8).contiguous()
    idx = torch.empty((rows, length - begin, 1), dtype=torch.long)
    bonus = torch.empty_like(idx, dtype=torch.float32)
    _native(raw.data_ptr(), rows, length, begin, idx.data_ptr(), bonus.data_ptr())
    # The residual is independent of the model. scatter_add_ retains a unit
    # Jacobian into the tied head, including at the selected coordinates.
    return logits.scatter_add_(-1, idx, bonus)


def reference(x, logits, begin=0):
    """Search byte strings by descending length, including overlapping matches."""
    for r, row in enumerate(x.tolist()):
        raw = bytes(row)
        for t in range(max(130, begin), len(row)):
            end = t + 1 - 128
            for n in range(8, 2, -1):
                pos = raw.rfind(raw[t+1-n:t+1], 0, end)
                if pos >= 0:
                    logits[r, t-begin, raw[pos+n]] += (n-2) / 2
                    break
    return logits
