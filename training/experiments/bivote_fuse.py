"""S-W7 opt-in one-pass evidence/bit/flip update, with the existing RNG draw.

The CPU reference is an actual fused native loop; CUDA uses an explicit
Triton kernel. There is deliberately no silent eager fallback on the enabled
path (including on compiler or Triton errors). Neither backend changes the
storage format: the binary chassis's logical bits remain uint8 0/1, packed
only when producing the canonical serialized bit stream.
"""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import torch


@lru_cache(maxsize=1)
def _cpu_kernel():
    src = Path(__file__).with_name("bivote_fuse_cpu.c")
    # No Python headers or GPU-dependent packages required. The temporary
    # shared object is process-local and can be unlinked once loaded on Linux.
    with tempfile.TemporaryDirectory(prefix="hive-bivote-fuse-") as temp:
        so = Path(temp) / "vote.so"
        cmd = ["cc", "-std=c11", "-O3", "-fno-fast-math", "-ffp-contract=off",
               "-shared", "-fPIC", "-o", str(so), str(src), "-lm"]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=120)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"S-W7 CPU kernel build failed: {exc.stderr}") from exc
        lib = ctypes.CDLL(str(so))
    lib.hive_bivote_update.argtypes = ([ctypes.c_void_p] * 7 + [ctypes.c_int64] * 4
                                       + [ctypes.c_float] * 3 + [ctypes.c_int] * 4)
    lib.hive_bivote_update.restype = ctypes.c_int64
    return lib


def _signed_byte(n):
    # Eager compares an int8 tensor to an int scalar converted to int8.
    return (int(n) + 128) % 256 - 128


def _coefficient(value, device):
    if isinstance(value, torch.Tensor):
        if value.ndim or value.device != device or value.dtype not in (torch.float64, torch.float32):
            raise ValueError("Expected a floating scalar on the vote device")
        if device.type == "cuda":
            return value  # Triton loads and rounds the scalar. Never sync here.
    return ctypes.c_float(float(value)).value


def fused_vote(st, evid, gt, rnd, gamma, amount, scale, tau, reset, alarms=None):
    """Return new bits, int8 evidence and an exact scalar flip count.

    ``gt`` is the existing post-NS-3 / post-row-RMS vote; ``rnd`` is the
    caller's original torch.rand draw. Apply the margin multiplication only
    when scale is not None. Host or device scalars round to FP32 as in eager.
    Optional step-wide alarms accumulate NaN and infinity before int8 conversion.
    """
    if (st.ndim != 2 or evid.shape != st.shape or gt.shape != st.shape or rnd.shape != st.shape
            or st.dtype != torch.uint8 or evid.dtype != torch.int8
            or gt.dtype != torch.float32 or rnd.dtype != torch.float32
            or not (st.device == evid.device == gt.device == rnd.device)
            or not (st.is_contiguous() and evid.is_contiguous() and rnd.is_contiguous())):
        raise ValueError("S-W7 requires equal-shaped 2D uint8 bits, int8 evidence, FP32 votes/RNG; "
                         "bits, evidence and RNG must be contiguous and all on one device")
    if not -127 <= reset <= 127:
        raise ValueError("S-W7 reset exceeds the int8 evidence range")
    if alarms is not None and (alarms.device != st.device or alarms.dtype != torch.int32
                               or alarms.shape != (2,) or not alarms.is_contiguous()):
        raise ValueError("Expected two contiguous int32 alarm flags on the vote device")
    margin = scale is not None
    gamma, amount, scale = (_coefficient(v, st.device)
                            for v in (gamma, amount, scale if margin else 1.0))
    upper, lower = _signed_byte(tau), _signed_byte(-tau)
    if st.device.type == "cuda":
        if st.numel() > 0x7fffffff:
            raise ValueError("S-W7 CUDA per-layer flip count would overflow int32")
        if __package__:
            from .bivote_fuse_triton import update
        else:
            from bivote_fuse_triton import update
        return update(st, evid, gt, rnd, gamma, amount, scale, margin, upper, lower, reset, alarms)
    if st.device.type != "cpu":
        raise ValueError(f"S-W7 has no fused kernel for {st.device.type}")
    bits = torch.empty_like(st)
    evidence = torch.empty_like(evid)
    count = _cpu_kernel().hive_bivote_update(
        st.data_ptr(), evid.data_ptr(), gt.data_ptr(), rnd.data_ptr(),
        bits.data_ptr(), evidence.data_ptr(), None if alarms is None else alarms.data_ptr(),
        *st.shape, *gt.stride(),
        gamma, amount, scale, margin, upper, lower, reset)
    return bits, evidence, torch.tensor(count, dtype=torch.int64, device=st.device)
