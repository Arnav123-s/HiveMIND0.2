"""Compile every inherited T4 kernel plus S-W26 at the actual head size."""
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import w22_sm75
from w26_kernels import _prepare
from w26_rotary import _rotary


def check(fn, signature, *values):
    types = signature.split() + ["constexpr"] * len(values)
    sig = dict(zip(fn.arg_names, types, strict=True))
    constants = dict(zip(fn.arg_names[-len(values):], values))
    for k, v in sig.items():
        if v == "None":
            sig[k], constants[k] = "constexpr", None
    kernel = triton.compile(ASTSource(fn, sig, constants), target=GPUTarget("cuda", 75, 32),
                            options={"num_warps": 4, "enable_fp_fusion": False})
    ptx = kernel.asm["ptx"]
    assert kernel.asm["cubin"] and ".target sm_75" in ptx
    assert not re.search(r"\b(?:fma|mad)\.[^\s;]*f32", ptx)
    if fn == _prepare:
        assert "div.rn.f32" in ptx and "cvt.rn.f16.f32" in ptx
        assert re.search(r"\b(?:red|atom)\..*or\.b32", ptx)
    else:
        assert "f16" not in ptx and "atom." not in ptx
        assert all(op + ".rn.f32" in ptx for op in ("mul", "add"))
        if not constants["BACKWARD"]:
            assert "sub.rn.f32" in ptx
    print(fn.__name__, constants, len(kernel.asm["cubin"]), "bytes")


if __name__ == "__main__":
    w22_sm75.main()
    check(_prepare, "*fp32 *u8 *fp32 *fp32 *fp32 *fp16 *i32 i32", 1024)
    contiguous = (393216, 32768, 64, 1)
    transposed = (393216, 64, 768, 1)
    interleaved = (1179648, 64, 2304, 1)
    check(_rotary, "*fp32 *fp32 *fp32 None *fp32 *fp32 i32",
          512, 12, 64, False, contiguous, contiguous, (), 256)
    for strides in (contiguous, transposed, interleaved):
        check(_rotary, "*fp32 *fp32 *fp32 *fp32 *fp32 *fp32 i32",
              512, 12, 64, True, strides, strides, strides, 256)
    print("S-W26 SM75 offline compilation passed on Triton", triton.__version__)
