"""Offline T4 code generation test. No driver or GPU timing required."""
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from w22_kernels import _cast, _mix
from w22_vote import _install, _vote


def check(fn, signature, *constants):
    sig = dict(zip(fn.arg_names, signature.split() + ["constexpr"] * len(constants), strict=True))
    constexprs = dict(zip(fn.arg_names[-len(constants):], constants))
    for name, dtype in sig.items():
        if dtype == "None":
            sig[name], constexprs[name] = "constexpr", None
    src = ASTSource(fn, sig, constexprs)
    kernel = triton.compile(src, target=GPUTarget("cuda", 75, 32),
                            options={"num_warps": 4, "enable_fp_fusion": False})
    ptx = kernel.asm["ptx"]
    assert kernel.asm["cubin"] and ".target sm_75" in ptx
    assert not re.search(r"\b(?:fma|mad)\.[^\s;]*f32", ptx)
    if fn != _install:
        assert ".or.b32" in ptx and re.search(r"\b(?:red|atom)\..*or\.b32", ptx)
    if fn == _vote:
        assert "div.rn.f32" in ptx and ".add.u64" in ptx
        assert "f16" not in ptx
    print(fn.__name__, constexprs, len(kernel.asm["cubin"]), "bytes")


def main():
    check(_cast, "*fp32 *fp16 *i32 i32", 1024)
    check(_mix, "*fp32 *fp32 None *fp16 *i32", 768, 768, False, True, False, 32)
    for rows, cols in ((2304, 768), (768, 768), (3072, 768), (768, 3072)):
        check(_install, "*u8 *fp32 *fp32 *fp32", rows * cols, cols, 1024)
        for last in (False, True):
            half = "None" if last else "*fp16"
            check(_mix, f"*fp32 *fp32 *fp32 {half} *i32",
                  min(rows, cols), max(rows, cols), rows > cols, False, last, 32)
        for transposed in (False, True):
            for coeffs in ("*fp64 *fp64 *fp64", "fp32 *fp64 None"):
                check(_vote, f"*u8 *i8 *fp32 *fp32 *fp32 {coeffs} *u8 *i8 *i64 *i32",
                      rows, cols, transposed, 64, 32, 32)
    print("SM75 offline compilation passed on Triton", triton.__version__)


if __name__ == "__main__":
    main()
