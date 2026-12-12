"""Optional offline T4 compile certification (tested with Triton 3.5.1).

No CUDA context, GPU launch or timing. Generates no model/results binaries.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget

from bivote_fuse_triton import _update


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    signature = dict(ST="*u8", EVID="*i8", GT="*fp32", RND="*fp32", BITS="*u8",
                     EVID_OUT="*i8", COUNT="*i32", GAMMA="fp32", AMOUNT="fp32", SCALE="fp32")
    variants = []
    for rows, cols in ((2304,768), (768,768), (3072,768), (768,3072)):
        s0, s1 = (1,rows) if rows > cols else (cols,1)
        for margin, device_stats, audit in ((False, False, False), (True, False, False),
                                             (False, True, True), (True, True, True)):
            gated = margin and device_stats
            constants = dict(N=rows*cols, COLS=cols, GS0=s0, GS1=s1,
                             GAMMA_PTR=gated, SCALE_PTR=gated, AMOUNT_PTR=device_stats,
                             UPPER=64, LOWER=-64, RESET=32, MARGIN=margin, BLOCK=1024)
            sig = {key: signature.get(key, "constexpr") for key in _update.arg_names}
            if device_stats:
                sig["AMOUNT"] = "*fp64"
            if gated:
                sig["GAMMA"] = sig["SCALE"] = "*fp64"
            if audit:
                sig["ALARMS"] = "*i32"
            else:
                constants["ALARMS"] = None
            compiled = triton.compile(ASTSource(_update, sig, constants),
                                      target=GPUTarget("cuda",75,32),
                                      options={"num_warps":4, "enable_fp_fusion":False})
            ptx = compiled.asm["ptx"]
            assert ".target sm_75" in ptx and "cubin" in compiled.asm
            assert not re.search(r"\b(?:fma|mad)\.[^\s;]*f32", ptx), "FP32 contraction"
            assert re.search(r"\b(?:atom|red)\.[^\s;]*add[^\s;]*", ptx), "Missing integer count reduction"
            if audit:
                assert re.search(r"\b(?:atom|red)\.[^\s;]*or\.b32", ptx), "Missing audit"
            rec = dict(shape=[rows,cols], strides=[s0,s1], margin=margin, sm=75,
                       device_stats=device_stats, audit=audit,
                       cubin_bytes=len(compiled.asm["cubin"]), no_fp32_fma=True)
            print(json.dumps(rec), flush=True)
            variants.append(rec)
    result = dict(status="PASS", triton=triton.__version__, target="sm75", gpu_launched=False,
                  kernel_source_sha256=hashlib.sha256(
                      Path(__file__).with_name("bivote_fuse_triton.py").read_bytes()).hexdigest(),
                  variants=variants)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("S-W19 SM75 OFFLINE COMPILE PASS:", len(variants), "variants, no GPU launch or timing performed")


if __name__ == "__main__":
    main()
