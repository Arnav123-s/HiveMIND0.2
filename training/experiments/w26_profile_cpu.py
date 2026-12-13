"""Profile S-W22 without CUDA. Run on a clean a985689 checkout with --source DIR.

The CPU proxy keeps the original trainer, allocations and autograd graph. Only
kernel launches and the CUDA-only mm signature are adapted. Timings include
these substitutions. Allocation counts exclude their internal temporaries.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function


CHAMPION = "a985689adcc4342e6afb7778a216e353005c42d5"


class CPUKernel:
    """Fill the outputs allocated by the actual W22 launch wrappers."""

    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            with record_function("proxy"):
                self.fn(*args)
        return launch


def mix(x, product, full, half, flags, rows, cols, transposed, poly, last, tile):
    result = -4.7750 * x + 2.0315 * product if poly else 3.4445 * x + product
    if not poly:
        full.copy_(result)
    if not last:
        half.copy_(result)


def vote(bits, old, gv, rms, draw, gamma, eta, scale, new, evidence, count,
         flags, rows, cols, transposed, tau, reset, tile):
    v = gamma * old.float() + eta * ((-gv / rms).clamp(-3, 3) * scale)
    floor = v.floor()
    e = (floor + (draw < v - floor)).clamp(-127, 127)
    up, down = (bits == 0) & (e >= tau), (bits == 1) & (e <= -tau)
    new.copy_(torch.where(up, 1, torch.where(down, 0, bits)))
    evidence.copy_(torch.where(up, reset, torch.where(down, -reset, e)))
    count.copy_((up | down).sum())


def mm(a, b):
    with record_function("proxy"):
        return a.float() @ b.float()


def traffic():
    """Logical reads plus writes per step. Ignore caches, trig tables and scalar loads."""
    block = 12 * 512 * 768 * 4  # one [batch, time, width] FP32 array
    weights = 12 * 12 * 768**2
    # Each Q or K rotation costs 9 arrays (multiplies, +/- and cat), then
    # 15 backward (multiplies, negation, sums, slice copies/zeros and add).
    # Unbind's backward stack costs six more. Fused kernels read and write
    # Q/K once forward and Q/K/V once backward. Exclude allocator prefills.
    # Preparation reads/writes 5 + 12 + 8 + 6 B per weight in separate
    # cast, multiply, divide and half conversion passes, versus 5 + 10 B fused.
    return dict(rope_w22=12 * block * (2 * (9 + 15) + 6), rope_w26=12 * block * (4 + 6),
                preparation_w22=weights * 31, preparation_w26=weights * 15)


def analyze(prof, audit):
    sizes = {"float": 4, "double": 8, "c10::Half": 2, "unsigned char": 1, "signed char": 1,
             "long int": 8, "long": 8, "int": 4, "bool": 1}
    fills, calls = Counter(), Counter()
    for e in prof.events():
        if e.name == "aten::slice_backward" and e.input_shapes[0] == [12, 12, 512, 32]:
            calls["rope_slice_backward"] += 1
        if e.name != "aten::fill_" or e.cpu_parent is None:
            continue
        parent = e.cpu_parent
        if parent.name not in ("aten::empty", "aten::empty_strided", "aten::resize_"):
            continue
        while parent and parent.name != "proxy":
            parent = parent.cpu_parent
        if parent is None:
            dtype = e.input_dtypes[0]
            fills[dtype] += math.prod(e.input_shapes[0]) * sizes[dtype]
            calls["allocation_fills"] += 1
    return dict(call_counts=dict(calls, casts=audit.casts, votes=audit.votes),
                allocation_fill_bytes=dict(fills), total_fill_bytes=sum(fills.values()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.source.resolve() / "training/experiments"))
    import w22_worker
    ch, fp16, _, _ = w22_worker.load_arm(args.source, CHAMPION, True)
    import w22_kernels as k
    import w22_vote as v
    torch.manual_seed(0)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    with (patch.object(k, "_cast", CPUKernel(lambda x, h, *_: h.copy_(x))),
          patch.object(k, "_mix", CPUKernel(mix)),
          patch.object(v, "_install", CPUKernel(lambda b, a, d, w, *_: w.copy_(a[:, None] * b + d[:, None]))),
          patch.object(v, "_vote", CPUKernel(vote)),
          patch.object(fp16, "enable_fp16_matmul", lambda dev: None),
          patch.object(fp16, "mm_fp32", mm)):
        model = ch.Tiny()
        tr = ch.BiVote(model, tensor_cores=True, device_stats=True, t4_v2=True)
        batch = torch.randint(256, (12, 513))

        def update():
            loss, _, tr.margin_scale = ch.chunked_margin_gated_loss(
                model, batch[:, :-1], batch[:, 1:], device_stats=True)
            tr.step(loss)
            return loss.item()

        start = time.perf_counter()
        loss = update()
        wall = time.perf_counter() - start
        tr.precision_audit.casts = tr.precision_audit.votes = 0
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            update()
        results = analyze(prof, tr.precision_audit)
        print(json.dumps(dict(
            source=CHAMPION, torch=torch.__version__, threads=torch.get_num_threads(),
            geometry=dict(layers=12, width=768, batch=12, context=512),
            clock="CPU proxy first update, no CUDA or Triton timing",
            caveat="FP32 CPU GEMMs with half operands, CPU SDPA and Torch launch substitutes "
                   "without Triton alarms. For operation counts only, no parity claims.",
            first_step_s=wall, first_loss=loss, second_step=results,
            estimated_logical_bytes=traffic()), indent=2))


if __name__ == "__main__":
    main()
