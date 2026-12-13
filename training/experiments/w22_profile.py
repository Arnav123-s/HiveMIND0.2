"""Reproducible S-W3 step breakdown. Run from a worker with S-W3 first on sys.path."""
from collections import Counter
from contextlib import ExitStack, contextmanager
import functools
from unittest.mock import patch

import torch


def measure(ch, fp16, trainer, step, *, cuda=True, extra_spans=()):
    """Exclusive times. CUDA events bracket work on the trainer's current stream.

    Includes stalls when the host cannot keep the stream fed. This is a diagnostic
    step only, never part of the timed race. No CUPTI dependency in Colab.
    """
    from time import perf_counter

    marks, inspected = [], Counter()

    def mark():
        if not cuda:
            return perf_counter()
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    @contextmanager
    def span(label):
        idx = len(marks)
        marks.append([label, mark(), None, idx])
        try:
            yield
        finally:
            marks[idx][2:] = [mark(), len(marks)]

    def trace(obj, name, label):
        fn = getattr(obj, name)

        @functools.wraps(fn)
        def timed(*args, **kwargs):
            if name == "record":
                inspected[args[0]] += sum(v.numel() for v in args[1:])
            with span(label):
                return fn(*args, **kwargs)
        return patch.object(obj, name, timed)

    if cuda:
        torch.cuda.synchronize()
    with (trace(ch, "chunked_margin_gated_loss", "forward + loss"),
          trace(torch.Tensor, "backward", "backward"),
          trace(trainer, "finish", "vote + governor"),
          trace(ch, "ns3", "NS3"),
          trace(trainer, "install", "weight install"),
          trace(trainer.opt, "step", "AdamW"),
          trace(trainer.precision_audit, "record", "numerical scans"),
          trace(trainer.precision_audit, "check", "alarm readback"),
          trace(fp16, "mm_fp32", "half-input GEMMs"),
          ExitStack() as stack,
          span("input, unscale and other")):
        for obj, method, label in extra_spans:
            stack.enter_context(trace(obj, method, label))
        step()
    if cuda:
        torch.cuda.synchronize()
    total, calls = Counter(), Counter()
    children = [0.] * len(marks)
    stack = []
    for i, (label, start, end, stop) in enumerate(marks):
        elapsed = start.elapsed_time(end) if cuda else (end - start) * 1000
        while stack and marks[stack[-1]][3] <= i:
            stack.pop()
        if stack:
            children[stack[-1]] += elapsed
        stack.append(i)
        total[label] += elapsed
        calls[label] += 1
    for (label, *_), child in zip(marks, children):
        total[label] -= child
    return dict(clock="CUDA stream events" if cuda else "CPU, emulated FP16 inputs",
                step_ms=sum(total.values()), exclusive_ms=dict(total.most_common()),
                calls=dict(calls), inspected_elements=dict(inspected))


def kernel_times(step):
    """One separate, unannotated step. Some Colab images restrict CUPTI access."""
    from torch.profiler import ProfilerActivity, profile, supported_activities

    torch.cuda.synchronize()
    if ProfilerActivity.CUDA not in supported_activities():
        step()
        return {"available": False, "reason": "CUDA tracing unavailable"}
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step()
        torch.cuda.synchronize()
    times, calls = Counter(), Counter()
    for e in prof.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            times[e.name] += e.time_range.elapsed_us() / 1000
            calls[e.name] += 1
    return dict(available=bool(times), summed_device_ms=sum(times.values()),
                activities=sum(calls.values()),
                top=[dict(name=k, ms=v, calls=calls[k]) for k, v in times.most_common(20)])


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    import sys

    parser = argparse.ArgumentParser(description="Profile a local S-W3 checkout on CPU")
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source.resolve() / "training/experiments"))
    import train as ch
    import fp16_matmul as fp16

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    fp16.enable_fp16_matmul = lambda dev: None
    fp16.mm_fp32 = lambda a, b: a.float() @ b.float()
    tr = ch.BiVote(ch.Tiny(), tensor_cores=True, device_stats=True)
    batch = torch.randint(0, 256, (12, 513))

    def update():
        loss, _, tr.margin_scale = ch.chunked_margin_gated_loss(
            tr.model, batch[:, :-1], batch[:, 1:], device_stats=True)
        tr.step(loss, 0.)

    update()
    print(json.dumps(measure(ch, fp16, tr, update, cuda=False), indent=2))
