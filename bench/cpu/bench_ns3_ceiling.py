"""S-W12 arithmetic probe. Replay one 1x128 gradient across all 48 projections.

Excludes BiVote, Adam, reinstall and checkpoint I/O. No parameters are updated.
"""
import argparse
from pathlib import Path
import resource
from statistics import median
import sys
from time import perf_counter

import torch

from benchmark_p3 import git_rev, hardware, sha256, write_json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "experiments"))
import ondevice
import train

TOKENS = 128


def gflop(shapes):
    """GEMMs count two operations per MAC. QR includes forming thin Q."""
    def ns3(m, n):
        # Per iteration: X X^T, A A, B X. The trainer transposes tall inputs.
        s = min(m, n)
        return 3 * (4 * m * n * s + 2 * s**3)

    r = TOKENS
    projection = sum(2 * m * n * r for m, n in shapes)
    qr = sum(4 * m * r**2 - 4 * r**3 / 3 for m, n in shapes)
    rx = sum(2 * r**2 * n for m, n in shapes)
    dense = sum(ns3(m, n) for m, n in shapes)
    reduced = sum(ns3(r, n) for m, n in shapes)
    return dict(projection_fwd_bwd=3 * projection / 1e9, dense_ns3=dense / 1e9,
                qr=qr / 1e9, qt_g=projection / 1e9, rx=rx / 1e9,
                reduced_ns3=reduced / 1e9, expand=projection / 1e9)


def run(export, threads, repeats):
    torch.set_num_threads(threads)
    torch.manual_seed(7)
    model, _, manifest = ondevice.load(export)
    model.requires_grad_(True)
    layers = model.qlinears()
    data = (ROOT / "README.md").read_bytes()[4096:4096 + TOKENS + 1]
    ids = torch.tensor(list(data))[None, :]
    io = {}

    def capture(layer, inputs, output):
        output.retain_grad()
        io[layer] = inputs[0].detach()[0], output

    def backward():
        model.zero_grad(set_to_none=True)
        loss, _, _ = train.chunked_margin_gated_loss(model, ids[:, :-1], ids[:, 1:], chunk=32)
        loss.backward()

    # Four head chunks, one accumulated dY per QLinear. Remove the hooks
    # before timing the common forward/backward. All replays use fixed weights.
    hooks = [layer.register_forward_hook(capture) for layer in layers]
    backward()
    for hook in hooks:
        hook.remove()
    if len(io) != 48:
        raise RuntimeError("expected all 48 projections")
    factors = [(layer, io[layer][0], io[layer][1].grad[0].T) for layer in layers]
    io.clear()

    @torch.no_grad()
    def replay(method):
        errors = []
        for layer, x, dy_t in factors:
            g = layer.weight.grad
            if method == "dense":
                train.ns3(g)
                continue
            q, r = torch.linalg.qr(dy_t, mode="reduced")
            small = q.T @ g if method == "qt_g" else r @ x
            if method == "check":
                errors.append(((q @ small - g).norm() / g.norm()).item())
            else:
                q @ train.ns3(small)
        return errors

    errors = replay("check")
    if not all(e < 1e-5 for e in errors):
        raise RuntimeError(f"QR reconstruction failed: {errors}")
    methods = ["dense", "qt_g", "rx"]
    samples = []
    for i in range(repeats + 1):  # discard one warm-up
        times = {}
        start = perf_counter()
        backward()
        times["forward_backward"] = perf_counter() - start
        for method in methods if i % 2 else reversed(methods):
            start = perf_counter()
            replay(method)
            times[method] = perf_counter() - start
        if i:
            samples.append(times)
    med = {k: median(s[k] for s in samples) for k in samples[0]}
    full = {k: med["forward_backward"] + med[k] for k in methods}
    return dict(git_at_run=git_rev(), script_sha256=sha256(Path(__file__)),
                hardware=hardware(), torch=torch.__version__, threads=threads,
                packed_sha256=manifest["packed_sha256"], readme_offset=4096, tokens=TOKENS,
                head_chunk=32, projections=len(layers), max_rx_relative_error=max(errors),
                gflop=gflop([layer.weight.shape for layer in layers]),
                samples_s=samples, median_s=med,
                arithmetic_speedup={k: full["dense"] / full[k] for k in methods[1:]},
                common_overhead_budget_s_for_1_5x={
                    k: 2 * full["dense"] - 3 * full[k] for k in methods[1:]},
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                excluded="hook overhead, BiVote, Adam, reinstall, checkpoint I/O")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.threads, args.repeats) < 1:
        parser.error("threads and repeats must be positive")
    write_json(args.output, run(args.export, args.threads, args.repeats))
