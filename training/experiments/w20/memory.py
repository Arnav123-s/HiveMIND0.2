"""Fresh-process context-512 CPU high-water marks, including Python and PyTorch."""

import argparse
import json
import os
from pathlib import Path

from . import screen


def measure(arm, archive):
    from .stream import stream_logits
    import torch

    raw = screen.data.load_books(archive)[0][:1025]
    rows = torch.frombuffer(bytearray(raw), dtype=torch.uint8).long().unfold(0, 513, 512)
    x, y = rows[:, :-1], rows[:, 1:]
    model, trainer = screen.build(arm, 3101)
    peaks = {"ready": screen.rss()}
    trainer.begin()
    if arm == "S":
        loss, _, scale = screen.train.chunked_margin_gated_loss(model, x, y)
    else:
        loss, _, scale = model.loss(x, y)
    screen.require(torch.isfinite(loss), "forward loss")
    peaks["forward"] = screen.rss()
    loss.backward()
    norms = [float(block.qkv.weight.grad.norm()) for block in model.blocks]
    screen.require(all(0 < n < float("inf") for n in norms), "QKV gradients")
    peaks["backward"] = screen.rss()
    trainer.margin_scale = scale
    trainer.finish(done=0.0)
    peaks["update"] = screen.rss()
    model.eval()
    with torch.inference_mode():
        full = model(x)
        screen.require(full.shape == (2, 512, 256) and full.isfinite().all(), "inference")
        peaks["inference"] = screen.rss()
        error = (full - stream_logits(model, x)).abs().max().item()
        screen.require(error <= 1e-4, "stream mismatch")
        peaks["incremental"] = screen.rss()
    screen.guard()
    return dict(arm=arm, seed=3101, dtype=str(full.dtype), cpu=sorted(os.sched_getaffinity(0)),
                shape=list(x.shape), torch=torch.__version__, loss_nats=float(loss.detach()),
                qkv_gradient_norms=norms, stream_max_abs=error, rss_hwm_bytes=peaks,
                swap_bytes=screen.swap(), output_sha256=screen.digest(full))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["S", "T8", "T16"])
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    screen.configure()
    print(json.dumps(measure(args.arm, args.archive), indent=2, allow_nan=False))
