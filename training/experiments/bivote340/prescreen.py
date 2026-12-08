"""Replay one recorded raw evidence matrix through the actual BiVote updater.

Input .pt (torch tensor-only dict): evidence (raw FP32 gradient before NS-3),
counters (int8), bits (0/1 uint8). Optional margin_scale, done, eta_mult,
updater_rng (CPU or selected-device torch.Generator state). The same starting
state and stochastic rounding stream are used in each arm.
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from .. import train as CH
from .folded import rectangular_ns3


class SingleTable(torch.nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.table = CH.QLinear(shape[1], shape[0])

    def qlinears(self):
        return [self.table]


def replay(record, device="cpu"):
    g = record["evidence"].to(device)
    counters = record["counters"].to(device)
    bits = record["bits"].to(device)
    if (g.ndim != 2 or g.shape[0] == g.shape[1]
            or not g.numel() or g.dtype != torch.float32 or not g.isfinite().all()
            or counters.shape != g.shape or counters.dtype != torch.int8
            or bits.shape != g.shape or bits.dtype != torch.uint8
            or not ((bits == 0) | (bits == 1)).all()):
        raise ValueError("expected matching rectangular FP32 evidence, int8 counters and uint8 bits")
    margin_scale = float(record.get("margin_scale", 1.))
    done = float(record.get("done", 0.))
    eta_mult = float(record.get("eta_mult", 1.))
    if not .35 <= margin_scale <= 1. or not 0. <= done <= 1. or not eta_mult > 0.:
        raise ValueError("invalid updater scalars")
    results = []
    for folded in (False, True):
        trainer = CH.BiVote(SingleTable(g.shape).to(device), rectangular_ns3=rectangular_ns3 if folded else None)
        trainer.bits[0] = bits.clone()
        trainer.evid[0] = counters.clone()
        trainer.margin_scale = margin_scale
        trainer.eta_mult[0] = eta_mult
        if "updater_rng" in record:
            trainer.rng.set_state(record["updater_rng"].cpu())
        trainer.install()
        trainer.layers[0].weight.grad = g.clone()
        trainer.finish(done=done)
        results.append((trainer.bits[0] != bits, trainer.evid[0]))
    (old_flip, old_e), (new_flip, new_e) = results
    disagree = old_flip != new_flip
    n = int(disagree.sum())
    delta = (old_e.int() - new_e.int()).abs()
    return dict(weights=g.numel(), shape=list(g.shape), device=str(g.device),
                margin_scale=margin_scale, done=done, eta_mult=eta_mult,
                current_flips=int(old_flip.sum()), folded_flips=int(new_flip.sum()),
                flip_agreement_pct=100 * (g.numel() - n) / g.numel(),
                disagreements=n,
                largest_counter_deviation_among_disagreements=int(delta[disagree].max()) if n else None)


def fixture():
    # Reproducible synthetic recording with counters close to both boundaries.
    rng = torch.Generator().manual_seed(340)
    shape = (32, 128)
    return dict(evidence=torch.randn(shape, generator=rng),
                counters=torch.randint(-75, 76, shape, generator=rng, dtype=torch.int8),
                bits=torch.randint(0, 2, shape, generator=rng, dtype=torch.uint8),
                margin_scale=.76, done=.125, eta_mult=1.)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--record", help="tensor-only torch recording")
    source.add_argument("--fixture", action="store_true", help="deterministic synthetic recording")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    data = fixture() if a.fixture else torch.load(a.record, map_location="cpu", weights_only=True)
    print(json.dumps(replay(data, a.device), indent=2))


if __name__ == "__main__":
    main()
