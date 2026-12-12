"""Shared Tiny model, K18 byte tape and plain cross-entropy. Only the trainer differs."""
import hashlib
import math
from pathlib import Path
import resource

import numpy as np
import torch
import train as stock
from k13 import verified_data
from k13.data import require
import adapted

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
END = 408005
STOP = END + 256 * 65


def start(seed, treatment=False, full=False):
    torch.manual_seed(seed)
    model = stock.Tiny(12, 768) if full else stock.Tiny(3, 64)
    cls = adapted.BiVote if treatment else stock.BiVote
    trainer = cls(model, seed=seed, fast_sync=True, fast_ns3=True)
    return model, trainer


def state(m, tr):
    return dict(model=m.state_dict(), optimizer=tr.opt.state_dict(), rng=torch.get_rng_state(),
                votes=tr.rng.get_state(), bits=tr.bits, evid=tr.evid, alpha=tr.alpha,
                beta=tr.beta, alpha_0=tr.alpha_0, eta_mult=tr.eta_mult, step_n=tr.step_n,
                flips=tr.flips, margin_scale=tr.margin_scale)


def restore(m, tr, data):
    m.load_state_dict(data["model"])
    tr.opt.load_state_dict(data["optimizer"])
    torch.set_rng_state(data["rng"])
    tr.rng.set_state(data["votes"])
    for name in ("bits", "evid", "alpha_0", "eta_mult", "step_n", "flips", "margin_scale"):
        setattr(tr, name, data[name])
    with torch.no_grad():
        for name in ("alpha", "beta"):
            for dst, src in zip(getattr(tr, name), data[name], strict=True):
                dst.copy_(src)


def fingerprint(obj):
    h = hashlib.sha256()

    def visit(x):
        if torch.is_tensor(x):
            a = x.detach().numpy()
            h.update(str((a.shape, a.dtype)).encode())
            h.update(a.tobytes())
        elif isinstance(x, (tuple, list, dict)):
            h.update(str(type(x)).encode())
            for item in (x.items() if isinstance(x, dict) else x):
                visit(item)
        else:
            h.update(repr(x).encode() + b"\0")
    visit(obj)
    return h.hexdigest()


def update(m, tr, x, y, done):
    loss, _, tr.margin_scale = stock.chunked_margin_gated_loss(m, x, y)
    tr.step(loss, done=done)
    require(math.isfinite(loss.item()), "nonfinite margin loss")


def data():
    corpus = verified_data()
    train, panels = {}, {}
    require(set(corpus.streams) == {"A", "B"}, "unexpected stream")
    for role, raw in corpus.streams.items():
        stream = np.frombuffer(raw, np.uint8)
        train[role] = stock.SequentialBatches(stream, END, 16, 64)
        panels[role] = torch.from_numpy(stream[END:STOP].astype(np.int64)).view(256, 65)
    return train, panels


@torch.no_grad()
def bpb(m, panel):
    # Equal sized blocks, plain CE, 256 * 64 targets.
    return math.fsum(stock.chunked_ce_loss(m, w[:, :-1], w[:, 1:]).item()
                     for w in panel.split(16)) / (16 * math.log(2))


def memory():
    status = Path("/proc/self/status").read_text().splitlines()
    swap = next(int(s.split()[1]) for s in status if s.startswith("VmSwap:"))
    return {"peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "swap_bytes": swap * 1024}
