"""K23. A fixed two-channel Hadamard transform at the final binary down-projection."""
import hashlib
import math
from pathlib import Path
import resource
import time

import numpy as np
import torch
import train as stock
from k13 import verified_data
from k13.data import require
from lanes import rendezvous

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
END = 408005
STOP = END + 256 * 65


SCALE = 2 ** -0.5


def transform(z):
    """Write the two halves directly into a single FP32 output (12 MiB at 2×512×3072)."""
    a, b = z.chunk(2, dim=-1)
    y = torch.empty_like(z)
    u, v = y.chunk(2, dim=-1)
    torch.add(a, b, out=u)
    torch.sub(a, b, out=v)
    return y.mul_(SCALE)


class Hadamard(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z):
        return transform(z)

    @staticmethod
    def backward(ctx, grad):
        # Match autograd's order exactly, scaling before adding. Work on
        # our own buffer. Save at most 128 rows of one half (0.75 MiB).
        y = torch.empty_like(grad, memory_format=torch.contiguous_format)
        torch.mul(grad, SCALE, out=y)
        for rows in y.view(-1, y.size(-1)).split(128):
            a, b = rows.chunk(2, dim=-1)
            saved = a.clone()
            a.add_(b)
            torch.sub(saved, b, out=b)
            del saved
        return y


def mix(z):
    return Hadamard.apply(z) if torch.is_grad_enabled() else transform(z)


class PairedDown(stock.QLinear):
    """Preserve parameter identity, traversal order and QLinear membership."""

    def __init__(self, original):
        torch.nn.Module.__init__(self)
        self.weight = original.weight

    def forward(self, z):
        return torch.nn.functional.linear(mix(z), self.weight)


def start(seed, treatment=False, full=False):
    torch.manual_seed(seed)
    model = stock.Tiny(12, 768) if full else stock.Tiny(3, 64)
    if treatment:
        last = model.blocks[-1]
        last.fc2 = PairedDown(last.fc2)
    trainer = stock.BiVote(model, seed=seed, fast_sync=True, fast_ns3=True)
    return model, trainer


def initial_hash(m, tr):
    require(not tr.opt.state and tr.step_n == 0, "not fresh")
    return fingerprint(state(m, tr))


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


@torch.no_grad()
def forward_time(m, x, count=200):
    for _ in range(20):
        m(x)
    before = time.perf_counter()
    for _ in range(count):
        m(x)
    return time.perf_counter() - before


def memory():
    status = Path("/proc/self/status").read_text().splitlines()
    swap = next(int(s.split()[1]) for s in status if s.startswith("VmSwap:"))
    return {"peak_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "swap_bytes": swap * 1024}


def arm(seed, treatment, fd):
    train, panels = data()
    m, tr = start(seed, treatment)
    receipt = dict(seed=seed, init=seed, treatment=treatment,
                   initial=initial_hash(m, tr), panels=fingerprint(panels))
    elapsed = {"text": 0.}
    hashes, scores = {}, {}
    for j, role in enumerate(("A", "B")):
        stream = train[role]
        digest = hashlib.sha256()
        for i in range(384):
            w = stream.next()
            digest.update(w.numpy().tobytes())
            x, y = w[:, :-1], w[:, 1:]
            before = time.perf_counter()
            update(m, tr, x, y, (384*j + i) / 768)
            elapsed["text"] += time.perf_counter() - before
        require(stream.passes == 0 and stream.pos == 393216, "text wrap")
        hashes[role] = digest.hexdigest()
        scores["A_after_" + role] = bpb(m, panels["A"])
    require(tr.step_n == 768, "incomplete schedule")
    scores["B_after_B"] = bpb(m, panels["B"])
    receipt.update(rendezvous(fd))
    elapsed["forward"] = forward_time(m, panels["B"][:1, :-1])
    return dict(receipt, scores=scores, seconds=elapsed, batches=hashes, steps=tr.step_n,
                **memory())
