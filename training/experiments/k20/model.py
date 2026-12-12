"""Context-512 binary training and plain scoring. The only change is at the tied head."""
import hashlib
import math
from pathlib import Path
import resource
import time

import numpy as np
import torch
import torch.nn.functional as F
import train as stock
from k13 import verified_data
from k13.data import require

from suffix import apply

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
CTX, BATCH, STEPS = 512, 2, 384
END, ROWS, BURN = 408005, 96, 256
STOP = END + ROWS * (CTX+1)
require(stock.CTX == CTX, "context pin")


class Continuation(stock.Tiny):
    def forward(self, x):
        return apply(x, super().forward(x))

    next_piece = forward


def start(seed, treatment=False, full=False):
    torch.manual_seed(seed)
    cls = Continuation if treatment else stock.Tiny
    model = cls(12, 768) if full else cls(3, 64)
    trainer = stock.BiVote(model, seed=seed, fast_sync=True, fast_ns3=True)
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


def margin_loss(m, x, y):
    """Pinned trainer's one-chunk, all-target case with the adjusted head."""
    logits, y = m(x).flatten(0, 1), y.flatten()
    with torch.no_grad():
        true = logits.gather(1, y[:, None]).squeeze(1)
        other = logits.detach().clone()
        other.scatter_(1, y[:, None], -torch.inf)
        margin = true - other.amax(dim=1)
        gates = .05 + .95 * ((5. - margin) / 3.).clamp(0, 1)
        rho = max(.05, min(1., gates.mean().item()))
    loss = (gates * F.cross_entropy(logits, y, reduction="none")).sum() / y.numel()
    return loss, rho, max(.35, min(1., rho / .25))


def update(m, tr, x, y, done):
    fn = margin_loss if isinstance(m, Continuation) else stock.chunked_margin_gated_loss
    loss, _, tr.margin_scale = fn(m, x, y)
    tr.step(loss, done=done)
    require(math.isfinite(loss.item()), "nonfinite margin loss")


def data():
    corpus = verified_data()
    train, panels = {}, {}
    require(set(corpus.streams) == {"A", "B"}, "unexpected stream")
    for role in ("A", "B"):
        stream = np.frombuffer(corpus.streams[role], np.uint8)
        train[role] = stock.SequentialBatches(stream, END, BATCH, CTX)
        panels[role] = torch.from_numpy(stream[END:STOP].astype(np.int64)).view(ROWS, CTX+1)
    return train, panels


@torch.no_grad()
def bpb(m, panel):
    """Every scored prediction has 257–512 input bytes, no updates or weighting."""
    require(panel.shape == (ROWS, CTX+1), "invalid panel")
    losses = []
    for w in panel.split(BATCH):
        logits = m(w[:, :-1])[:, BURN:]
        targets = w[:, BURN+1:]
        losses.append(F.cross_entropy(logits.flatten(0, 1), targets.flatten(), reduction="sum").item())
    return math.fsum(losses) / (ROWS * (CTX-BURN) * math.log(2))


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


def arm(seed, name, pilot=False):
    require(name in ("control", "k20"), "unknown condition")
    train, panels = data()
    m, tr = start(seed, name == "k20")
    result = dict(seed=seed, arm=name, initial=fingerprint(state(m, tr)),
                  panels=fingerprint(panels), pilot=pilot)
    if pilot:
        # Score training bytes only. Include the same three panel evaluations.
        panels = {k: torch.from_numpy(s.stream[:ROWS*(CTX+1)].astype(np.int64)).view_as(panels[k])
                  for k, s in train.items()}
    elapsed = {"text": 0.}
    loop_s = 0.
    hashes = {}
    count = 96 if pilot else STEPS
    for j, role in enumerate(("A", "B")):
        stream = train[role]
        digest = hashlib.sha256()
        before_loop = time.perf_counter()
        for i in range(count):
            w = stream.next()
            digest.update(w.numpy().tobytes())
            x, y = w[:, :-1], w[:, 1:]
            before = time.perf_counter()
            update(m, tr, x, y, (STEPS*j + i) / (2*STEPS))
            elapsed["text"] += time.perf_counter() - before
        loop_s += time.perf_counter() - before_loop
        require(stream.passes == 0 and stream.pos == count*BATCH*CTX, "text wrap")
        hashes[role] = digest.hexdigest()
        result["a_after_" + role.lower()] = bpb(m, panels["A"])
    require(tr.step_n == 2*count, "incomplete schedule")
    result["b_after_b"] = bpb(m, panels["B"])
    elapsed["forward"] = forward_time(m, panels["B"][:1, :-1])
    if pilot:
        for key in ("a_after_a", "a_after_b", "b_after_b"):
            require(math.isfinite(result.pop(key)), "nonfinite timing probe")
    return dict(result, seconds=elapsed, batches=hashes, steps=tr.step_n, loop_s=loop_s, **memory())
