"""C1 only. Inputs are independent rows, including at the A/B seam."""
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import time

import numpy as np
import torch
import train as stock
import micro_lab as lab
from k13 import verified_data
from k13.data import require
from sources import sha

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
stock.CTX = 64
END = 408005
STOP = END + 256 * 65


def shift(z):
    # The copy at index zero preserves the opcode, with no wrap or persistent state.
    k = z.shape[-1] // 4
    out = z.clone()
    out[:, 1:, :k] = z[:, :-1, :k]
    return out


class ShiftedNorm(torch.nn.LayerNorm):
    """Reuse the stock parameters and state_dict keys, avoiding a hook on every call."""
    def forward(self, x):
        return shift(super().forward(x))


def enable(model):
    original = model.blocks[0].ln1
    norm = ShiftedNorm(original.normalized_shape, eps=original.eps)
    norm.weight, norm.bias = original.weight, original.bias
    model.blocks[0].ln1 = norm


def start(seed, treatment=False, full=False):
    torch.manual_seed(seed)
    model = stock.Tiny(12, 768) if full else stock.Tiny(3, 64)
    trainer = stock.BiVote(model, seed=seed, fast_sync=True, fast_ns3=True)
    if treatment:
        enable(model)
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


def key(prompt):
    payload = prompt[2:]
    return min(payload, payload[::-1])


def holdout():
    # The upstream set has one reversal collision. Keep the same operation counts.
    rng = random.Random(9004)
    seen, held = set(), []
    for p, a in lab.held_set("copyrev", 2048):
        op = p[:2]
        while key(p) in seen or p[:2] != op:
            p, a = lab.gen_example("copyrev", rng)
        seen.add(key(p))
        held.append((p, a))
    groups = [[example for example in held if example[0].startswith(op)] for op in ("C:", "R:")]
    require(list(map(len, groups)) == [1000, 1048] and len(seen) == 2048, "bad held set")
    return groups, seen


class Tasks:
    def __init__(self, seed):
        self.rng = random.Random(20000 + seed)
        self.groups, self.banned = holdout()
        self.digest = sha(json.dumps(self.groups).encode())
        self.rejected = 0
        self.draws = 0

    def batch(self):
        # Worker is single-threaded. Restore the stock generator even on error.
        original = lab.gen_example

        def filtered(task, rng):
            while True:
                p, a = original(task, rng)
                if key(p) not in self.banned:
                    self.draws += 1
                    return p, a
                self.rejected += 1

        lab.gen_example = filtered
        try:
            return lab.make_batch("copyrev", self.rng, 64)
        finally:
            lab.gen_example = original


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


def arm(seed, init, treatment):
    train, panels = data()
    tasks = Tasks(seed)
    m, tr = start(init, treatment)
    receipt = dict(seed=seed, init=init, shifted=treatment, held=tasks.digest,
                   initial=fingerprint(state(m, tr)), panels=fingerprint(panels))
    elapsed = {"text": 0., "task": 0.}
    hashes = {}
    scores = {}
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
    scores["B_after_B"] = bpb(m, panels["B"])
    elapsed["forward"] = forward_time(m, panels["B"][:1, :-1])
    digest = hashlib.sha256()
    for i in range(512):
        x, y = tasks.batch()
        digest.update(x.numpy().tobytes())
        digest.update(y.numpy().tobytes())
        before = time.perf_counter()
        update(m, tr, x, y, i / 512)
        elapsed["task"] += time.perf_counter() - before
    hashes["task"] = digest.hexdigest()
    require(tr.step_n == 1280 and tasks.draws == 512*64, "incomplete schedule")
    for role, panel in panels.items():
        scores[role + "_after_task"] = bpb(m, panel)
    scores["copy"], scores["reverse"] = [100 * lab.exact_match(m, g) for g in tasks.groups]
    scores["macro"] = (scores["copy"] + scores["reverse"]) / 2
    return dict(receipt, scores=scores, seconds=elapsed, batches=hashes, steps=tr.step_n,
                rejected=tasks.rejected, **memory())
