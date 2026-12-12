"""Fixed pilot and screen worker. Nothing here tunes on the evaluation bytes."""
import math
from time import process_time

import torch
from torch.nn import functional as F

from .attribution import FarShuffle, reach
from .data import BATCH, BURN, CTX, load_data
from .measure import Timer, digest, identity
from .model import start

PILOT_SEED = 977
SEEDS = tuple(range(22001, 22321, 10))
UPDATES = 128  # per book, first third of each pinned K20 stream


@torch.no_grad()
def score(model, rows):
    """Unweighted late conditional next-byte CE in bits; preserve row scores."""
    scores = []
    for w in rows.split(BATCH):
        logits = model(w[:, :-1])[:, BURN:]
        y = w[:, BURN + 1:]
        losses = F.cross_entropy(logits.double().transpose(1, 2), y, reduction="none")
        scores.extend((losses.mean(1) / math.log(2.)).tolist())
    if len(scores) != len(rows) or any(not 0 < b < math.inf for b in scores):
        raise ValueError("invalid panel")
    return scores


@torch.no_grad()
def intervene(model, tr, initial, panel, intact):
    """Hold every shared tensor and row parameter fixed, including head scales."""
    bits = tr.bits[-1]
    if model.span is not None:
        raise ValueError("diagnostics started from a modified model")
    out = dict(changes=[int(b.sum()) for b in (bits != initial).chunk(2)])
    try:
        for name, state in (("trained", bits), ("reset", initial),
                            ("rotated", bits.roll(1, dims=1))):
            tr.bits[-1] = state
            tr.install()
            model.span = None
            out[name] = intact if name == "trained" else score(model, panel)
            if name != "rotated":
                out[name + "_far_shuffle"] = score(FarShuffle(model), panel)
            model.span = 128
            out[name + "_near"] = score(model, panel)
        model.span = 0
        out["off"] = score(model, panel)
    finally:
        model.span = None
        tr.bits[-1] = bits
        tr.install()
    if score(model, panel[:BATCH]) != intact[:BATCH]:
        raise RuntimeError("diagnostic failed to restore the trained state")
    return out


def worker(seed, treated, barrier, args):
    timer = Timer(args["cpus"], barrier)
    pilot = args["pilot"]
    train, panels = load_data(args["archive"], pilot=pilot)
    model, tr = start(seed, treated)
    result = dict(seed=seed, treated=treated, pilot=pilot, initial=identity(model, tr),
                  capacity=tr.capacity, batches=digest(*(w[:UPDATES] for w in train.values())),
                  panels=digest(*panels.values()), targets=len(panels["B"]) * (CTX - BURN) * 2)
    if treated:
        initial = tr.bits[-1].clone()
    losses = []
    eval_cpu = 0.
    for j, role in enumerate("AB"):
        for i, w in enumerate(train[role][:UPDATES]):
            if i % 32 == 0:
                timer.pin((i // 32) % 2)
            losses.append(timer.step(model, tr, w, j * UPDATES + i))
        barrier.wait()
        tick = process_time()
        result["a_after_" + role.lower()] = score(model, panels["A"])
        eval_cpu += process_time() - tick
    timer.forward(model, train["A"], warm=10, count=96)
    result.update(timer.receipt(), clocks=tr.clocks(), rng=digest(tr.rng.get_state()),
                  losses=losses, final_bits=digest(*tr.bits))
    tick = process_time()
    primary = torch.cat((panels["B"], panels["C"]))
    result["b_c"] = score(model, primary)
    if treated:
        result["reach"] = reach(model, train["A"][0])
        result["ablation"] = intervene(model, tr, initial, primary, result["b_c"])
    result["eval_cpu_s"] = eval_cpu + process_time() - tick
    return result
