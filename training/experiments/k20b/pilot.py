"""Fixed pilot and screen worker. Nothing here tunes on the evaluation bytes."""
import math
from time import process_time

import torch
from torch.nn import functional as F

from .. import train
from .attribution import FarShuffle, reach
from .data import BATCH, BURN, CTX, load_data
from .measure import Timer, digest, identity
from .model import start

PILOT_SEED = 977
SEEDS = tuple(range(22001, 22321, 10))
UPDATES = 128  # per book, first third of each pinned K20 stream


def late_losses(logits, w):
    y = w[:, BURN + 1:]
    loss = F.cross_entropy(logits[:, BURN:].double().transpose(1, 2), y, reduction="none")
    return (loss.mean(1) / math.log(2.)).tolist()


@torch.no_grad()
def score(model, rows):
    """Unweighted late conditional next-byte CE in bits; preserve row scores."""
    scores = []
    for w in rows.split(BATCH):
        scores.extend(late_losses(model(w[:, :-1]), w))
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
    # No intervention precedes the last block. Reuse only the invariant
    # prefix of this single row pair, discarding it before the next pair.
    def record(label, h, read=None):
        if read is not None:
            h = h + 3. * torch.cat((read, read), dim=-1)
        logits = F.linear(model.lnf(model.blocks[-1](h, rope)), model.tok.weight)
        out.setdefault(label, []).extend(late_losses(logits, w))

    weights = [(name, tr.alpha[-1][:, None] * state.float() + tr.beta[-1][:, None])
               for name, state in (("trained", bits), ("reset", initial),
                                   ("rotated", bits.roll(1, dims=1)))]
    try:
        for w in panel.split(BATCH):
            x = w[:, :-1]
            h = model.tok(x)
            rope = train.rotary_tables(x.size(1), model.d // model.heads, x.device)
            for layer in model.blocks[:-1]:
                h = layer(h, rope)
            record("off", h)
            for name, weight in weights:
                model.memory.weight.copy_(weight)
                model.span = None
                record(name, h, model.read(x))
                if name != "rotated":
                    record(name + "_far_shuffle", h, FarShuffle(model).read(x))
                model.span = 128
                record(name + "_near", h, model.read(x))
    finally:
        model.span = None
        tr.install()
    if out["trained"] != intact:
        raise RuntimeError("cached diagnostic differs from intact primary")
    if score(model, panel[:BATCH]) != intact[:BATCH]:
        raise RuntimeError("diagnostic failed to restore the trained state")
    return out


def freeze_head(model, tr):
    """Suppress only the head's binary votes. Keep its row gradients and RNG draws."""
    if tr.extra_rng is None or tr.layers[-1] is not model.memory or tr.step_n:
        raise ValueError("expected a fresh head in the last projection")
    # Evidence starts in [-32,32]. Leak and stochastic rounding alone cannot
    # leave that interval or reach +/-64. The governor only multiplies eta.
    tr.eta_mult[-1] = 0.


def worker(seed, treated, barrier, args):
    falsifier = args.get("falsifier", False)
    if falsifier and (args["pilot"] is not True or seed != PILOT_SEED):
        raise ValueError("frozen comparison is pilot-only")
    timer = Timer(args["cpus"], barrier)
    pilot = args["pilot"]
    train, panels = load_data(args["archive"], pilot=pilot)
    has_head = treated or falsifier
    model, tr = start(seed, has_head)
    result = dict(seed=seed, treated=treated, pilot=pilot, initial=identity(model, tr),
                  capacity=tr.capacity, batches=digest(*(w[:UPDATES] for w in train.values())),
                  panels=digest(*panels.values()), targets=len(panels["B"]) * (CTX - BURN) * 2)
    if has_head:
        initial = tr.bits[-1].clone()
    if falsifier:
        alpha, beta = tr.alpha[-1].detach().clone(), tr.beta[-1].detach().clone()
        result.update(arm="trained" if treated else "frozen", head_changes_by_step=[],
                      initial_head=digest(initial, tr.evid[-1], alpha, beta, tr.extra_rng.get_state()),
                      initial_head_bits=digest(initial))
        if not treated:
            freeze_head(model, tr)
    losses = []
    eval_cpu = 0.
    for j, role in enumerate("AB"):
        for i, w in enumerate(train[role][:UPDATES]):
            if i % 32 == 0:
                timer.pin((i // 32) % 2)
            losses.append(timer.step(model, tr, w, j * UPDATES + i))
            if falsifier:  # outside the timed interval, on both lanes
                changed = int((tr.bits[-1] != initial).sum())
                result["head_changes_by_step"].append(changed)
                if not treated and changed:
                    raise RuntimeError("frozen switches moved")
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
    if falsifier:
        result.update(final_head_bits=digest(tr.bits[-1]), extra_rng=digest(tr.extra_rng.get_state()),
                      alpha_changed=int((alpha != tr.alpha[-1]).sum()),
                      beta_changed=int((beta != tr.beta[-1]).sum()))
    if has_head:
        result["reach"] = reach(model, train["A"][0])
        result["ablation"] = intervene(model, tr, initial, primary, result["b_c"])
    result["eval_cpu_s"] = eval_cpu + process_time() - tick
    return result
