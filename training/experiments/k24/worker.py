"""One isolated CPU arm. Task boundaries and score panels stay in the evaluator."""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

from .. import train
from . import ARMS, PROBE, SEEDS, STEPS, TARGETS, require
from .data import batches, load_books, panels
from .vote import SignedVote


def digest(*objects):
    """Include shape, dtype and ordered scalar metadata as well as tensor bytes."""
    h = hashlib.sha256()

    def add(value):
        if isinstance(value, torch.Tensor):
            x = value.detach().contiguous()
            if x.is_floating_point():
                require(torch.isfinite(x).all(), "nonfinite state")
            add((str(x.dtype), tuple(x.shape)))
            h.update(x.numpy().tobytes())
        elif isinstance(value, dict):
            add(list(value.items()))
        elif isinstance(value, (tuple, list)):
            h.update(f"[{len(value)}]".encode())
            for item in value:
                add(item)
        else:
            h.update(json.dumps(value, allow_nan=False).encode() + b"\0")

    add(objects)
    return h.hexdigest()


def state(vote, *, common=False):
    shared = (vote.model.state_dict(), vote.opt.state_dict(), vote.bits, vote.evid,
              vote.alpha, vote.beta, vote.alpha_0, vote.eta_mult, vote.margin_scale,
              vote.step_n, vote.flips, vote.rng.get_state(), torch.get_rng_state())
    if common or not isinstance(vote, SignedVote):
        return digest(*shared)
    return digest(*shared, vote.slow, vote.slow_rng.get_state())


@torch.inference_mode()
def score(model, panel):
    """Read logits for visible prefixes. Targets enter only after the forward."""
    require(panel.shape == (64, 513), "incomplete panel")
    nll, correct, predictions = 0., [], hashlib.sha256()
    for rows in panel.split(2):
        logits = model(rows[:, :-1]).reshape(-1, 256)
        y = rows[:, 1:].flatten()
        nll -= logits.double().log_softmax(-1).gather(1, y[:, None]).sum().item()
        prediction = logits.argmax(-1)
        predictions.update(prediction.byte().numpy().tobytes())
        correct.extend((prediction == y).numpy())
    require(math.isfinite(nll) and len(correct) == TARGETS, "invalid panel loss")
    return dict(n=TARGETS, bpb=nll / (TARGETS * math.log(2)), top1=float(np.mean(correct)),
                hits=np.packbits(correct).tobytes().hex(), predictions=predictions.hexdigest())


@torch.inference_mode()
def forward_clock(model, panel):
    x = panel[:1, :-1]
    for _ in range(4):
        model(x)
    start = time.perf_counter_ns()
    for _ in range(32):
        model(x)
    return time.perf_counter_ns() - start


def update(vote, rows):
    loss, _, vote.margin_scale = train.chunked_margin_gated_loss(
        vote.model, rows[:, :-1], rows[:, 1:])
    # The extra 32 ticks run at the original schedule's terminal rate.
    vote.step(loss, min(vote.step_n / 416, 1.))
    return loss.detach().item()


def make_vote(model, seed, arm):
    if arm == "S":
        return train.BiVote(model, fast=True, seed=seed)
    # R and H train exactly as T until the evaluator records the end of A.
    return SignedVote(model, seed, matched=arm == "M")


def seam(vote, arm, seed, a):
    require(vote.step_n == STEPS[0], "misplaced seam")
    evidence = dict(seam=state(vote))
    if arm == "R":
        # Leave q intact. Only actual crossings from the first B update clear it.
        vote.reset = True
    elif arm == "H":
        before = state(vote, common=True)
        with torch.no_grad():
            logits = vote.model(a[:2, :-1])
            evidence["changed"] = vote.shuffle(seed)
            require(evidence["changed"] >= .25, "weak shuffle")
            require(torch.equal(logits, vote.model(a[:2, :-1])), "shuffle changed logits")
        require(before == state(vote, common=True), "shuffle changed common state")
    return evidence


def run(seed, arm, archive, *, pilot):
    require(seed in SEEDS and arm in tuple(ARMS), "unregistered arm")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(len(os.sched_getaffinity(0)) == 1 and torch.version.cuda is None, "CPU only")
    books = load_books(archive)
    a, b = panels(books, pilot=pilot)
    torch.manual_seed(seed)
    model = train.Tiny(3, 64, heads=4)
    start = time.perf_counter_ns()
    vote = make_vote(model, seed, arm)
    setup_ns = time.perf_counter_ns() - start
    scores, bins, clocks = {}, [], []
    output = dict(seed=seed, arm=arm, pilot=pilot, pid=os.getpid(), torch=str(torch.__version__),
                  init=state(vote, common=True), panels=digest(a, b), scores=scores,
                  bins=bins, train_ns=clocks, setup_ns=setup_ns, state_bytes=vote.state_bytes())
    tape = hashlib.sha256()
    update_cpu_ns = 0

    def probe(**requests):
        before = state(vote)
        model.eval()
        for key, panel in requests.items():
            scores[key] = score(model, panel)
        model.train()
        require(state(vote) == before, "probe mutated training state")

    probe(A0=a, B0=b)
    output["forward_ns"] = forward_clock(model, a)
    for phase, (raw, offset, steps) in enumerate(zip(
            (books[0], books[1], books[0]), (0, 0, 256 * 1024), STEPS)):
        elapsed, losses, initial_flips = 0, [], vote.flips
        iterator = batches(raw, offset, steps)
        for i in range(1, steps + 1):
            start = time.perf_counter_ns()
            cpu_start = time.process_time_ns()
            rows = next(iterator)
            loss = update(vote, rows)
            update_cpu_ns += time.process_time_ns() - cpu_start
            elapsed += time.perf_counter_ns() - start
            tape.update(rows[:, 1:].byte().numpy().tobytes())
            require(math.isfinite(loss), "nonfinite loss")
            losses.append(loss)
            if i % 16 == 0:
                bins.append(dict(tick=vote.step_n, flips=vote.flips - initial_flips,
                                 loss=sum(losses) / 16))
                losses, initial_flips = [], vote.flips
            if phase == 0 and i == 64:
                output["first64_cpu_s"] = update_cpu_ns / 1e9
            if phase == 0 and i == 240:
                probe(A240=a)
            if phase == 2 and i in PROBE:
                probe(**{f"return{i}": a})
        clocks.append(elapsed)
        if phase == 0:
            probe(AA=a, AB=b)
            output.update(seam(vote, arm, seed, a))
        elif phase == 1:
            probe(BA=a, BB=b)
    require(vote.step_n == sum(STEPS) and vote.flips > 0, "incomplete training")
    expected = (books[0][1:262145] + books[1][1:163841] + books[0][262145:294913])
    require(tape.digest() == hashlib.sha256(expected).digest(), "target exposure")
    output.update(update_cpu_s=update_cpu_ns / 1e9, final=state(vote), tape=tape.hexdigest(), flips=vote.flips,
                  fast_rng=digest(vote.rng.get_state()),
                  slow_rng=digest(vote.slow_rng.get_state()) if arm != "S" else None)
    return output


if __name__ == "__main__":
    mode, seed, arm, archive = sys.argv[1:]
    require(mode in ("PILOT", "SCREEN"), "invalid worker mode")
    print(json.dumps(run(int(seed), arm, archive, pilot=mode == "PILOT"), allow_nan=False))
