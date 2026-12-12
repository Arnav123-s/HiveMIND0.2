"""One isolated arm. The evaluator alone knows the seam and panel identities."""
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

from . import ARMS, PROBE, SEEDS, STEPS, TARGETS, require
from .data import batches, load_books, panels
from .learner import KeyedTiny, make_vote, update


def digest(*objects):
    h = hashlib.sha256()

    def add(value):
        if isinstance(value, torch.Tensor):
            add(value.detach().numpy())
        elif isinstance(value, np.ndarray):
            if value.dtype.kind == "f":
                require(np.isfinite(value).all(), "nonfinite state")
            add((str(value.dtype), value.shape))
            h.update(np.ascontiguousarray(value))
        elif isinstance(value, dict):
            add(list(value.items()))
        elif isinstance(value, (tuple, list)):
            h.update(f"[{len(value)}]".encode())
            for item in value:
                add(item)
        elif isinstance(value, np.uint64):
            h.update(b"U" + value.tobytes())
        else:
            h.update(json.dumps(value, allow_nan=False).encode() + b"\0")
    add(objects)
    return h.hexdigest()


def state(v, *, common=False):
    # Live rows in insertion order determine the complete open-addressed index.
    parts = [v.model.state_dict(), v.opt.state_dict(), v.opt.clock, v.bits, v.evid,
             v.alpha, v.beta, v.alpha_0, v.eta_mult, v.margin_scale, v.step_n, v.flips,
             v.targets, v.rng.get_state(), torch.get_rng_state(), v.model.training]
    if not common and isinstance(v.model, KeyedTiny):
        parts.extend([v.model.bank.size, v.model.bank.live])
    return digest(parts)


@torch.inference_mode()
def score(model, panel):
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
def forward_clock(model, a, b):
    # Always measure a populated model. Interleave new and old 512-byte requests.
    inputs = [row[None, :-1] for pair in zip(a, b) for row in pair]
    for x in inputs[:8]:
        model(x)
    start = time.perf_counter_ns()
    for _ in range(3):
        for x in inputs:
            model(x)
    return time.perf_counter_ns() - start


def seam(v, arm, seed):
    require(v.step_n == STEPS[0], "misplaced seam")
    before = state(v, common=True)
    record = dict(seam=state(v), common=before)
    if arm != "S":
        bank = v.model.bank
        record["entries"] = int(bank.size)
        record["seam_keys"] = digest(bank.live[:, 0])
        if arm == "R":
            bank.clear()
        elif arm == "H":
            record["changed"] = bank.shuffle(seed)
            require(record["changed"] >= .95, "weak shuffle")
        record["remaining"] = int(bank.size)
        record["retained_hash"] = digest(bank.live)
    require(state(v, common=True) == before, "seam touched backbone")
    record["after"] = state(v)
    return record


def run(seed, arm, archive, *, pilot):
    require(seed in SEEDS and arm in ARMS and len(arm) == 1, "unregistered arm")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(len(os.sched_getaffinity(0)) == 1 and torch.version.cuda is None, "CPU only")
    books = load_books(archive)
    a, b = panels(books, pilot=pilot)
    start = time.perf_counter_ns()
    v = make_vote(seed, arm)
    model = v.model
    scores, bins, clocks, forward = {}, [], [], []
    output = dict(seed=seed, arm=arm, pilot=pilot, pid=os.getpid(), torch=str(torch.__version__),
                  setup_ns=time.perf_counter_ns() - start, init=state(v, common=True),
                  panels=digest(a, b), scores=scores, bins=bins, train_ns=clocks, forward_ns=forward)
    tape, trajectory = hashlib.sha256(), hashlib.sha256()
    update_cpu_ns = 0

    def probe(**requests):
        before = state(v)
        model.eval()
        for key, panel in requests.items():
            scores[key] = score(model, panel)
        model.train()
        require(state(v) == before, "probe mutated training state")

    probe(A0=a, B0=b)
    for phase, (raw, offset, steps) in enumerate(zip(
            (books[0], books[1], books[0]), (0, 0, 256 * 1024), STEPS)):
        elapsed, losses, initial_flips = 0, [], int(v.flips)
        iterator = batches(raw, offset, steps)
        for i in range(1, steps + 1):
            start = time.perf_counter_ns()
            cpu_start = time.process_time_ns()
            rows = next(iterator)
            loss = update(v, rows)
            update_cpu_ns += time.process_time_ns() - cpu_start
            elapsed += time.perf_counter_ns() - start
            tape.update(rows[:, 1:].byte().numpy().tobytes())
            require(math.isfinite(loss), "nonfinite loss")
            losses.append(loss)
            if phase == 0:
                trajectory.update(digest(loss, state(v)).encode())
            if i % 16 == 0:
                bins.append(dict(tick=int(v.step_n), flips=int(v.flips) - initial_flips,
                                 loss=sum(losses) / 16))
                losses, initial_flips = [], int(v.flips)
            if phase == 0 and i == 64:
                output["first64_cpu_s"] = update_cpu_ns / 1e9
            if phase == 0 and i == 240:
                probe(A240=a)
            if phase == 2 and i in PROBE:
                probe(**{f"return{i}": a})
        clocks.append(elapsed)
        if phase == 0:
            probe(AA=a, AB=b)
            output.update(seam(v, arm, seed), trajectory=trajectory.hexdigest())
        elif phase == 1:
            probe(BA=a, BB=b)
            output["backbone_B"] = state(v, common=True)
        if phase > 0:
            model.eval()
            forward.append(forward_clock(model, a, b))
            model.train()
    expected = books[0][1:262145] + books[1][1:163841] + books[0][262145:294913]
    require(tape.digest() == hashlib.sha256(expected).digest(), "target exposure")
    require(v.step_n == v.opt.clock == sum(STEPS) and v.targets == len(expected)
            and v.flips > 0, "incomplete training")
    output.update(update_cpu_s=update_cpu_ns / 1e9, final=state(v), tape=tape.hexdigest(),
                  flips=int(v.flips), targets=int(v.targets), rng=digest(v.rng.get_state()))
    if arm != "S":
        old = model.bank.live[:output["remaining"]]
        require(digest(old) == output["retained_hash"], "old row changed")
        with torch.inference_mode():
            # Count actual address hits only. No scoring or changes to the learner.
            hit_counts = [int(model.bank.read(p[:, :-1])[:, :, 0].count_nonzero()) for p in (a, b)]
        output.update(final_entries=int(model.bank.size), bank_bytes=model.bank.reserved_bytes,
                      final_keys=digest(model.bank.live[:, 0]),
                      final_old_hash=digest(old), panel_hits=hit_counts)
    return output


if __name__ == "__main__":
    mode, seed, arm, archive = sys.argv[1:]
    require(mode in ("PILOT", "SCREEN"), "invalid worker mode")
    print(json.dumps(run(int(seed), arm, archive, pilot=mode == "PILOT"), allow_nan=False))
