"""One CPU learner per arm. A block barrier prevents overlap even during evaluation."""
import hashlib
import json
import math
import os
import resource
import sys
from time import perf_counter

import decision as d
import protocol as p
from protocol import check


def learn(seed, name, pilot, barrier, ack):
    import torch
    from model import bpb, data, fingerprint, memory, start, state, update

    check(name in d.ARMS and seed in (dict(p.PILOT) if pilot else d.SEEDS), "arm or seed")
    check(torch.get_num_threads() == 1 and torch.are_deterministic_algorithms_enabled()
          and os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_initialized(),
          "CPU only")
    streams, panels = data()
    m, tr = start(seed, name == "k21")
    row = dict(seed=seed, arm=name, pilot=pilot, initial=fingerprint(state(m, tr)),
               panels=fingerprint(panels), batches={}, bits={}, flips={})
    check(row["panels"] == p.PANELS, "wrong holdout panel")
    if pilot:
        # Same shapes and work. Never invoke a model on a held-out byte.
        panels = {k: torch.tensor(s.stream[:256*65], dtype=torch.long).view(256, 65)
                  for k, s in streams.items()}
    for kind, book, i in p.events(pilot):
        event = [name, kind, book, i]
        barrier(event)
        begin = perf_counter()
        charged = None
        if kind == "train":
            if i == 0:
                digest = hashlib.sha256()
            charged = 0.
            for j in range(32):
                w = streams[book].next()
                digest.update(w.numpy().tobytes())
                x, y = w[:, :-1], w[:, 1:]
                step = (384 if book == "B" else 0) + i*32 + j
                tick = perf_counter()
                update(m, tr, x, y, step / 768)
                charged += perf_counter() - tick
        elif kind == "score":
            stream = streams[book]
            check(stream.passes == 0 and stream.pos == (96 if pilot else 384)*1024, "text wrap")
            row["batches"][book] = digest.hexdigest()
            check(row["batches"][book] == (p.PILOT_BATCHES if pilot else p.BATCHES)[book],
                  "unregistered tape")
            row["bits"][book] = fingerprint(tr.bits)
            row["flips"][book] = tr.flips
            with torch.no_grad():
                for role in ("A" if book == "A" else "AB"):
                    score = bpb(m, panels[role])
                    check(math.isfinite(score) and score > 0, "bad plain score")
                    if not pilot:
                        row[f"{role.lower()}_after_{book.lower()}"] = score
        else:
            with torch.no_grad():
                tokens = panels["B"][:1, :-1]
                tick = perf_counter()
                for _ in range(20 if kind == "warm" else 10):
                    m(tokens)
                charged = perf_counter() - tick
        end = perf_counter()
        ack(dict(event=event, start=begin, end=end, charged=end-begin if charged is None else charged))
    return dict(row, steps=tr.step_n, affinity=sorted(os.sched_getaffinity(0)), **memory())


def emit(obj):
    print(json.dumps(obj, allow_nan=False), flush=True)


def request(event):
    if event[1:] == ["train", "A", 0]:
        emit("ready")
    check(json.loads(input()) == event, "out of order worker request")


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CPU, (p.ARM_CPU, p.ARM_CPU))
    seed, arm, mode = sys.argv[1:]
    check(mode == "pilot" or (mode == "record" and os.getenv("K21_RECORD") == "1"), "worker mode")
    result = learn(int(seed), arm, mode == "pilot", request, emit)
    check(input() == "finish", "finish barrier")
    emit(result)
