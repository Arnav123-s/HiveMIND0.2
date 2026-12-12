"""Unscored, off-seed process for estimating the complete text-only SCREEN."""
import hashlib
import json
import os
import sys
import time

import torch

from lanes import rendezvous
from model import (blocks_zeroed_bpb, bpb, data, fingerprint, forward_time, memory, start,
                   initial_hash, update)


def measure(treatment, fd):
    affinity = sorted(os.sched_getaffinity(0))
    train, panels = data()
    m, tr = start(977, treatment)
    initial = initial_hash(m, tr)
    digest = hashlib.sha256()
    before = time.perf_counter()
    for phase, role in enumerate(("A", "B")):
        for i in range(64):
            w = train[role].next()
            digest.update(w.numpy().tobytes())
            update(m, tr, w[:, :-1], w[:, 1:], (phase*384+i)/768)
    loop_s = time.perf_counter() - before
    # Match evaluation work with training bytes only. Never score the holdout here.
    panel = torch.cat([train["A"].next() for _ in range(16)])
    for _ in range(3):
        bpb(m, panel)
    blocks_zeroed_bpb(m, panel)
    timing = rendezvous(fd)
    forward_s = forward_time(m, panel[:1, :-1])
    assert sorted(os.sched_getaffinity(0)) == affinity
    return dict(treatment=treatment, initial=initial, batches=digest.hexdigest(),
                affinity=affinity, forward_s=forward_s, **timing,
                panels=fingerprint(panels), steps=tr.step_n, loop_s=loop_s, **memory())


if __name__ == "__main__":
    print(json.dumps(measure(bool(int(sys.argv[1])), int(sys.argv[2])), allow_nan=False))
