"""Paired timing on the pilot tape, with a physically populated T index."""
from fractions import Fraction
import json
import os
from statistics import mean
import sys
from time import perf_counter_ns

import numpy as np
import torch

from . import SEEDS, STEPS, require
from .data import batches, load_books, panels
from .learner import make_vote, update
from .retention import fill_to


def paired(count, block, call):
    # Balance the first slot within every block, interleaving individual calls.
    require(count % block == block % 4 == 0, "unbalanced clock")
    blocks = []
    for _ in range(count // block):
        elapsed = dict(S=0, T=0)
        for j in range(block):
            for c in ("ST", "TS", "TS", "ST")[j % 4]:
                start = perf_counter_ns()
                call(c)
                elapsed[c] += perf_counter_ns() - start
        blocks.append(elapsed)
    return blocks


def ratios(blocks):
    s, t = (sum(b[c] for b in blocks) for c in "ST")
    pooled = Fraction(t, s)
    paired_mean = mean(Fraction(b["T"], b["S"]) for b in blocks)
    return dict(S_ns=s, T_ns=t, pooled=float(pooled), paired=float(paired_mean),
                within_limit=max(pooled, paired_mean) <= Fraction(115, 100))


def benchmark(archive):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cpus = os.sched_getaffinity(0)
    require(len(cpus) == 1 and torch.version.cuda is None, "CPU only")
    books = load_books(archive)
    a, b = panels(books, pilot=True)
    inputs = [row[None, :-1] for pair in zip(a, b) for row in pair]
    votes = {c: make_vote(SEEDS[0], c) for c in "ST"}
    bank = votes["T"].model.bank
    fill_to(bank, 9_700_000, np.random.default_rng(25025))

    def train(raw, offset, count):
        streams = {c: batches(raw, offset, count) for c in votes}
        return paired(count, 16, lambda c: update(votes[c], next(streams[c])))

    @torch.inference_mode()
    def forward():
        for v in votes.values():
            v.model.eval()
        streams = {c: iter(inputs * 4) for c in votes}

        def request(c):
            votes[c].model(next(streams[c]))

        paired(128, 32, request)  # one complete untimed pass for each model
        result = paired(384, 32, request)
        for v in votes.values():
            v.model.train()
        return result

    warmup = 32
    train(books[0], 0, warmup)
    rows = [int(bank.size)]
    blocks = {}
    for name, raw, offset, n in (("A", books[0], warmup * 1024, STEPS[0] - warmup),
                                 ("B", books[1], 0, STEPS[1]),
                                 ("return", books[0], STEPS[0] * 1024, STEPS[2])):
        blocks[name] = train(raw, offset, n)
        rows.append(int(bank.size))
        if name != "A":
            blocks["forward_" + name] = forward()
    require(rows[0] < rows[1] < rows[2] < rows[3] <= 10_000_000, "invalid hash load")
    ab = blocks["A"] + blocks["B"]
    clocks = dict(AB=ab, B=blocks["B"], total=ab + blocks["return"],
                  forward=blocks["forward_B"] + blocks["forward_return"])
    measured = {k: ratios(v) for k, v in clocks.items()}
    return dict(seed=SEEDS[0], cpu=next(iter(cpus)), torch=str(torch.__version__),
                threads=torch.get_num_threads(), slots=bank.slots, rows=rows,
                train_warmup=warmup, train_block=16, forward_warmup=128, forward_block=32,
                blocks_ns=blocks, ratios=measured,
                eligible=all(x["within_limit"] for x in measured.values()))


if __name__ == "__main__":
    print(json.dumps(benchmark(sys.argv[1]), allow_nan=False))
