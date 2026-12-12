"""Replay both learners on the same first book. The bank is never part of the diff."""
import csv
from pathlib import Path
import sys

import torch

from . import SEEDS, STEPS, require
from .data import batches, load_books
from .learner import make_vote, update
from .worker import state


def divergence(archive, out):
    a, _ = load_books(archive)
    stock, keyed = (make_vote(SEEDS[0], c) for c in "ST")
    require(state(stock, common=True) == state(keyed, common=True), "initial mismatch")
    with out.open("x", newline="") as f:
        for i, rows in enumerate(batches(a, 0, STEPS[0]), 1):
            hits = keyed.model.bank.read(rows[:, :-1])[:, :, 0].count_nonzero().item()
            s, t = update(stock, rows), update(keyed, rows)
            with torch.no_grad():
                delta = torch.nn.utils.parameters_to_vector(stock.model.parameters()) - \
                        torch.nn.utils.parameters_to_vector(keyed.model.parameters())
                bits = sum((x != y).count_nonzero().item() for x, y in zip(stock.bits, keyed.bits))
                evidence = sum((x != y).count_nonzero().item() for x, y in zip(stock.evid, keyed.evid))
            row = dict(update=i, prior_hits=hits, loss_S=s, loss_T=t, loss_T_minus_S=t-s,
                       differing_switches=bits, differing_evidence=evidence,
                       differing_model_values=delta.count_nonzero().item(),
                       model_max_abs=delta.abs().max().item(), model_l2=delta.double().norm().item(),
                       common_S=state(stock, common=True), common_T=state(keyed, common=True))
            if i == 1:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    import os
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(len(os.sched_getaffinity(0)) == 1 and torch.version.cuda is None, "CPU only")
    divergence(sys.argv[1], Path(sys.argv[2]))
