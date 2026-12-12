"""One-seed behavioural stress check on the Emma pilot panel, never the reserve."""
import json
import os
import sys
from zipfile import ZipFile

import numpy as np
import torch

from . import SEEDS, STEPS, require
from .data import EMMA, KJV, batches, load_books, panels
from .learner import make_vote, update
from .worker import digest, score


def fill_to(bank, target, rng):
    """Synthetic pressure only. Use the real append path, never fake the count."""
    while int(bank.size) < target:
        n = target - int(bank.size)
        batch, width = (min(64, n // 505), 512) if n >= 505 else (1, n + 7)
        x = rng.integers(256, size=(batch, width), dtype=np.int64)
        signs = rng.integers(2, size=(batch, width, 64), dtype=np.int8) * 2 - 1
        bank.learn(torch.from_numpy(x), torch.from_numpy(signs.astype(np.float32)))
    require(int(bank.size) == target, "occupancy mismatch")


def retention(archive):
    books = load_books(archive)  # verifies every member before use
    a, _ = panels(books, pilot=True)
    v = make_vote(SEEDS[0], "T")
    bank = v.model.bank

    def probe():
        p = score(v.model.eval(), a)
        v.model.train()
        return p["bpb"], int(p["hits"], 16)

    _, initial = probe()
    for i, rows in enumerate(batches(books[0], 0, STEPS[0]), 1):
        update(v, rows)
        if i == 240:
            _, early = probe()
    aa, correct = probe()
    acquired = ~initial & early & correct
    require(acquired.bit_count() >= 128, "insufficient acquired cohort")
    old = int(bank.size)
    original = digest(bank.live)
    observations = []

    def record(stage):
        bpb, hits = probe()
        require(digest(bank.live[:old]) == original, "changed book-one rows")
        observations.append(dict(stage=stage, step=int(v.step_n), rows=int(bank.size),
                                 bpb=bpb, bpb_minus_AA=bpb-aa, correct=hits.bit_count(),
                                 retained=(hits & acquired).bit_count()))

    record("Emma")
    # Equal-length distinct texts in manifest order, without Emma or either
    # registered B panel. The shortest text supplies 32 full updates.
    with ZipFile(archive) as z:
        for name in z.namelist():
            if name.endswith(".txt") and name not in (EMMA, KJV):
                for rows in batches(z.read(name), 0, 32):
                    update(v, rows)
                record(name)

    rng = np.random.default_rng(25020)
    fill_to(bank, 20 * 911 * 505, rng)
    record("20 books of occupied rows")
    # Allow 32 full ordinary B updates while already above 99.6% of capacity.
    fill_to(bank, bank.capacity - 32 * 1010, rng)
    record("before high-load training")
    for rows in batches(books[1], 0, 32):
        update(v, rows)
    record("after high-load training")
    fill_to(bank, bank.capacity, rng)
    record("full")
    for rows in batches(books[1], 32 * 1024, 32):
        update(v, rows)
    record("after 32 more updates at capacity")
    return dict(seed=SEEDS[0], arm="T", pilot_panel=True, targets=len(a)*512,
                acquired=acquired.bit_count(), capacity=bank.capacity,
                first_book_rows_sha256=original, observations=observations)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(len(os.sched_getaffinity(0)) == 1 and torch.version.cuda is None, "CPU only")
    print(json.dumps(retention(sys.argv[1]), indent=2, allow_nan=False))
