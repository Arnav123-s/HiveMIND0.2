"""One process for A, one per trajectory, then an evaluator with no training loop."""

import json
import os
import random
import sys
from pathlib import Path

from .. import k14_contract as c
from .. import k16_contract as k
from ..k13 import engine, resources
from ..k13.data import require, sha
from ..k14.worker import TASKS, Phase, elapsed, now
from . import panels


def payloads(seed, arm, pilot):
    real = {
        t: c.panel(c.source(os.environ["K13_ARCHIVE"], i)) for i, t in enumerate(TASKS)
    }
    if pilot and arm in ("R", "F", "controls"):
        # Match R/F exactly through entry C without scoring a held-out candidate.
        rng = random.Random(seed + 90000)
        return {t: rng.randbytes(c.PANEL * c.k.WIDTH) for t in TASKS}
    return real


def timing_pages(model, depth):
    """Independent 25% flips from live for the unscored pilot only."""
    rng = random.Random(model.seed + model.bi.step_n)
    live = int.from_bytes(k.capture(model), "little")
    pages = ()
    for _ in range(depth):
        changes = rng.getrandbits(c.k.SWITCHES) & rng.getrandbits(c.k.SWITCHES)
        pages = k.advance(pages, (live ^ changes).to_bytes(k.PAGE, "little"))
    return pages


class Trajectory(Phase):
    """Reuse K14's real A fork, sampler, optimizer, staging and closing events."""

    def __init__(self, directory, seed, arm, pilot):
        # Always exercise all updates and closes, even in the timing pilot.
        super().__init__(directory, seed, arm, payloads(seed, arm, pilot), None)
        self.synthetic = pilot
        self.pages = ()

    def capture(self):
        start = now()
        self.pages = k.advance(self.pages, k.capture(self.model))
        self.insertion = dict(
            **elapsed(start), frames=list(map(sha, k.frames(self.pages)))
        )

    def train(self, index, *, short=False):
        if self.arm == "F" and index == 1:
            self.capture()  # entry_B was probed in A
        super().train(index, short=short)

    def log(self, kind, **values):
        if kind == "stage" and self.arm == "F":
            values["capture"] = self.insertion
        super().log(kind, **values)

    def probe(self, key):
        start = now()
        before = self.state()
        pages = self.pages
        if pages and self.synthetic:
            pages = timing_pages(self.model, len(pages))
        # N and S use the same temporary output path per view on old panels.
        # Only the genuine F/S outputs need to survive for the later evaluator.
        spool = self.directory / f"{self.arm}-{key}.views" if key in k.OLD else None
        trace = self.directory / f"{key}.f64" if pages else None
        result = panels.evaluate(
            self.model, self.panels[key[-1]], pages, spool=spool, posterior_path=trace
        )
        require(self.state() == before, "probe changed state or RNG")
        if spool and not pages:
            spool.unlink()
        self.log(
            "probe",
            key=key,
            state=before,
            **result.pop("live"),
            **result,
            switches=sha(k.capture(self.model)),
            frames=list(map(sha, k.frames(pages))),
            **elapsed(start),
        )
        if self.arm == "F" and key in ("entry_C", "entry_D"):
            self.capture()


def run_arm(directory, seed, arm, pilot):
    phase = Trajectory(directory, seed, arm, pilot)
    torch = engine.torch
    with (directory / f"{arm}.jsonl").open("x", buffering=1) as phase.file:
        if arm == "A":
            with (directory / "bank").open("xb") as bank:
                snapshot, insert, expected = phase.common(bank)
            torch.save((snapshot, expected), directory / "fork.pt")
            torch.save(insert, directory / "insert.pt")
        else:
            snapshot, expected = torch.load(directory / "fork.pt", weights_only=True)
            if arm == "N":
                phase.branch((snapshot, None, expected), None)
            else:
                insert = torch.load(directory / "insert.pt", weights_only=True)
                with (directory / "bank").open("rb") as bank:
                    phase.branch((snapshot, insert, expected), bank)
            # The close changes replay only. DA's installed model is still intact.
            torch.save(phase.model.state(), directory / f"{arm}.pt")
            if arm == "F":
                pages = timing_pages(phase.model, k.DEPTH) if pilot else phase.pages
                (directory / "D.pages").write_bytes(b"".join(pages))


def run_controls(directory, seed, pilot):
    payload = payloads(seed, "controls", pilot)
    model = c.new_engine(seed)
    model.restore(engine.torch.load(directory / "F.pt", weights_only=True))
    before = model.digest()
    raw = (directory / "D.pages").read_bytes()
    require(len(raw) == k.DEPTH * k.PAGE, "D pages")
    pages = tuple(raw[i : i + k.PAGE] for i in range(0, len(raw), k.PAGE))
    receipts = {}
    for cell in k.OLD:
        depth = TASKS.index(cell[0])
        age = depth - TASKS.index(cell[1])
        extra = {"model": model, "pages": pages} if cell == "DA" else {}
        result = panels.reduce_controls(
            payload[cell[1]], directory / f"F-{cell}.views", depth, age, **extra
        )
        receipts[cell] = dict(result, age=age)
    require(model.digest() == before, "sham state mutation")
    resources.write_json(
        directory / "controls.json", {"engine": before, "cells": receipts}
    )


if __name__ == "__main__":
    resources.require_supervised_worker()
    engine.setup_cpu()
    path, number, arm, mode = sys.argv[1:]
    directory, seed = Path(path), int(number)
    require(seed in c.SEEDS and mode in ("PILOT", "SCREEN"), "worker arguments")
    pilot = mode == "PILOT"
    require(not pilot or seed == c.SEEDS[0], "pilot seed")
    require(arm in ("A", *k.TRAJECTORIES, "controls"), "worker role")
    if arm == "controls":
        run_controls(directory, seed, pilot)
    else:
        run_arm(directory, seed, arm, pilot)
    print(
        json.dumps(
            {
                "pid": os.getpid(),
                "seed": seed,
                "arm": arm,
                "mode": mode,
                "threads": engine.torch.get_num_threads(),
                "torch": engine.torch.__version__,
                "numpy": engine.np.__version__,
                "device": "cpu",
            }
        )
    )
