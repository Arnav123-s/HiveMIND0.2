"""One fresh CPU interpreter per shared prefix or arm, under the Linux monitor."""

import json
import os
import random
import sys
from pathlib import Path

from .. import k14_contract as stream
from ..k13 import data, engine, resources
from ..k13.data import require, sha
from ..k14.worker import TASKS, Phase, elapsed, now
from . import distill, replay, stats


def payloads(seed, synthetic):
    verified = {
        t: stream.panel(stream.source(os.environ["K13_ARCHIVE"], i))
        for i, t in enumerate(TASKS)
    }
    if synthetic:
        rng = random.Random(seed + 90000)
        return {t: rng.randbytes(stream.PANEL * stream.k.WIDTH) for t in TASKS}
    return verified


class Arm(Phase):
    """Reuse the K14 A400 fork and the original N/R/F updates without modification."""

    def __init__(self, directory, seed, role, pilot):
        self.role = role
        self.control = role if role[0] in "LH" else None
        self.weighted = role not in ("A", "N", "R", "F")
        self.traced = self.weighted and role != "W"
        base = "F" if self.weighted else role
        super().__init__(
            directory, seed, base, payloads(seed, pilot and role not in ("A", "N")), None
        )
        if self.traced:
            self.replay = replay.TraceReplay(seed, self.control)

    def probe(self, key):
        if self.role != "A" and key not in stats.required_panels(self.role):
            return
        start = now()
        before = self.state()
        panel = self.panels[key[-1]]
        serve = now()
        result = stream.evaluate(self.model, panel)
        read_ns = elapsed(serve)["wall_ns"]
        require(self.state() == before, "probe changed trainer or random tape")
        self.log(
            "probe",
            key=key,
            state=before,
            panel=sha(panel),
            read_ns=read_ns,
            **result,
            **elapsed(start),
        )

    def capture(self, task, raw):
        # Clock the product operation alone. Receipts and audit files are job costs.
        before = self.model.digest()
        start = now()
        trace = distill.capture(self.model, raw)
        cost = elapsed(start)
        require(self.model.digest() == before, "capture mutated trainer")
        (self.directory / f"{task}.trace").write_bytes(trace)
        return trace, dict(source=sha(raw), engine=before, trace=sha(trace), **cost)

    def close(self, index, count):
        if not self.traced:
            return super().close(index, count)
        task = TASKS[index]
        trace, receipt = self.capture(task, self.stage.raw)
        start = now()
        self.replay.close_with_trace(self.stage, count, trace)
        self.stage = None
        cost = elapsed(start)
        self.log(
            "close",
            task=task,
            staged=count,
            groups=[],
            state=self.state(),
            capture=receipt,
            table=sha(self.replay.table),
            **cost,
        )

    def train(self, index, *, short=False):
        require(not short, "partial trajectories forbidden")
        if not self.weighted:
            return super().train(index)
        task = TASKS[index]
        rng = [self.model.b_rng, *self.extra][index - 1]
        raw = stream.source(os.environ["K13_ARCHIVE"], index)[: stream.k.TRAIN_END]
        if index != 1:
            self.probe("entry_" + task)
        capture = None
        if self.traced and index == 1:
            trace, capture = self.capture("A", self.replay.reservoirs[0])
        start = now()
        steps = stream.STEPS[index]
        self.stage = self.replay.stage()
        if self.traced:
            if index == 1:
                self.replay.table = bytearray(trace)
                del trace
            self.replay.prepare(steps)
        cost = elapsed(start)
        self.log(
            "stage",
            task=task,
            history_bytes=stream.BYTES,
            staging_bytes=len(self.stage.raw),
            capture=capture,
            **cost,
        )
        for i in range(1, steps + 1):
            start = now()
            starts = data.draw_starts(rng)
            fresh = stream.windows(raw, starts)
            if self.traced:
                batch, labels = self.replay.sample(fresh)
            else:
                batch = self.replay.batch(fresh)
                labels = replay.hard(batch[len(fresh) :])
            insert = now()
            self.stage.add(fresh)
            insert_ns = elapsed(insert)["wall_ns"]
            step = distill.update(self.model, batch, labels)
            cost = elapsed(start)
            self.log(
                "update",
                task=task,
                starts=data.hash_starts(starts),
                fresh=sha(fresh),
                replay=sha(batch[len(fresh) :]),
                replay_rows=4,
                insert_ns=insert_ns,
                trace=labels.hex(),
                **step,
                **cost,
            )
            if i == steps - 16:
                self.probe("early_" + task)
        for seen in TASKS[: index + 1]:
            self.probe(task + seen)
        self.close(index, steps * stream.k.BATCH)


def run(directory, seed, role, pilot):
    folder = directory / role
    folder.mkdir()
    phase = Arm(folder, seed, role, pilot)
    torch = engine.torch
    path = directory / "A400.pt"
    with (folder / f"{phase.arm}.jsonl").open("x", buffering=1) as phase.file:
        if role == "A":
            with (directory / "rows").open("xb") as bank:
                snapshot, insert, expected = phase.common(bank)
            torch.save((snapshot, insert, expected), path)
        else:
            fork = torch.load(path, weights_only=True)
            if role == "N":
                phase.branch(fork, None)
            else:
                with (directory / "rows").open("rb") as bank:
                    phase.branch(fork, bank)


if __name__ == "__main__":
    resources.require_supervised_worker()
    engine.setup_cpu()
    path, number, role, mode = sys.argv[1:]
    seed = int(number)
    require(mode in ("PILOT", "SCREEN") and seed in stream.SEEDS, "worker arguments")
    require(mode != "PILOT" or seed == stream.SEEDS[0], "pilot seed")
    require(role in ("A", *stats.ARMS), "worker role")
    run(Path(path), seed, role, mode == "PILOT")
    print(
        json.dumps(
            {
                "pid": os.getpid(),
                "seed": seed,
                "role": role,
                "mode": mode,
                "device": "cpu",
                "threads": engine.torch.get_num_threads(),
                "torch": engine.torch.__version__,
                "numpy": engine.np.__version__,
                "affinity": sorted(os.sched_getaffinity(0)),
            }
        )
    )
