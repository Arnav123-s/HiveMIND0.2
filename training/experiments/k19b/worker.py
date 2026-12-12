"""Train exactly one arm in a supervised single-thread CPU interpreter."""

import json
import os
import random
import sys
from pathlib import Path

from .. import k14_contract as c
from ..k13 import data, engine, resources
from ..k13.data import require, sha
from ..k14.worker import Phase, elapsed, now
from . import distill, stats
from .replay import DIAGNOSTIC_ARMS, DIAGNOSTIC_SEED, TASKS, TRACED, Plan, Teachers


def payloads(seed, role, mode):
    # Only N and F set the pilot signal. R uses the same prefix panels as F.
    if mode == "PILOT" and role not in ("A", "N", "F", "R"):
        rng = random.Random(seed + 90000)
        return {t: rng.randbytes(c.PANEL * c.k.WIDTH) for t in TASKS}
    books = 2 if mode == "DIAGNOSTIC" or role == "A" else 4
    return {t: c.panel(c.source(os.environ["K13_ARCHIVE"], i))
            for i, t in enumerate(TASKS[:books])}


class Arm(Phase):
    def __init__(self, directory, seed, role, mode):
        self.role = role
        self.books = 2 if mode == "DIAGNOSTIC" else 4
        self.keys = {"BA", "BB"} if self.books == 2 else (
            stats.required_panels(role) if role != "A" else set(stats.SHARED)
        )
        self.teacher = None
        super().__init__(directory, seed, role if role in ("A", "N", "R") else "F",
                         payloads(seed, role, mode), None)

    def probe(self, key):
        if self.role != "A" and key not in self.keys:
            return
        start = now()
        before = self.state()
        panel = self.panels[key[-1]]
        serve = now()
        result = c.evaluate(self.model, panel)
        read_ns = elapsed(serve)["wall_ns"]
        require(self.state() == before, "probe changed trainer or tape")
        self.log("probe", key=key, state=before, panel=sha(panel), read_ns=read_ns,
                 **result, **elapsed(start))

    def capture(self, task, staged):
        before = self.state()
        start = now()
        if task == "A":
            self.teacher = Teachers(Plan(self.model.seed, self.books))
        raw, trace = self.teacher.install(self.model, task, staged)
        cost = elapsed(start)
        require(self.state() == before, "capture changed trainer or tape")
        (self.directory / f"{task}.trace").write_bytes(trace)
        self.log("capture", task=task, engine=before["engine"], source=sha(raw),
                 trace=sha(trace), table=sha(self.teacher.table), rows=len(raw)//9, **cost)

    def train(self, index, *, short=False):
        if self.role in ("A", "N", "R", "F"):
            return super().train(index, short=short)
        require(not short and index in range(1, self.books), "phase")
        task = TASKS[index]
        rng = [self.model.b_rng, *self.extra][index - 1]
        raw = c.source(os.environ["K13_ARCHIVE"], index)[:c.k.TRAIN_END]
        if index != 1:
            self.probe("entry_" + task)
        start = now()
        self.stage = self.replay.stage()
        if self.teacher:
            self.teacher.prepare(task, self.role)
        self.log("stage", task=task, history_bytes=c.BYTES,
                 staging_bytes=len(self.stage.raw), **elapsed(start))
        steps = c.STEPS[index]
        for step in range(steps):
            start = now()
            starts = data.draw_starts(rng)
            fresh = c.windows(raw, starts)
            batch = self.replay.batch(fresh)
            trace, mask = self.teacher.labels(step, self.role) if self.teacher else (None, None)
            insert = now()
            self.stage.add(fresh)
            insert_ns = elapsed(insert)["wall_ns"]
            update = distill.update(self.model, batch, self.role, trace, mask)
            cost = elapsed(start)
            self.log("update", task=task, starts=data.hash_starts(starts), fresh=sha(fresh),
                     replay=sha(batch[len(fresh):]), replay_rows=c.k.REPLAY_DRAW,
                     insert_ns=insert_ns, trace=sha(trace) if trace else None,
                     mask=mask, role=self.role, **update, **cost)
            if step + 1 == steps - 16:
                self.probe("early_" + task)
        for seen in TASKS[:index + 1]:
            self.probe(task + seen)
        if self.teacher and index < self.books - 1:
            self.capture(task, self.stage.raw)
        self.close(index, steps * c.k.BATCH)

    def save_c(self, path):
        # Harness transport for two exact D counterfactuals. Never read by T.
        engine.torch.save({
            "snapshot": self.model.snapshot(), "state": self.state(),
            "external": [rng.getstate() for rng in self.extra],
            "rng": [rng.getstate() for rng in (self.replay.insert, self.replay.draw, self.replay.mix)],
            "bank": bytes(self.replay.reservoirs[0]), "table": bytes(self.teacher.table),
        }, path)

    def restore_c(self, path):
        fork = engine.torch.load(path, weights_only=True)
        self.model.restore(fork["snapshot"])
        # The upstream snapshot does not include the two schedule endpoints.
        self.model.bi.eta0 = self.model.bi.eta_min = c.POST_A_ETA
        for rng, state in zip(self.extra, fork["external"], strict=True):
            rng.setstate(state)
        tape = self.replay
        for rng, state in zip((tape.insert, tape.draw, tape.mix), fork["rng"], strict=True):
            rng.setstate(state)
        tape.reservoirs = [bytearray(fork["bank"])]
        tape.completed = 3
        self.teacher = Teachers(Plan(self.model.seed, self.books), fork["table"])
        require(self.state() == fork["state"], "C fork drift")
        self.log("fork", state=self.state(), table=sha(self.teacher.table))

    def continue_from(self, directory):
        if self.role in ("L", "H"):
            self.restore_c(directory / "C624.pt")
            self.train(3)
        else:
            snapshot, insert, expected = engine.torch.load(directory / "A400.pt", weights_only=True)
            self.model.restore(snapshot)
            if self.role != "N":
                self.replay.reservoirs.append(bytearray((directory / "rows").read_bytes()))
                self.replay.insert.setstate(insert)
                self.replay.completed = 1
            state = self.state()
            require(all(state[k] == v for k, v in expected.items()
                        if k != "bank" or self.role != "N"), "A fork drift")
            self.log("fork", state=state)
            if self.role == "N":
                self.close(0, 0)
            if self.role == "T":
                self.capture("A", self.replay.reservoirs[0])
            for index in range(1, self.books):
                self.train(index)
                if self.role == "T" and index == 2:
                    self.save_c(directory / "C624.pt")
        require(self.model.bi.step_n == sum(c.STEPS[:self.books]), "end clock")
        self.log("end", state=self.state(), allocations=self.model.allocation_receipt())


def run(directory, seed, role, mode):
    require(mode in ("PILOT", "SCREEN", "DIAGNOSTIC"), "mode")
    if mode == "DIAGNOSTIC":
        require(seed == DIAGNOSTIC_SEED and role in ("A", *DIAGNOSTIC_ARMS), "diagnostic")
    else:
        require(seed in (stats.SEEDS[:1] if mode == "PILOT" else stats.SEEDS)
                and role in ("A", *stats.ARMS), "worker arguments")
    folder = directory / role
    folder.mkdir()
    phase = Arm(folder, seed, role, mode)
    with (folder / f"{phase.arm}.jsonl").open("x") as phase.file:
        if role == "A":
            with (directory / "rows").open("xb") as bank:
                fork = phase.common(bank)
            engine.torch.save(fork, directory / "A400.pt")
        else:
            phase.continue_from(directory)


if __name__ == "__main__":
    resources.require_supervised_worker()
    engine.setup_cpu()
    path, number, role, mode = sys.argv[1:]
    run(Path(path), int(number), role, mode)
    print(json.dumps(dict(pid=os.getpid(), seed=int(number), role=role, mode=mode,
                          device="cpu", threads=engine.torch.get_num_threads(),
                          torch=engine.torch.__version__, numpy=engine.np.__version__,
                          affinity=sorted(os.sched_getaffinity(0)))))
