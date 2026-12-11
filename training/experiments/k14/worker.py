"""One supervised interpreter per seed. No arm processes or online scoring feedback."""

import ctypes
import gc
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

from .. import k14_contract as c
from ..k13 import data, engine, resources
from ..k13.data import require, sha

TASKS = "ABCD"


def now():
    return time.perf_counter_ns(), time.process_time_ns()


def elapsed(start):
    wall, cpu = now()
    return {"wall_ns": wall - start[0], "cpu_ns": cpu - start[1]}


def rng_hash(rng):
    return sha(repr(rng.getstate()).encode())


def bank_state(replay):
    return {
        "completed": replay.completed,
        "history": [sha(b) for b in replay.reservoirs],
        "insert": rng_hash(replay.insert),
        "draw": rng_hash(replay.draw),
        "mix": rng_hash(replay.mix),
    }


def expand_lock(model, policy, tie):
    masks, groups = [], []
    for i, (bits, evidence) in enumerate(zip(model.bi.state, model.bi.evid)):
        old = (
            engine.unpack(policy.masks[i], bits.shape)
            if policy
            else engine.np.zeros(bits.shape, dtype=bool)
        )
        chosen = c.mask(bits.numpy(), evidence.numpy(), old, "L", tie, groups=groups)
        masks.append(engine.packed(chosen))
    lock = engine.PackedPolicy(masks)
    require(lock.bytes == c.k.MASK_BYTES, "packed mask width")
    return lock, groups


class Phase:
    def __init__(self, directory, seed, arm, panels, samples):
        self.directory, self.arm, self.panels = directory, arm, panels
        self.pilot = samples is not None
        self.samples = samples
        self.model = c.new_engine(seed)
        self.extra = [random.Random(seed + off) for off in c.OFFSETS[2:]]
        self.tie = data.tape(seed, "lock")
        self.replay = c.Replay(seed, "F" if arm == "A" else arm)
        self.policy = self.stage = None

    def state(self):
        model = self.model
        return {
            "engine": model.digest(),
            "eta_endpoints": [model.bi.eta0, model.bi.eta_min],
            "external": list(map(rng_hash, self.extra)),
            "ties": rng_hash(self.tie),
            "mask": sha(b"".join(self.policy.masks)) if self.policy else None,
            "stage": [self.stage.seen, sha(self.stage.raw)] if self.stage else None,
            "bank": bank_state(self.replay),
        }

    def log(self, kind, **values):
        print(
            json.dumps(
                dict(kind=kind, tick=self.model.bi.step_n, **values),
                allow_nan=False,
                separators=(",", ":"),
            ),
            file=self.file,
        )

    def record(self, key, start):
        if self.pilot:
            self.samples[key].append(elapsed(start))

    def probe(self, key):
        start = now()
        before = self.state()
        score = c.evaluate(self.model, self.panels[key[-1]])
        require(self.state() == before, "probe changed state or RNG")
        self.log("probe", key=key, state=before, **score, **elapsed(start))
        self.record("panels", start)

    def close(self, index, count):
        start = now()
        self.replay.close(self.stage, count)
        self.stage = None
        groups = []
        if self.arm == "L":
            self.policy, groups = expand_lock(self.model, self.policy, self.tie)
        cost = elapsed(start)
        self.log(
            "close",
            task=TASKS[index],
            staged=count if self.arm in "ARF" else 0,
            groups=groups,
            state=self.state(),
            **cost,
        )
        self.record("closes", start)

    def train(self, index, *, short=False):
        task = TASKS[index]
        rng = [self.model.a_rng, self.model.b_rng, *self.extra][index]
        # Keep only this task's fresh training bytes; the evaluator owns panels.
        stream = c.source(os.environ["K13_ARCHIVE"], index)[: c.k.TRAIN_END]
        if index != 1:
            self.probe("entry_" + task)
        start = now()
        self.stage = self.replay.stage()
        self.log(
            "stage",
            task=task,
            history_bytes=sum(map(len, self.replay.reservoirs)),
            staging_bytes=len(self.stage.raw) if self.stage else 0,
            **elapsed(start),
        )
        steps = c.STEPS[index]
        for i in range(1, steps + 1):
            start = now()
            starts = data.draw_starts(rng)
            raw = c.windows(stream, starts)
            batch = self.replay.batch(raw)
            insert_start = now()
            if self.stage:
                self.stage.add(raw)
            insert_ns = elapsed(insert_start)["wall_ns"] if self.stage else 0
            replay_rows = (len(batch) - len(raw)) // c.k.WIDTH
            require(replay_rows == (4 if self.arm in "RF" else 0), "incorrect dose")
            step = c.update(self.model, batch, self.policy)
            cost = elapsed(start)
            self.log(
                "update",
                task=task,
                starts=data.hash_starts(starts),
                fresh=sha(raw),
                replay=sha(batch[len(raw) :]),
                replay_rows=replay_rows,
                insert_ns=insert_ns,
                **step,
                **cost,
            )
            self.record(self.arm, start)
            if short and i == 8:
                # Unscored timing only. Finish Algorithm R on the same B tape
                # to time a full close without paying for another 104 updates.
                if self.stage:
                    for _ in range(i, steps):
                        self.stage.add(c.windows(stream, data.draw_starts(rng)))
                break
            if i == steps - 16:
                self.probe("early_" + task)
        if not short:
            for seen in TASKS[: index + 1]:
                self.probe(task + seen)
            if index == 0:
                self.probe("entry_B")
        self.close(index, steps * c.k.BATCH)

    def common(self, bank_file):
        self.train(0)
        require(self.model.bi.step_n == 400, "A clock")
        self.log(
            "checkpoint",
            state=self.state(),
            allocations=self.model.allocation_receipt(),
        )
        bank_file.write(self.replay.reservoirs[0])
        return self.model.snapshot(), self.replay.insert.getstate(), self.state()

    def branch(self, fork, bank_file):
        snapshot, insert, expected = fork
        self.model.restore(snapshot)
        if self.arm in "RF":
            bank_file.seek(0)
            self.replay.reservoirs.append(bytearray(bank_file.read(c.BYTES)))
            self.replay.insert.setstate(insert)
            self.replay.completed = 1
        state = self.state()
        require(
            all(state[k] == v for k, v in expected.items() if k != "bank"),
            "A fork drift",
        )
        if self.arm in "RF":
            require(state["bank"] == expected["bank"], "A reservoir fork drift")
        self.log("fork", state=state)
        if self.arm in "NL":
            self.close(0, 0)
        short = self.pilot and self.arm != "N"
        for index in range(1, 2 if short else 4):
            self.train(index, short=short)
        require(self.model.bi.step_n == (408 if short else c.TOTAL), "end clock")
        self.log("end", state=self.state(), allocations=self.model.allocation_receipt())


def run(directory, seed, pilot):
    resources.require_supervised_worker()
    engine.setup_cpu()
    require(seed in c.SEEDS and (not pilot or seed == c.SEEDS[0]), "unregistered seed")
    archive = os.environ["K13_ARCHIVE"]
    panels, sources = {}, {}
    for i, task in enumerate(TASKS):
        stream = c.source(archive, i)
        panels[task] = c.panel(stream)
        sources[task] = {
            "member": c.TASKS[i],
            "stream": sha(stream),
            "panel": sha(panels[task]),
        }
        del stream
    shift = c.SEEDS.index(seed) % len(c.ARMS)
    order = c.ARMS[shift:] + c.ARMS[:shift]
    resources.write_json(
        directory / "seed.json",
        {
            "pid": os.getpid(),
            "seed": seed,
            "pilot": pilot,
            "order": order,
            "sources": sources,
            "torch": engine.torch.__version__,
            "numpy": engine.np.__version__,
            "device": "cpu",
            "threads": engine.torch.get_num_threads(),
            "affinity": sorted(os.sched_getaffinity(0)),
        },
    )
    samples = {a: [] for a in ("A", *c.ARMS, "panels", "closes")} if pilot else None
    marker = directory / "phase"
    with tempfile.TemporaryFile(dir=directory) as transport:
        for arm in "A" + order:
            gc.collect()
            trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
            if trim:
                trim(0)
            marker.with_suffix(".tmp").write_text(arm)
            marker.with_suffix(".tmp").replace(marker)
            print(f"{seed} {arm} start", flush=True)
            phase = Phase(directory, seed, arm, panels, samples)
            with (directory / f"{arm}.jsonl").open("x", buffering=1) as phase.file:
                if arm == "A":
                    fork = phase.common(transport)
                else:
                    phase.branch(fork, transport)
            del phase
            marker.replace(directory / f"{arm}.complete")
    if pilot:
        resources.write_json(directory / "samples.json", samples)


if __name__ == "__main__":
    path, seed, mode = sys.argv[1:]
    require(mode in ("PILOT", "SCREEN"), "worker mode")
    run(Path(path), int(seed), mode == "PILOT")
