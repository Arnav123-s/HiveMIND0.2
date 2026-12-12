"""Fresh interpreters, with no stored learner fork and no feedback from probes."""

import json
import os
import random
import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter_ns

from .. import k14_contract as c
from ..k13 import data, engine, resources
from ..k13.data import require, sha
from ..k14.worker import TASKS, bank_state
from . import audit, panels
from .moments import Contrast


def state(model, memory):
    return {
        "engine": model.digest(),
        "rates": [model.bi.eta0, model.bi.eta_min],
        "moments": memory.digest() if memory is not None else None,
    }


def train(directory, seed, arm, pilot):
    payloads = audit.payloads(os.environ["K13_ARCHIVE"], seed, arm, pilot)
    model = c.new_engine(seed)
    start = perf_counter_ns()
    memory = Contrast() if arm == "T" else None
    replay = c.Replay(seed, arm) if arm == "F" else None
    init_ns = perf_counter_ns() - start

    def log(kind, **fields):
        row = dict(kind=kind, tick=model.bi.step_n, **fields)
        print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=tape)

    def probe(key):
        before = state(model, memory)
        spool = memory is not None and key in audit.OLD
        with (directory / f"{key}.views").open("xb") if spool else nullcontext() as f:
            result = panels.evaluate(model, payloads[key[-1]], memory, f)
        require(state(model, memory) == before, "probe changed learner, RNG or memory")
        log("probe", key=key, panel=sha(payloads[key[-1]]), state=before, **result)

    with (directory / f"{arm}.jsonl").open("x", buffering=1) as tape:
        log("start", ns=init_ns, memory_bytes=memory.nbytes if memory else 0)
        for i, book in enumerate(TASKS):
            rng = random.Random(seed + c.OFFSETS[i])
            stream = c.source(os.environ["K13_ARCHIVE"], i)[: c.k.TRAIN_END]
            probe("entry_" + book)
            start = perf_counter_ns()
            stage = replay.stage() if replay else None
            log("stage", ns=perf_counter_ns() - start)
            for step in range(1, c.STEPS[i] + 1):
                start = perf_counter_ns()
                starts = data.draw_starts(rng)
                raw = c.windows(stream, starts)
                batch = replay.batch(raw) if replay else raw
                if stage is not None:
                    stage.add(raw)
                result = c.update(model, batch)
                if memory is not None:
                    memory.observe(raw)
                cost = perf_counter_ns() - start
                log(
                    "update", ns=cost, wall_ns=cost, starts=data.hash_starts(starts),
                    fresh=sha(raw), replay=sha(batch[len(raw):]),
                    replay_rows=(len(batch) - len(raw)) // 9, insert_ns=0, **result,
                )
                if step == c.STEPS[i] - 16:
                    probe("early_" + book)
            del stream
            for seen in TASKS[: i + 1]:
                probe(book + seen)
            start = perf_counter_ns()
            if replay:
                replay.close(stage, c.STEPS[i] * c.k.BATCH)
            stage = None
            log("close", ns=perf_counter_ns() - start,
                bank=bank_state(replay) if replay else None)


def run_controls(directory, seed, pilot):
    """Reconstruct factors from the independent fresh tape, never from a model."""
    archive = os.environ["K13_ARCHIVE"]
    payloads = audit.payloads(archive, seed, "controls", pilot)
    memory = Contrast()
    # Only the offline evaluator maintains the three counterfactuals.
    omit = {t: Contrast() for t in "ABC"}
    cells, checkpoints = {}, {}
    for i, book in enumerate(TASKS):
        checkpoints["entry_" + book] = memory.digest()
        rng = random.Random(seed + c.OFFSETS[i])
        stream = c.source(archive, i)[: c.k.TRAIN_END]
        for step in range(1, c.STEPS[i] + 1):
            raw = c.windows(stream, data.draw_starts(rng))
            memory.observe(raw)
            for target, counterfactual in omit.items():
                if book == target:
                    counterfactual.decay()
                else:
                    counterfactual.observe(raw)
            if step == c.STEPS[i] - 16:
                checkpoints["early_" + book] = memory.digest()
        del stream
        for target in TASKS[: i + 1]:
            key = book + target
            checkpoints[key] = memory.digest()
            if target != book:
                detail = panels.controls(
                    payloads[target], directory / f"{key}.views", memory, omit[target]
                )
                cells[key] = dict(detail, target=target, panel=sha(payloads[target]))
    resources.write_json(directory / "controls.json", dict(cells=cells, states=checkpoints))


def main():
    resources.require_supervised_worker()
    engine.setup_cpu()
    path, number, arm, mode = sys.argv[1:]
    directory, seed = Path(path), int(number)
    require(mode in ("PILOT", "SCREEN") and seed in c.SEEDS, "unregistered run")
    pilot = mode == "PILOT"
    require(not pilot or seed == c.SEEDS[0], "pilot seed")
    require(arm in audit.order(seed), "worker role")
    if arm == "controls":
        run_controls(directory, seed, pilot)
    else:
        train(directory, seed, arm, pilot)
    print(json.dumps(dict(
        pid=os.getpid(), seed=seed, arm=arm, mode=mode,
        threads=engine.torch.get_num_threads(), device="cpu",
        torch=engine.torch.__version__, numpy=engine.np.__version__,
    )))


if __name__ == "__main__":
    main()
