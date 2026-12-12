"""S-W20 paired CPU screen. Run as a module in a fresh Linux process."""

import argparse
from bisect import bisect_right
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import sys
import tempfile
from time import perf_counter_ns, process_time
import traceback

from . import data

BASE = "1e560f97c594e63ebd93582db350ea897ac914d1"
SEEDS = range(3101, 3117)
STEPS = 416
SEAM = 256
STRIDES = (8, 16)
ORDERS = ("STH", "THS", "HST", "HTS", "TSH", "SHT")
ARMS = ("S", "T8", "T16", "H8", "H16")


def order(index):
    """Both triples project to the audit permutation. Alternate which stride goes first."""
    strides = STRIDES[::-1] if index % 2 else STRIDES
    return [arm for letter in ORDERS[index % 6]
            for arm in (["S"] if letter == "S" else [letter + str(s) for s in strides])]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def configure():
    global torch, np, F, train, Hourglass, make_trainer
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      CUDA_VISIBLE_DEVICES="")
    import torch
    import numpy as np
    from torch.nn import functional as F
    from .. import train
    from .model import Hourglass, make_trainer
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(torch.get_default_dtype() == torch.float32 and train.CTX == 512, "chassis")
    require(torch.get_num_threads() == 1 and len(os.sched_getaffinity(0)) == 1, "CPU")


def inputs(books, pilot):
    batches, panels = [], []
    for book, n in zip(books, [SEAM, STEPS - SEAM]):
        stream = np.frombuffer(book, dtype=np.uint8)
        reader = train.SequentialBatches(stream, data.TRAIN_END, 2, 512)
        batches.extend(reader.next() for _ in range(n))
        require(not reader.passes and reader.pos == n * 1024, "wrap")
        pos = 300000 if pilot else data.TRAIN_END
        panels.append(torch.tensor(stream[pos:pos + 64 * 513], dtype=torch.long).view(64, 513))
    return batches, panels


def digest(*items):
    h = hashlib.sha256()

    def add(x):
        if isinstance(x, torch.Tensor):
            add((str(x.dtype), list(x.shape)))
            h.update(x.detach().contiguous().numpy().tobytes())
        elif isinstance(x, dict):
            add(sorted(x.items()))
        elif isinstance(x, (list, tuple)):
            h.update(b"[")
            for v in x:
                add(v)
            h.update(b"]")
        else:
            h.update(repr(x).encode() + b"\0")

    add(items)
    return h.hexdigest()


def hashes(model, trainer):
    common = [model.tok, model.blocks[0], model.blocks[-1], model.lnf]
    shared = [m.state_dict() for m in common]
    votes = [trainer.alpha, trainer.beta, trainer.alpha_0, trainer.bits, trainer.evid]
    return dict(model=digest(model.state_dict()), votes=digest(votes),
                shared=digest(shared, [v[:4] + v[-4:] for v in votes]),
                optimizer=digest(trainer.opt.state_dict(), trainer.eta_mult, trainer.step_n),
                rng=digest(torch.get_rng_state(), trainer.rng.get_state()))


def build(arm, seed):
    torch.manual_seed(seed)
    model = train.Tiny(3, 64) if arm == "S" else Hourglass(int(arm[1:]), hostile=arm[0] == "H")
    return model, make_trainer(model)


def update(model, trainer, row, step):
    x, y = row[:, :-1], row[:, 1:]
    if isinstance(model, Hourglass):
        loss, _, scale = model.loss(x, y)
    else:
        loss, _, scale = train.chunked_margin_gated_loss(model, x, y)
    trainer.margin_scale = scale
    trainer.step(loss, done=step / STEPS)
    return float(loss.detach())


def score(model, panels):
    with torch.inference_mode():
        scores = []
        for panel in panels:
            total = 0.0
            for rows in panel.split(2):
                logits = model(rows[:, :-1]).reshape(-1, 256)
                loss = F.cross_entropy(logits, rows[:, 1:].reshape(-1), reduction="none")
                total += loss.double().sum().item()
            scores.append(total / (panel.size(0) * 512 * math.log(2)))
        return scores


def forward_times(model, x):
    with torch.inference_mode():
        for _ in range(4):
            model(x)
        times = []
        for _ in range(32):
            start = perf_counter_ns()
            model(x)
            times.append(perf_counter_ns() - start)
    return times


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def swap():
    return int(next(line for line in Path("/proc/self/status").read_text().splitlines()
                    if line.startswith("VmSwap:")).split()[1]) * 1024


def guard():
    require(rss() < 1_000_000_000 and not swap(), "screen memory or swap")


def timed_arm(arm, seed, batches, panels, checkpoint, pilot):
    from .diagnostics import diagnose
    from .stream import preflight

    start = perf_counter_ns()
    model, trainer = build(arm, seed)
    result = dict(arm=arm, seed=seed, parameters=sum(p.numel() for p in model.parameters()),
                  initial=hashes(model, trainer), update_ns=[], losses=[])
    setup = perf_counter_ns() - start
    result["before"] = score(model, panels)
    count = 64 if pilot else STEPS
    elapsed = 0
    for i, row in enumerate(batches[:count]):
        start_step = perf_counter_ns()
        loss = update(model, trainer, row, i)
        dt = perf_counter_ns() - start_step
        result["update_ns"].append(dt)
        elapsed += dt
        require(math.isfinite(loss) and dt > 0, "invalid update")
        result["losses"].append(loss)
        if checkpoint is not None:
            # Exact FP32 post-update weights. Only one seed's files exist at a
            # time. Logging, evaluation and checkpoint I/O are outside the clock.
            with torch.no_grad():
                torch.nn.utils.parameters_to_vector(model.parameters()).numpy().tofile(checkpoint)
        if i + 1 == (32 if pilot else SEAM):
            result["seam"] = score(model, panels)
        if i % 32 == 0:
            guard()
    result["after"] = score(model, panels)
    result["final"] = hashes(model, trainer)
    result["flips"] = trainer.flips
    result["forward_ns"] = forward_times(model, panels[1][:1, :-1])
    if arm != "S":
        result["signal"] = [diagnose(model, p) for p in panels]
    if arm.startswith("H"):
        result["head_norm"] = float(model.bias_head.weight.detach().norm())
        require(result["head_norm"] > 0, "bias head failed to learn")
    if pilot:
        # Time extra panel scores for matched wall comparisons, on train bytes only.
        for _ in range(2 if arm == "S" else 1):
            score(model, panels)
        duration = perf_counter_ns() - start
        probes = duration - elapsed - setup
        result["projection_s"] = 1.35 * (setup + 6.5 * elapsed + probes) / 1e9
        require(result["projection_s"] <= 65, "pilot over budget")
        result["checks"] = preflight(model, batches[0][:, :-1])
        # Repeat from scratch without evaluation/checkpointing to detect drift.
        same, opt = build(arm, seed)
        for i, row in enumerate(batches[:count]):
            require(update(same, opt, row, i) == result["losses"][i], "step replay")
        require(hashes(same, opt) == result["final"], "state replay")
        result["replay_exact"] = True
    result.update(train_ns=elapsed, wall_ns=perf_counter_ns() - start,
                  peak_bytes=rss(), swap_bytes=swap(), cpu_s=process_time())
    guard()
    return result


def worker(path, arm, seed, batches, panels, pilot):
    """Isolate each arm's high-water mark. The single-threaded parent waits."""
    pid = os.fork()
    if pid == 0:
        try:
            # Leave room for setup and shutdown within the aggregate CPU cap.
            resource.setrlimit(resource.RLIMIT_CPU, (100 if pilot else 65, 110 if pilot else 70))
            with path.with_suffix(".weights").open("wb") as weights:
                result = timed_arm(arm, seed, batches, panels,
                                   None if arm.startswith("H") else weights, pilot)
            path.write_text(json.dumps(result, allow_nan=False))
        except BaseException:
            traceback.print_exc()
            os._exit(1)
        os._exit(0)
    _, status = os.waitpid(pid, 0)
    require(status == 0, f"{arm} {seed} child failed: {status}")
    return json.loads(path.read_text())


def last_step(times, budget):
    from itertools import accumulate
    return bisect_right(list(accumulate(times)), budget)


def wall_score(path, arm_result, budget, panels):
    times = arm_result["update_ns"]
    k = last_step(times, budget)
    require(k > 0, "no complete update")
    model, _ = build(arm_result["arm"], arm_result["seed"])
    n = arm_result["parameters"]
    require(path.stat().st_size == len(times) * n * 4, "checkpoint length")

    def restore(step):
        values = np.fromfile(path, dtype=np.float32, count=n, offset=(step - 1) * n * 4)
        torch.nn.utils.vector_to_parameters(torch.from_numpy(values), model.parameters())

    restore(len(times))
    require(digest(model.state_dict()) == arm_result["final"]["model"], "inexact checkpoint")
    restore(k)
    return dict(steps=k, used_ns=sum(times[:k]), bpb=score(model, panels),
                model_sha256=digest(model.state_dict()))


def cpu():
    return process_time() + sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])


def trial(seed, index, inputs_, pilot):
    batches, panels = inputs_
    arms, wall = {}, {}
    sequence = list(ARMS) if pilot else order(index)
    with tempfile.TemporaryDirectory(prefix="w20-") as tmp:
        for name in sequence:
            require(cpu() < 3440, "aggregate CPU reserve")
            gc.collect()
            arms[name] = worker(Path(tmp, name + ".json"), name, seed, batches, panels, pilot)
            s = arms[name]
            print(seed, name, round(s["train_ns"] / 1e9, 3), s["peak_bytes"],
                  round(cpu(), 2), s.get("projection_s", ""), flush=True)
        stock = arms["S"]
        for name, r in arms.items():
            require(r["initial"]["shared"] == stock["initial"]["shared"], "shared init")
            require(r["initial"]["rng"] == stock["initial"]["rng"], "initial RNG")
            require(r["final"]["rng"] == stock["final"]["rng"], "vote draws")
            require(r["peak_bytes"] <= stock["peak_bytes"] + 32 * 2**20, "extra RSS")
            if name.startswith("T"):
                require(r["parameters"] == stock["parameters"] and r["initial"] == stock["initial"],
                        "matched state")
                budget = min(stock["train_ns"], r["train_ns"])
                wall[name] = dict(budget_ns=budget)
                for arm in ("S", name):
                    wall[name][arm] = wall_score(Path(tmp, arm + ".weights"), arms[arm],
                                                budget, panels)
    guard()
    return dict(seed=seed, order=sequence, arms=arms, wall=wall,
                parent_peak_bytes=rss(), cpu_s=cpu())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    start = perf_counter_ns()
    args.out.mkdir(parents=True, exist_ok=False)
    configure()
    books = data.load_books(args.archive)
    # Initialize CPU and optimizer libraries once before taking per-arm forks.
    build("S", 0)
    folder = Path(__file__).parent
    meta = dict(base=BASE, torch=torch.__version__, numpy=np.__version__, python=sys.version,
                cpu=next(x.split(":", 1)[1].strip() for x in Path("/proc/cpuinfo").read_text()
                         .splitlines() if x.startswith("model name")), platform=platform.platform(),
                affinity=sorted(os.sched_getaffinity(0)), threads=torch.get_num_threads(),
                deterministic=torch.are_deterministic_algorithms_enabled(), archive=data.ARCHIVE_SHA,
                source={p.name: data.sha(p.read_bytes()) for p in
                        [folder.parent / "train.py", *sorted(folder.glob("*.py"))]},
                books=[data.sha(b) for b in books], trainer=train.LOCKED)
    pilot = trial(3000, 0, inputs(books, True), True)
    (args.out / "pilot.json").write_text(json.dumps(pilot, allow_nan=False))
    samples = inputs(books, False)
    meta.update(batches=digest(samples[0]), panels=[data.sha(p.byte().numpy().tobytes())
                                                  for p in samples[1]])
    (args.out / "config.json").write_text(json.dumps(meta, indent=2))
    with (args.out / "pairs.jsonl").open("x") as f:
        for index, seed in enumerate(SEEDS):
            record = trial(seed, index, samples, False)
            f.write(json.dumps(record, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
    maximum = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    totals = dict(cpu_s=cpu(), wall_s=(perf_counter_ns() - start) / 1e9,
                  parent_peak_bytes=rss(), max_child_peak_bytes=maximum,
                  sum_peak_bound_bytes=rss() + maximum, swap_bytes=swap())
    require(cpu() < 3540 and totals["sum_peak_bound_bytes"] < 1_000_000_000, "resource limit")
    (args.out / "resources.json").write_text(json.dumps(totals, indent=2))
    print(totals, flush=True)


if __name__ == "__main__":
    main()
