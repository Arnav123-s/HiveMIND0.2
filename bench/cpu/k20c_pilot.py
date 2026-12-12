"""Offline, one-seed P3b pilot. No screen, remote runner or accelerator path."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import resource
import statistics
import time
import zipfile

from standalone import Standalone, limit_process

ARMS = ("bare", "fixed", "integrated")
SEED, SESSIONS, TICKS = 977, 16, 8
CTX, BATCH = 512, 2
STRIDE = CTX * BATCH * TICKS
BOOKS = ("gutenberg/austen-emma.txt", "gutenberg/austen-persuasion.txt")
ARCHIVE = "2d3c3ab548c653944310f37f536443ec85d0a0ad855fcae217a0c9efdce2d611"
CAP = 10_000_000_000
CG = Path("/sys/fs/cgroup")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def put(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, allow_nan=False, indent=2)
        stream.write("\n")


def training(path):
    require(sha(path.read_bytes()) == ARCHIVE, "wrong Gutenberg ZIP")
    with zipfile.ZipFile(path) as archive:
        data = [archive.read(name)[:SESSIONS * STRIDE + 1] for name in BOOKS]
    require(all(len(raw) == SESSIONS * STRIDE + 1 for raw in data), "short book")
    return data


def digest(s):
    h = hashlib.sha256()
    for k, a in sorted(s.state().items()):
        h.update(k.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def features(s):
    if not s.read:
        return {}
    r = s.read
    return dict(draw=r.draw, bits=sha(r.bits.numpy()), alpha=sha(r.alpha.detach().numpy()),
                beta=sha(r.beta.detach().numpy()), weight=sha(r.layer.weight.detach().numpy()))


def train(args, arm, folder, barrier, pin):
    import torch
    books = training(args.archive)
    store = folder / "store"
    steps, forwards, snapshots, losses, changes, saves = [], [], [], [], [], []
    with Standalone(args.export, store, threads=1, arm=arm, seed=SEED, paired=True) as m:
        s = m.attach()
        require(s.step == 0 and s.model.d == 768 and len(s.model.blocks) == 12
                and s.model.ctx == 512 and sum(q.weight.numel() for q in s.model.qlinears()) == 84_934_656,
                "unexpected start")
        initial = features(s)
        if arm == "fixed":
            require(torch.equal(s.read.bits, torch.eye(768, dtype=torch.uint8)), "identity")
        tick = 0
        original = s.read.bits.clone() if s.read else None
        previous = original

        def before():
            nonlocal tick
            if s.step % 32 == 0:
                pin(s.step // 32)
            barrier.wait()
            tick = time.perf_counter_ns()

        def after(current):
            nonlocal previous
            steps.append(time.perf_counter_ns() - tick)
            if current.read:
                changes.append(int((previous != current.read.bits).sum()))
                previous = current.read.bits.clone()
            if arm == "fixed":
                require(features(current) == initial, "fixed head moved")

        for book in books:
            for offset in range(0, len(book) - 1, STRIDE):
                payload = book[offset:offset+STRIDE+1]
                losses.extend(s.advance(payload, before_step=before, observe=after))
                start = time.perf_counter_ns()
                key = s.save()
                saves.append(time.perf_counter_ns()-start)
                raw = (store / (key + ".npz")).read_bytes()
                require(sha(raw) == key, "incorrect publication")
                snapshots.append(dict(key=key, bytes=len(raw), step=s.step))
                if arm == "bare":
                    print(f"{s.step} matched updates, mean {statistics.fmean(steps)/1e6:.3f} ms", flush=True)
        require(s.step == 256 and s.cursor == 262144 and len(steps) == 256, "incomplete run")
        final = features(s)
        if arm == "integrated":
            require(sum(changes) == s.read.vote.flips > 0 and final["alpha"] != initial["alpha"]
                    and final["beta"] != initial["beta"], "inactive read")
        require(len({o["bytes"] for o in snapshots}) == 1, "snapshot envelope changed")
        state = digest(s)
        # Frozen FP32 forward as in 4d2fed6. Timing replays only training bytes.
        s.model.eval()
        with torch.no_grad():
            for side in range(2):
                pin(side)
                for j in range(58):
                    x = torch.tensor([list(books[0][1024*j:1024*j+512])])
                    barrier.wait()
                    start = time.perf_counter_ns()
                    y = s.model(x)
                    elapsed = time.perf_counter_ns()-start
                    if j >= 10:
                        forwards.append(elapsed)
                    require(y.shape == (1, 512, 256) and torch.isfinite(y).all(), "bad forward")
        # Measure real serving prefill separately from the K20c FP32 clock.
        native = []
        for side in range(3):
            pin(side)
            for j in range(5):
                data = books[0][1024*j:1024*j+512]
                barrier.wait()
                start = time.perf_counter_ns()
                logits = m.infer(data)
                elapsed = time.perf_counter_ns() - start
                if j:
                    native.append(elapsed)
                require(logits.shape == (512, 256), "bad native prefill")
        barrier.wait()
        require(state == digest(s), "forward mutation")
        return dict(seed=SEED, export=s.packed, input_hashes=list(map(sha, books)),
                    initial=initial, final=final, frozen_state=state, steps_ns=steps,
                    forward_ns=forwards, native_ns=native, save_ns=saves, snapshots=snapshots, losses=losses,
                    bit_transitions=changes, replay_rng=sha(s.update.rng.get_state().numpy()),
                    changed_per_half=[] if original is None else
                    [int(b.sum()) for b in (original != s.read.bits).chunk(2)],
                    backend=m.engine.plan, snapshot_bytes=len(raw), cap_delta=len(raw)-262144)


def score(args, arm, folder, barrier, pin):
    import numpy as np
    from k20c_panel import verify_panel
    record = json.loads((folder / "train.json").read_text())
    require(sha(args.archive.read_bytes()) == ARCHIVE, "wrong archive")
    panel = verify_panel(args.panel, args.archive, args.export)
    put(folder / "overlap.json", panel)
    pin(0)
    with Standalone(args.export, folder / "store", threads=1, arm=arm, seed=SEED, paired=True) as m:
        s = m.attach()
        require(digest(s) == record["frozen_state"] and s.head == record["snapshots"][-1]["key"],
                "different frozen model")
        # A model sees just one revealed byte and its position. The first byte
        # of each independent context receives the uniform 256-way prior.
        def document(engine, path, output):
            raw = path.read_bytes()
            require(sha(raw) == panel["documents"][path.name]["sha256"], "changed document")
            logits = np.zeros(256, dtype=np.float32)
            bits = []
            start = time.perf_counter_ns()
            with (output / (path.name + ".f32")).open("xb") as stream:
                for i, byte in enumerate(raw):
                    pos = i % CTX
                    if pos == 0:
                        logits = np.zeros(256, dtype=np.float32)
                    z = logits.astype(np.float64)
                    z -= z.max()
                    logp = z - math.log(float(np.exp(z).sum()))
                    require(np.isfinite(logp).all() and abs(np.exp(logp).sum()-1) < 1e-12,
                            "unnormalized distribution")
                    stream.write(logits.tobytes())
                    bits.append(-float(logp[byte]) / math.log(2))
                    if pos < CTX-1:
                        logits = engine.forward_step(byte, pos)
            elapsed = time.perf_counter_ns()-start
            np.asarray(bits, dtype="<f8").tofile(output / (path.name + ".f64"))
            return dict(bytes=len(raw), bits=math.fsum(bits), bpb=math.fsum(bits)/len(raw),
                        ns=elapsed, sha256=sha(raw))

        def evaluate(machine, out):
            docs = {name: document(machine.engine, args.panel / name, out)
                    for name in sorted(panel["documents"])}
            bits = math.fsum(v["bits"] for v in docs.values())
            n = sum(v["bytes"] for v in docs.values())
            return dict(documents=docs, bytes=n, bits=bits, side_bits=0, bpb=bits/n)

        barrier.wait()
        final = evaluate(m, folder)
        require(digest(s) == record["frozen_state"], "learning during scoring")
        before = folder / "before"
        before.mkdir()
        # Separate, immutable initial state. Never roll back the scored store.
        with Standalone(args.export, before / "store", threads=1, arm=arm, seed=SEED, paired=True) as base:
            base.attach()
            initial = evaluate(base, before)
        return dict(post=final, pre=initial, state=record["frozen_state"])


def worker(args, index, barrier):
    start = time.monotonic()
    arm = ARMS[index]
    folder = args.work / arm
    cpus = args.cpus
    os.sched_setaffinity(0, {cpus[index]})
    limit_process(3_000_000_000)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(torch.version.cuda is None, "CPU-only torch required")
    placements = []

    def pin(phase):
        barrier.wait()
        cpu = cpus[(index + phase) % len(cpus)]
        os.sched_setaffinity(0, {cpu})
        require(os.sched_getaffinity(0) == {cpu}, "CPU pin")
        placements.append(cpu)

    if args.stage == "train":
        folder.mkdir()
        result = train(args, arm, folder, barrier, pin)
    else:
        result = score(args, arm, folder, barrier, pin)
    result.update(arm=arm, cpus=placements, peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  wall_s=time.monotonic()-start, cpu_s=time.process_time())
    put(folder / (args.stage+".json"), result)


def run(args):
    require(len(set(args.cpus)) == 3 and set(args.cpus) <= os.sched_getaffinity(0), "need 3 CPUs")
    if args.stage == "train":
        args.work.mkdir()
    (args.work / (args.stage+".started")).touch(exist_ok=False)
    start = time.monotonic()
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(3, timeout=180)
    jobs = [ctx.Process(target=worker, args=(args, i, barrier)) for i in range(3)]
    for job in jobs:
        job.start()
    peak = 0
    try:
        while any(job.is_alive() for job in jobs):
            for job in jobs:
                require(job.exitcode in (None, 0), "pilot worker failed")
                try:
                    status = Path(f"/proc/{job.pid}/status").read_text()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                require(all(int(l.split()[1]) == 0 for l in status.splitlines()
                            if l.startswith("VmSwap:")), "swap detected")
            peak = max(peak, int((CG / "memory.current").read_text()))
            require(peak < CAP, "memory limit")
            time.sleep(.05)
        require(all(job.exitcode == 0 for job in jobs), "pilot worker failed")
    finally:
        for job in jobs:
            if job.is_alive():
                job.terminate()
            job.join()
    records = [json.loads((args.work / arm / (args.stage+".json")).read_text()) for arm in ARMS]
    parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    rss = parent + sum(r["peak_bytes"] for r in records)
    require(rss < CAP, "aggregate memory")
    summary = dict(wall_s=time.monotonic()-start, peak_bytes=rss, parent_bytes=parent,
                   cgroup_sample_peak=peak, swap_bytes_observed=0)
    if args.stage == "train":
        for key in ("input_hashes", "export", "replay_rng"):
            require(records[0][key] == records[1][key] == records[2][key], "unmatched " + key)
        for key in ("draw", "alpha", "beta"):
            require(records[1]["initial"][key] == records[2]["initial"][key], "unmatched " + key)
        for arm, row in zip(ARMS, records):
            a, b = row["steps_ns"], records[0]["steps_ns"]
            summary[arm] = dict(step=sum(a)/sum(b),
                                paired=statistics.fmean(x/y for x,y in zip(a,b,strict=True)),
                                forward=sum(row["forward_ns"])/sum(records[0]["forward_ns"]),
                                native=sum(row["native_ns"])/sum(records[0]["native_ns"]))
    else:
        require(records[0]["post"]["bytes"] == records[1]["post"]["bytes"] ==
                records[2]["post"]["bytes"], "unmatched targets")
        summary["bpb"] = {r["arm"]: r["post"]["bpb"] for r in records}
    put(args.work / (args.stage+".json"), summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "score"))
    for name in ("export", "archive", "work", "panel"):
        parser.add_argument("--"+name, type=Path, required=name != "panel")
    parser.add_argument("--cpus", type=int, nargs=3, default=[0, 2, 4])
    options = parser.parse_args()
    if options.stage == "score" and not options.panel:
        parser.error("score needs --panel")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error('set CUDA_VISIBLE_DEVICES=""')
    run(options)
