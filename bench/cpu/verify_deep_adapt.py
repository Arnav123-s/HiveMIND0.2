"""Verify the opt-in full-48 path against an independent guarded S-W12b checkout.

Use --streams for the first three authenticated S-W12b windows. The offline
laptop fallback uses the original S-W12 README offsets. Neither path trains
on P3b eval bytes. Each operation starts in a new interpreter.
"""
import argparse
from copy import copy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

from cpu_steal import elapsed, snapshot
from portable import available_cpus

REFERENCE = "1c40544b8681adc867870562e3099a62fc75b064"
CYCLES = 3
THREADS = 4
TOL = .0005


def stream(args, n):
    if args.streams:
        import bench_full48_continual as original
        _, data, source = original.stream(args.streams, n)
        return data, source
    import bench_device as bench
    readme = (args.reference / "README.md").read_bytes()
    if sha256(readme).hexdigest() != bench.README_SHA:
        raise ValueError("unexpected S-W12 input")
    offset = bench.WINDOWS[n-1][1]
    data = readme[offset:offset+2049]
    return data, dict(session=n, file="README.md", offset=offset,
                      sha256=sha256(data).hexdigest(), train_sha256=sha256(data[:1025]).hexdigest(),
                      probe_sha256=sha256(data[1024:]).hexdigest())


def audit(update, data):
    """Check each projection independently against the original P3b anchors."""
    import bench_device as bench
    import torch
    with torch.no_grad():
        layers = [dict(bits_from_p3b=int(torch.count_nonzero(bits != update.base_bits[i])),
                       bit_limit=bits.numel() // 65536,
                       relative_rms=float(((update.alpha[i] - update.anchors[i][1])
                                           / update.alpha_0[i]).square().mean().sqrt()))
                  for i, bits in enumerate(update.bits)]
    guarded = (update.continual and update.radius == 1/256 and len(layers) == 48
               and all(p["bits_from_p3b"] <= p["bit_limit"] and p["relative_rms"] <= 1/256 + 1e-7
                       for p in layers))
    return dict(seed=update.seed, backend=update.kernels.backend, guarded=guarded, layers=layers,
                gradients=[s["gradients"] for s in update.records], flips=update.flips,
                losses=[s["loss"] for s in update.records],
                train_sha256=sha256(data[:1025]).hexdigest(),
                local_bpb=bench.local_bpb(update.model, data, 0))


def probe(update, prompt, machine=None):
    """Probe the same first P3b block through either the FP32 oracle or the live engine."""
    import bench_device as bench
    import torch
    tokens = torch.tensor(list(prompt))[None]
    with torch.inference_mode():
        if machine is None:
            logits = update.model(tokens)
        else:
            logits = torch.from_numpy(machine.infer(prompt))[None]
            cached = machine.engine.forward_step(prompt[-1], len(prompt)-1)
            if cached.tobytes() != logits[0, -1].numpy().tobytes():
                raise ValueError("stale KV cache")
        result = dict(bpb=bench.score(logits, tokens) / (511 * math.log(2)),
                      logits_sha256=sha256(logits.numpy()).hexdigest(),
                      model_sha256=bench.digest(update.model.parameters()))
    if machine is not None:
        store = machine.store
        result.update(head=store.head, step=store.step, cursor=store.cursor,
                      state_sha256=store.state_sha256)
    return result


def reference(args, root, n, prompt):
    # Only this process imports the old modules, including their native library.
    sys.path.insert(0, str(args.reference / "bench/cpu"))
    import bench_full48_continual as original
    original.bind(argparse.Namespace(source=args.reference))
    original.torch.set_num_threads(THREADS)
    data, source = stream(args, n)
    update = original.create(args.export, 1200+n, guarded=True)
    original.reopen(root, n-1, update)
    original.full48.train_steps(update, data[:1025])
    # Use S-W12b's own boundary serialization and restart contract on every window.
    digest = original.publish(root / f"{n:02}.bin", original.boundary(update))
    result = probe(update, prompt)
    meta = dict(session=n, base=original.store.P3B_HASHES, model_sha256=result["model_sha256"],
                boundary_sha256=digest)
    original.publish(root / f"{n:02}.json", json.dumps(meta).encode())
    # W12b stored FP32 Adam clocks. Compare their exact integer values in
    # W13's uint64 layout, preserving the untouched native digest as well.
    normalized = copy(update)
    normalized.opt = copy(update.opt)
    normalized.opt.state = {}
    for parameter, state in update.opt.state.items():
        if state["step"].item() != 8:
            raise ValueError("incomplete S-W12b Adam clock")
        normalized.opt.state[parameter] = dict(state, step=state["step"].to(original.torch.uint64))
    return dict(source=source, probe=result, native_state_sha256=original.store.fingerprint(update),
                state_sha256=original.store.fingerprint(normalized), **audit(update, data))


def worker(args):
    phase, number, scratch, target = args.worker
    n, root = int(number), Path(scratch)
    from standalone import Standalone, limit_process
    cap = limit_process(deep_adapt=True)
    with (args.export / "p3b_eval_slice.bin").open("rb") as f:
        prompt = f.read(512)
    if phase == "reference":
        result = reference(args, root, n, prompt)
    else:
        import torch
        # As in S-W12b, imports and offline scoring are outside the cycle.
        ticks = snapshot()
        start = perf_counter()
        with Standalone(args.export, root / "machine", threads=THREADS, deep_adapt=True,
                        cap_bytes=cap) as machine:
            store = machine.attach()
            result = dict(plan=machine.engine.plan)
            if phase == "learn":
                data = (root / f"input-{n}.bin").read_bytes()
                machine.learn(data[:1025])
                result.update(wall_s=perf_counter()-start, **elapsed(ticks))
                result.update(audit(store.update, data))
            if phase == "rollback":
                machine.rollback(None if target == "P3b" else target)
            result["probe"] = probe(store.update, prompt, machine)
    from bench_device import peak_bytes
    return dict(pid=os.getpid(), peak_rss_bytes=peak_bytes(), **result)


def assess(rows, initial, rollbacks):
    if ([r["session"] for r in rows] != list(range(1, CYCLES+1)) or
            [r["session"] for r in rollbacks] != list(reversed(range(CYCLES)))):
        raise ValueError("missing deep-adapt cycle or rollback")
    gaps = []
    boundaries = [initial["probe"]]
    peak = initial["peak_rss_bytes"]
    for n, row in enumerate(rows, 1):
        candidate, oracle = row["learn"], row["reference"]
        for arm in (candidate, oracle):
            if (arm["seed"] != 1200+n or arm["gradients"] != [48]*8 or
                    arm["train_sha256"] != oracle["source"]["train_sha256"]):
                raise ValueError("wrong seed, projection coverage or training stream")
        after = candidate["probe"]
        if after["step"] != 8*n or after["cursor"] != 1024*n or after["head"] == boundaries[-1]["head"]:
            raise ValueError("wrong published boundary")
        boundaries.append(after)
        row["model_exact"] = after["model_sha256"] == oracle["probe"]["model_sha256"]
        row["state_exact"] = after["state_sha256"] == oracle["state_sha256"]
        gaps.append(max(abs(candidate["local_bpb"] - oracle["local_bpb"]),
                        abs(after["bpb"] - oracle["probe"]["bpb"])))
        row["parity_gap_bpb"] = gaps[-1]
        peak = max(peak, candidate["peak_rss_bytes"], row["reload"]["peak_rss_bytes"])

    reloads = [(r["reload"]["probe"], boundaries[r["session"]]) for r in rows]
    restored = []
    for row in rollbacks:
        for key in ("swap", "reopen"):
            peak = max(peak, row[key]["peak_rss_bytes"])
            restored.append((row[key]["probe"], boundaries[row["session"]]))
    worst = max(r["learn"]["wall_s"] for r in rows)
    gates = dict(single_cycle=gaps[0] <= TOL, multi_cycle=max(gaps[1:]) <= TOL,
                 guarded=all(row[k]["guarded"] for row in rows for k in ("learn", "reference")),
                 reload=all(a == b for a, b in reloads), rollback=all(a == b for a, b in restored),
                 rss=peak <= 2_500_000_000, cycle=worst <= 14.3)
    return dict(gates=gates, passed=all(gates.values()), single_gap_bpb=gaps[0],
                multi_max_gap_bpb=max(gaps[1:]), peak_rss_bytes=peak, max_wall_s=worst,
                reload_max_bpb_gap=max(abs(a["bpb"] - b["bpb"]) for a, b in reloads),
                rollback_max_bpb_gap=max(abs(a["bpb"] - b["bpb"]) for a, b in restored))


def run(args, root):
    from benchmark_p3 import git_rev, write_json
    from checkpoint_inputs import p3b_inputs
    files, manifest = p3b_inputs(args.export)
    git = ["git", "-C", args.reference]
    if (subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REFERENCE or
            subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "bench/cpu",
                            "training/experiments"]).returncode):
        raise ValueError("need a clean S-W12b reference at " + REFERENCE)
    sys.path.insert(0, str(args.reference / "bench/cpu"))
    for n in range(1, CYCLES+1):
        data, _ = stream(args, n)
        (root / f"input-{n}.bin").write_bytes(data)

    def invoke(phase, n=0, target="P3b"):
        cmd = [sys.executable, __file__, args.export, args.reference, args.output,
               "--worker", phase, str(n), root, target]
        if args.streams:
            cmd.extend(["--streams", args.streams])
        ticks = snapshot()
        start = perf_counter()
        row = json.loads(subprocess.check_output(cmd))
        row["process"] = dict(wall_s=perf_counter()-start, **elapsed(ticks))
        return row

    initial = invoke("read")
    rows, rollbacks = [], []
    report = dict(revision=git_rev(), reference=REFERENCE, threads=THREADS,
                  affinity=sorted(available_cpus()), packed_sha256=manifest["packed_sha256"],
                  held_probe=dict(file=files["heldout"].name, offset=0, targets=511),
                  windows="S-W12b" if args.streams else "S-W12 README", local_targets=1024,
                  initial=initial, cycles=rows, rollbacks=rollbacks)
    for n in range(1, CYCLES+1):
        row = dict(session=n, reference=invoke("reference", n), learn=invoke("learn", n),
                   reload=invoke("read"))
        rows.append(row)
        write_json(args.output, report)
        print(n, "cycle", row["learn"]["wall_s"], "steal %", row["learn"]["steal_pct"], flush=True)
    for n in reversed(range(CYCLES)):
        target = rows[n-1]["learn"]["probe"]["head"] if n else "P3b"
        rollbacks.append(dict(session=n, swap=invoke("rollback", n, target), reopen=invoke("read")))
    result = assess(rows, initial, rollbacks)
    write_json(args.output, dict(**report, **result))
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("export", type=Path)
    p.add_argument("reference", type=Path, help="built, clean 1c40544 checkout")
    p.add_argument("output", type=Path)
    p.add_argument("--streams", type=Path, help="S-W12b full48_streams.py output")
    p.add_argument("--worker", nargs=4, help=argparse.SUPPRESS)
    args = p.parse_args()
    args.reference = args.reference.resolve()
    if args.worker:
        print(json.dumps(worker(args), allow_nan=False))
        return 0
    with tempfile.TemporaryDirectory() as scratch:
        return run(args, Path(scratch))


if __name__ == "__main__":
    raise SystemExit(main())
