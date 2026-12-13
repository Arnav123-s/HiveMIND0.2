"""Compare durable W13 inference and every learner step across real process restarts."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from standalone import Standalone, limit_process
from portable import address_space_limit
from cpu_steal import elapsed, snapshot


def probe(machine, data):
    import torch
    from bench_persistence import bench, identity

    logits = machine.infer(data)
    # Exercise the cached interface too. Every publication must clear the old prefix.
    cached = machine.engine.forward_step(data[-1], len(data)-1)
    if cached.tobytes() != logits[-1].tobytes():
        raise ValueError("cached and sequence logits differ")
    bpb = bench.score(torch.from_numpy(logits)[None], torch.tensor(list(data))[None])
    return dict(**identity(machine.store), logits_sha256=hashlib.sha256(logits).hexdigest(),
                bpb=bpb/((len(data)-1)*math.log(2)))


def worker(export, folder, arm, stage, threads):
    cap = limit_process()
    from bench_persistence import bench, identity, sha

    raw = (bench.ROOT / "README.md").read_bytes()
    if sha(raw) != bench.README_SHA:
        raise ValueError("unexpected learning stream")
    with (export / "p3b_eval_slice.bin").open("rb") as f:
        data = f.read(512)
    # W9b's original non-SIMD learner and forced scalar Engine B are independent controls.
    backend, simd = ("scalar", None) if arm == "control" else ("auto", "auto")
    with Standalone(export, folder, backend=backend, simd=simd, threads=threads) as m:
        result = dict(pid=os.getpid(), plan=m.engine.plan, address_space_limit=address_space_limit(), rss_limit=cap,
                      before=probe(m, data))
        if stage == "learn":
            steps = []
            def observe(store):
                steps.append(identity(store))
            losses = m.learn(raw[4096:5121], observe=observe)
            result.update(steps=steps, losses=losses, after=probe(m, data))
            if m.store.update.kernels is not None:
                kernels = m.store.update.kernels
                result.update(update_backend=kernels.backend, native_prefix=kernels.fast_prefix,
                              verified_layouts=len(kernels.verified), fallback_layouts=len(kernels.disabled))
        elif stage == "restart":
            m.rollback()
            result.update(after=probe(m, data))
        result["peak_rss_bytes"] = bench.peak_bytes()
        return result


def assess(arms):
    gates = {}
    for arm, runs in arms.items():
        initial, restart, reopened = (runs[k] for k in ("learn", "restart", "reopen"))
        base, saved = initial["before"], initial["after"]
        gates[arm + "_restart"] = saved == restart["before"]
        gates[arm + "_rollback"] = base == restart["after"] == reopened["before"]
        gates[arm + "_updates"] = (base["step"] == 0 and saved["step"] == 8
                                  and [s["step"] for s in initial["steps"]] == list(range(1, 9))
                                  and len(initial["losses"]) == 8
                                  and initial["steps"][-1]["state_sha256"] == saved["state_sha256"]
                                  and base["logits_sha256"] != saved["logits_sha256"])
    control, auto = arms["control"], arms["simd"]
    gates["stepwise"] = all(control["learn"][k] == auto["learn"][k] for k in ("steps", "losses"))
    gates["isa_exact"] = all(control[stage][k] == auto[stage][k] for stage in control
                             for k in ("before", "after") if k in control[stage])
    gates["dispatch"] = (auto["learn"]["update_backend"] == "avx512" and
                         all(r["plan"]["prefill_backend"] == name for name, rows in
                             (("scalar", control), ("avx512", auto)) for r in rows.values()))
    peak = max(r["peak_rss_bytes"] for runs in arms.values() for r in runs.values())
    gates["rss"] = peak <= 600 * 2**20
    return dict(arms=arms, peak_rss_bytes=peak, gates=gates, passed=all(gates.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("export", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        print(json.dumps(worker(args.export, args.output, *args.worker, args.threads), allow_nan=False))
        return
    with tempfile.TemporaryDirectory() as tmp:
        arms = {}
        for arm in ("control", "simd"):
            arms[arm] = {}
            for stage in ("learn", "restart", "reopen"):
                cmd = [sys.executable, __file__, args.export, Path(tmp)/arm, "--worker", arm, stage,
                       "--threads", str(args.threads)]
                cpu = snapshot()
                arms[arm][stage] = json.loads(subprocess.check_output(cmd))
                arms[arm][stage].update(elapsed(cpu))
                print(arm, stage, arms[arm][stage]["pid"], flush=True)
        result = assess(arms)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["passed"]:
        raise SystemExit("integration loop failed")


if __name__ == "__main__":
    main()
