"""Colab batching around the same locked workers. No interim quality verdicts."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
from sources import sha


def resume(out, ctx, max_blocks=0):
    import decision as d
    d.check(max_blocks >= 0, "negative block count")
    lock, inputs = run.validate_locks(out, ctx)
    wall = cpu = 0.
    plan = {"inputs": inputs, "lock": lock, "driver": sha(Path(__file__).read_bytes())}
    path = out / "screen-plan.json"
    if path.exists():
        d.check(json.loads(path.read_text()) == plan, "plan, driver or receipts changed")
    else:
        with path.open("x") as f:
            json.dump(plan, f, sort_keys=True)
    d.check(not (out/"screen.json").exists(), "SCREEN already decided")
    # Each block starts on even index, so run.pairs preserves global arm order.
    # A process interruption loses only the unfinished block. Reject gaps.
    previous = sha(run.encoded(plan))
    arms = []
    committed = sorted(out.glob("block-*.json"))
    cores = sorted(os.sched_getaffinity(0))[:2]
    added = 0
    start, cpu_start = time.perf_counter(), run.cpu_seconds()
    for i in range(0, lock["n"], 2):
        seeds = lock["seeds"][i:i+2]
        path = out/f"block-{i//2:05}.json"
        if i//2 < len(committed):
            d.check(committed[i//2] == path, "noncontiguous SCREEN receipts")
            record, digest = run.read(path, "BLOCK", ctx)
            d.check(record["previous"] == previous, "broken checkpoint chain")
            rows = record["arms"]
        else:
            if max_blocks and added >= max_blocks:
                print(f"Saved {i}/{lock['n']} pairs. Resume the same plan to continue.")
                return
            # Charge interrupted attempts at their full reservation. No seed
            # substitutions or free retries after a notebook disconnect.
            pending = path.with_suffix(".pending")
            lost_wall = lost_cpu = 0
            if pending.exists():
                prior, _ = run.read(pending, "RESERVE", ctx)
                d.check(prior["previous"] == previous, "changed reservation")
                lost_wall, lost_cpu = prior["wall_s"], prior["aggregate_cpu_s"]
            reserve = len(seeds)*2*d.WORKER_TIMEOUT_S
            deadline = start + lock["wall_limit_s"] - wall - lost_wall
            d.check(cpu + lost_cpu + reserve <= lock["cpu_limit_s"] and
                    deadline > time.perf_counter(), "SCREEN budget exhausted")
            run.write(pending, dict(context=ctx, mode="RESERVE", status="PASS", previous=previous,
                                    wall_s=lost_wall+reserve//min(len(cores), len(seeds)),
                                    aggregate_cpu_s=lost_cpu+reserve))
            rows = run.pairs(seeds, False, cores[:len(seeds)], deadline=deadline)
            d.paired(rows, seeds, False)
            run.check_panels(rows, inputs)
            record = dict(context=ctx, mode="BLOCK", status="PASS", previous=previous, arms=rows,
                          wall_s=lost_wall+time.perf_counter()-start,
                          aggregate_cpu_s=lost_cpu+run.cpu_seconds()-cpu_start)
            run.write(path, record)
            digest = record["sha256"]
            added += 1
            start, cpu_start = time.perf_counter(), run.cpu_seconds()
        wall += record["wall_s"]
        cpu += record["aggregate_cpu_s"]
        d.check(wall <= lock["wall_limit_s"] and cpu <= lock["cpu_limit_s"], "SCREEN budget")
        previous = digest
        arms.extend(rows)
    d.check(len(committed) <= (lock["n"]+1)//2, "extra blocks")
    run.check_panels(arms, inputs)
    result = d.screen(arms, lock)
    run.write(out/"screen.json", dict(mode="SCREEN", context=ctx, status="PASS",
                                      **plan, last_block=previous, arms=arms, result=result,
                                      wall_s=wall, aggregate_cpu_s=cpu))
    print(result["verdict"])


if __name__ == "__main__":
    run.cpu_only()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=0, help="0 for the whole remaining plan")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="k15-session-") as tmp:
        resume(args.out, run.context(Path(tmp)), args.blocks)
