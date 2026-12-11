"""Colab batching around the same locked workers. No interim quality verdicts."""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run
from sources import sha


def resume(out, ctx, max_blocks=0):
    import decision as d
    d.check(max_blocks >= 0, "negative block count")
    lock, inputs = run.validate_locks(out, ctx)
    calibration, _ = run.read(out/"calibration.json", "CALIBRATE", ctx)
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
            rows = run.pairs(seeds, False, cores[:len(seeds)])
            d.paired(rows, seeds, False)
            d.check(all(rows[0][k] == calibration["arms"][0][k] for k in ("held", "panels")),
                    "new evaluation panels")
            record = dict(context=ctx, mode="BLOCK", status="PASS", previous=previous, arms=rows)
            run.write(path, record)
            digest = record["sha256"]
            added += 1
        previous = digest
        arms.extend(rows)
    d.check(len(committed) <= (lock["n"]+1)//2, "extra blocks")
    d.check(all(arms[0][k] == calibration["arms"][0][k] for k in ("held", "panels")),
            "new evaluation panels")
    result = d.screen(arms, lock)
    run.write(out/"screen.json", dict(mode="SCREEN", context=ctx, status="PASS",
                                      **plan, last_block=previous, arms=arms, result=result))
    print(result["verdict"])


if __name__ == "__main__":
    run.cpu_only()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks", type=int, default=0, help="0 for the whole remaining plan")
    args = parser.parse_args()
    with TemporaryDirectory(prefix="k15-session-") as tmp:
        resume(args.out, run.context(Path(tmp)), args.blocks)
