"""Single-T4 paired experiment from one immutable bivote340 checkpoint."""
from __future__ import annotations

import argparse
import gc
import json
import os
import time

from . import run

import torch


def paired(manifest, checkpoint_dir, tag, steps, device, *, smoke=False):
    """Time exactly steps new training steps, then evaluate each arm separately."""
    from pathlib import Path
    if steps <= 0:
        raise ValueError("steps must be positive")
    meta = json.loads(Path(manifest).read_text())
    shape = run.SMALL if smoke else run.REAL
    if bool(meta.get("fixture")) != smoke:
        raise ValueError("fixture may only run smoke")
    if not smoke:
        from .stage import validate
        validate(meta)
    budget = run.SMOKE_EVAL_TOKENS_PER_DOMAIN if smoke else run.EVAL_TOKENS_PER_DOMAIN
    run.bounded_heldout(manifest, budget)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    results = {}
    expected_batches = None
    expected_start = None
    pointer = Path(checkpoint_dir) / (tag + ".json")
    original_pointer = pointer.read_bytes()
    for folded in (False, True):
        # Each arm gets a fresh copy of the original checkpoint and exact RNG
        # and stream states. No writes to the checkpoint or its journals.
        if pointer.read_bytes() != original_pointer:
            raise RuntimeError("benchmark checkpoint pointer changed")
        saved = run.read_checkpoint(Path(checkpoint_dir), tag)
        if pointer.read_bytes() != original_pointer:
            raise RuntimeError("benchmark checkpoint pointer changed")
        eng = run.Engine(shape, device, rectangular_fold=folded)
        eng.load(saved["model"])
        stream = run.Tumbler(manifest, shape["ctx"], capacity=shape["capacity"], state=saved["stream"])
        stream.verify_files()
        run.restore_rng(saved["rng"][0])
        start = eng.step_n
        if start + steps > run.RECIPE["total_steps"]:
            raise ValueError("requested stop exceeds recipe")
        signature = eng.signature()
        if expected_start is None:
            expected_start = signature
        elif signature != expected_start:
            raise RuntimeError("different checkpoint state between arms")
        del saved
        batches = []
        run.sync()
        t0 = time.monotonic()
        for _ in range(steps):
            batch, _ = run.broadcast_batch(stream, device, shape["ctx"])
            rec = eng.step(batch)
            batches.append(rec["batch_sha256"])
        run.sync()
        elapsed = time.monotonic() - t0
        if expected_batches is None:
            expected_batches = batches
        elif batches != expected_batches:
            raise RuntimeError("batch order mismatch")
        ev = run.evaluate(eng, manifest, budget)
        results["folded" if folded else "current"] = dict(
            start_step=start, end_step=eng.step_n, steps=steps,
            wall_seconds=elapsed, seconds_per_step=elapsed/steps,
            pooled_bpb=ev["pooled_bpb"], domains=ev["domains"],
            batch_sha256=batches, held_tokens_per_domain=budget)
        del eng, stream
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--tag", default="step10")
    ap.add_argument("--steps", type=int, default=30)
    a = ap.parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        ap.error("requires a single T4")
    torch.cuda.set_device(0)
    print(json.dumps(paired(a.manifest, a.checkpoint_dir, a.tag, a.steps, torch.device("cuda", 0)), indent=2))


if __name__ == "__main__":
    main()
