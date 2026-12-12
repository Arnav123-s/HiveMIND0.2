"""One fresh S-W22 process. The runner's imports come from the selected Git tree."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

import w22_gate as gate
from w22_profile import kernel_times, measure


def load_arm(source, revision, candidate):
    def git(*args):
        return subprocess.check_output(["git", "-C", source, *args])

    if (git("rev-parse", "HEAD").decode().strip() != revision
            or candidate == (revision == gate.BASE)):
        raise ValueError("Unexpected trainer checkout")
    exp = source.resolve() / "training/experiments"
    names = ["fp16_matmul", "speed_w1_race", "speed_w3_race", "train"]
    if candidate:
        names.extend(["w22_vote", "w22_kernels"])
    for name in names:
        path = exp / (name + ".py")
        if path.read_bytes() != git("show", f"{revision}:training/experiments/{path.name}"):
            raise ValueError(f"Modified trainer file {path.name}")
    sys.path.insert(0, str(exp))
    import train
    import fp16_matmul
    import speed_w1_race
    import speed_w3_race
    for mod in (train, fp16_matmul, speed_w1_race, speed_w3_race):
        if Path(mod.__file__).resolve().parent != exp:
            raise RuntimeError("Mixed trainer imports")
    return train, fp16_matmul, speed_w1_race, speed_w3_race


def sha(data):
    return hashlib.sha256(data).hexdigest()


def state(tr):
    bits = torch.cat([b.flatten() for b in tr.bits]).cpu().numpy()
    evidence = torch.cat([e.flatten() for e in tr.evid]).cpu().numpy()
    return dict(packed_sha256=sha(np.packbits(bits, bitorder="big")),
                evidence_sha256=sha(evidence), flips=tr.flips,
                governor_sha256=sha(tr.eta_mult.cpu().numpy()),
                rng_sha256=sha(tr.rng.get_state().cpu().numpy()))


def data(ch, path, rec):
    stream = np.memmap(path, mode="r", dtype=np.uint8)
    end = gate.CORPUS_BYTES - gate.HELD_BYTES
    if len(stream) != gate.CORPUS_BYTES or gate.TRAIN_TARGETS + 1 > end:
        raise ValueError("Wrong stream length or overlapping train and held sets")
    tail = stream[end:]
    rec.update(corpus_sha256=sha(stream), train_prefix_sha256=sha(stream[:gate.TRAIN_TARGETS + 1]),
               held_sha256=sha(tail[:gate.HELD_BLOCKS * (gate.CTX + 1)]))
    if (rec["corpus_sha256"], rec["train_prefix_sha256"], rec["held_sha256"]) != (
            gate.CORPUS_SHA, gate.TRAIN_SHA, gate.HELD_SHA):
        raise ValueError("Wrong W3 FineWeb-Edu bytes")
    return ch.SequentialBatches(stream, end, gate.BATCH, gate.CTX), tail


def trial(args, rec, ch, fp16, w1, w3):
    cpu, reference = args.mode == "cpu", args.mode == "reference"
    candidate = args.arm == gate.ARMS[1]
    if (args.mode != "race" and args.seed != 0) or (candidate and args.mode in ("reference", "profile")):
        raise ValueError("Invalid diagnostic plan")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    if cpu:
        # CPU parity only. Emulate both arms' half operands with FP32 GEMMs.
        if candidate and os.environ.get("TRITON_INTERPRET") != "1":
            raise RuntimeError("Set TRITON_INTERPRET=1 for CPU comparison")
        fp16.enable_fp16_matmul = lambda dev: None
        fp16.mm_fp32 = lambda a, b: a.float() @ b.float()
        rec["runtime"] = dict(torch=str(torch.__version__), device="cpu")
    else:
        import triton
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8" or os.getenv("TRITON_INTERPRET") == "1":
            raise RuntimeError("Require deterministic cuBLAS and native GPU kernels")
        rec["runtime"] = dict(w3.runtime_info(), triton=triton.__version__, cublas=":4096:8",
                              deterministic=torch.are_deterministic_algorithms_enabled(),
                              cudnn_deterministic=torch.backends.cudnn.deterministic,
                              matmul_precision=torch.get_float32_matmul_precision())
        if not reference:
            rec["fp16_probe"] = w3.verify_fp32_accumulation()

    device = "cpu" if cpu else "cuda"
    layers, width, batch, ctx = (1, 16, 2, 8) if cpu else (12, 768, gate.BATCH, gate.CTX)
    ch.CTX, ch.VOCAB = ctx, 256
    torch.manual_seed(args.seed)
    if not cpu:
        torch.cuda.manual_seed_all(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    model = ch.Tiny(layers=layers, dim=width, rotary=True).to(device)
    options = {"t4_v2": True} if candidate else {}
    tr = ch.BiVote(model, lr=1e-3, gamma=.98, tau=64, device_stats=True,
                   tensor_cores=not reference, **options)
    rec.update(params=sum(p.numel() for p in model.parameters()),
               initial_state_sha256=w3.initial_sha(tr), loss_scale=1. if reference else fp16.LOSS_SCALE)
    if not cpu and (rec["params"] != 85_169_664 or sum(b.numel() for b in tr.bits) != 84_934_656):
        raise RuntimeError("Wrong S-W3 geometry")

    def step(x, i):
        done = i / (gate.STEPS if args.mode == "profile" else rec["planned_steps"])
        ch.EASE[0] = min(1., done / .5)
        rec["attempted_steps"] = i + 1
        x = x.to(device, non_blocking=True)
        loss, _, tr.margin_scale = ch.chunked_margin_gated_loss(
            model, x[:, :-1], x[:, 1:], device_stats=True)
        tr.step(loss, done)
        rec["completed_updates"] = tr.step_n
        return loss.detach()

    if args.mode == "race":
        batches, tail = data(ch, args.data, rec)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            for i in range(gate.STEPS):
                step(batches.next(), i)
                if (i + 1) % 100 == 0:
                    print(args.arm, args.seed, i + 1, flush=True)
        finally:
            torch.cuda.synchronize()
            rec["train_wall_s"] = time.perf_counter() - start
            rec["peak_train_allocated_bytes"] = torch.cuda.max_memory_allocated()
            rec["peak_train_reserved_bytes"] = torch.cuda.max_memory_reserved()
        if batches.pos != gate.TRAIN_TARGETS or batches.passes:
            raise RuntimeError("Incomplete or wrapped stream")
        rec.update(ms_per_step=1e3 * rec["train_wall_s"] / gate.STEPS,
                   train_targets=batches.pos, held_targets=gate.HELD_BLOCKS * ctx,
                   held_bpb=w3.evaluate(model, tail))
    elif args.mode == "profile":
        batches, _ = data(ch, args.data, rec)
        for i in range(5):
            step(batches.next(), i)
        rec["warmup"] = 5
        rec["profile"] = [measure(ch, fp16, tr, lambda: step(batches.next(), i))
                          for i in range(5, 8)]
        rec["kernels"] = kernel_times(lambda: step(batches.next(), 8))
    else:
        raw = np.random.RandomState(12345).randint(0, 256, (200, batch, ctx + 1), dtype=np.uint8)
        rec["fixture"] = sha(raw)
        if not cpu and rec["fixture"] != w1.FIXTURE:
            raise ValueError("Invalid P1 fixture")
        batches = [torch.from_numpy(b).long().to(device) for b in raw]
        rec["checkpoints"] = [state(tr)]
        for i, x in enumerate(batches):
            loss = step(x, i).item()
            if not math.isfinite(loss):
                raise fp16.NonFiniteStep({"loss": {"nan": math.isnan(loss), "inf": math.isinf(loss)}})
            rec["checkpoints"].append(dict(state(tr), loss=loss))
        rec["final"] = rec["checkpoints"][-1]
        if reference and rec["final"]["packed_sha256"] != w1.TARGET:
            raise RuntimeError("FP32 reference SHA mismatch")
    rec["flips"] = tr.flips
    if candidate:
        audit = tr.precision_audit
        rec.update(fused_casts=audit.casts, fused_votes=audit.votes)
        if (audit.votes != layers * 4 * tr.step_n or audit.casts != 12 * audit.votes
                or audit.pending or audit.poisoned):
            raise RuntimeError("Incomplete W22 dispatch or audit")
    if tr.step_n != rec["planned_steps"]:
        raise RuntimeError("Incomplete updates")
    rec["status"] = "DONE"


def run(args):
    ch, fp16, w1, w3 = load_arm(args.source, args.revision, args.arm == gate.ARMS[1])
    n = {"race": gate.STEPS, "profile": 9}.get(args.mode, 200)
    rec = dict(mode=args.mode, arm=args.arm, trainer_commit=args.revision, seed=args.seed,
               status="ERROR", planned_steps=n, attempted_steps=0, completed_updates=0,
               nan_events=0, overflow_events=0, events=[])
    try:
        trial(args, rec, ch, fp16, w1, w3)
    except fp16.NonFiniteStep as exc:
        rec["status"] = "NONFINITE"
        rec["nan_events"] = int(any(e["nan"] for e in exc.events.values()))
        rec["overflow_events"] = int(any(e["inf"] for e in exc.events.values()))
        rec["events"].append(dict(step=rec["attempted_steps"], stages=exc.events))
    except Exception:
        rec["error"] = traceback.format_exc()
    w3.atomic_json(args.out, rec)
    print(json.dumps({k: v for k, v in rec.items() if k != "checkpoints"}, allow_nan=False))
    return rec["status"] == "DONE"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["profile", "reference", "parity", "race", "cpu"])
    ap.add_argument("--arm", required=True, choices=gate.ARMS)
    ap.add_argument("--seed", type=int, default=0, choices=gate.SEEDS)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--data", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    sys.exit(0 if run(ap.parse_args()) else 1)
