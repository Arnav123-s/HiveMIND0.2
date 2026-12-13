"""One fresh S-W26 diagnostic or trial. Only the selected checkout supplies training code."""
import argparse
from contextlib import nullcontext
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

import w22_worker as protocol
import w26_gate as gate
from w22_profile import kernel_times, measure


def load(args):
    candidate = args.arm == gate.ARMS[1]
    if candidate == (args.revision == gate.BASE):
        raise ValueError("Unexpected arm or control revision")
    if args.mode != "race" and args.seed != 0:
        raise ValueError("Diagnostics require seed 0")
    if candidate and args.mode == "reference":
        raise ValueError("FP32 reference runs on the champion tree")
    # Both arms use the W22 modules. Its loader checks HEAD and every file
    # against git show, prepends that checkout, and verifies import origins.
    modules = protocol.load_arm(args.source, args.revision, candidate=True)
    if candidate:
        for name in ("w26_kernels", "w26_rotary"):
            rel = f"training/experiments/{name}.py"
            expected = subprocess.check_output(["git", "-C", args.source, "show", f"{args.revision}:{rel}"])
            if (args.source / rel).read_bytes() != expected:
                raise ValueError(f"Modified {rel}")
    return modules


def trial(args, rec, ch, fp16, w1, w3):
    cpu = args.mode == "cpu"
    reference = args.mode == "reference"
    candidate = args.arm == gate.ARMS[1]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    if cpu:
        if os.getenv("TRITON_INTERPRET") != "1":
            raise RuntimeError("Run CPU parity with TRITON_INTERPRET=1")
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
    options = {"t4_v3": True} if candidate else {"t4_v2": not reference}
    tr = ch.BiVote(model, lr=1e-3, gamma=.98, tau=64, device_stats=True,
                   tensor_cores=not reference, **options)
    buffers = nullcontext
    if candidate:
        from w26_kernels import training_buffers
        buffers = training_buffers
    rec.update(params=sum(p.numel() for p in model.parameters()),
               initial_state_sha256=w3.initial_sha(tr), loss_scale=1. if reference else fp16.LOSS_SCALE,
               v3_enabled=getattr(tr, "t4_v3", False))
    if rec["v3_enabled"] != candidate or tr.t4_v2 == reference:
        raise RuntimeError("Wrong trainer path")
    if not cpu and (rec["params"] != 85_169_664 or sum(b.numel() for b in tr.bits) != 84_934_656):
        raise RuntimeError("Wrong geometry")

    def step(x, i):
        done = i / (gate.STEPS if args.mode == "profile" else rec["planned_steps"])
        ch.EASE[0] = min(1., done / .5)
        rec["attempted_steps"] = i + 1
        x = x.to(device, non_blocking=True)
        with buffers(tr):
            if i == 0:
                rec["fill_uninitialized_memory"] = torch.utils.deterministic.fill_uninitialized_memory
            loss, _, tr.margin_scale = ch.chunked_margin_gated_loss(
                model, x[:, :-1], x[:, 1:], device_stats=True)
            tr.step(loss, done)
        rec["completed_updates"] = tr.step_n
        return loss.detach()

    if args.mode == "race":
        batches, tail = protocol.data(ch, args.data, rec)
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
        # Outside the timed and memory windows, retain final evidence for all seeds.
        rec["final"] = protocol.state(tr)
    elif args.mode == "profile":
        batches, _ = protocol.data(ch, args.data, rec)
        for i in range(5):
            step(batches.next(), i)
        rec["warmup"] = 5
        ns = "scale_grad_and_vote_direction" if candidate else "ns3"
        extra = [(tr.precision_audit, ns, "NS3 + scale" if candidate else "NS3"),
                 (tr.precision_audit, "cast", "checked casts"),
                 (tr.precision_audit, "mix", "polynomial mix"),
                 (tr, "_vote", "BiVote kernel"),
                 (ch.F, "scaled_dot_product_attention", "attention forward")]
        if candidate:
            import w26_rotary
            extra.append((w26_rotary, "_launch", "rotary forward + backward"))
        else:
            extra.append((ch, "apply_rotary", "rotary forward"))
        rec["profile"] = [measure(ch, fp16, tr, lambda: step(batches.next(), i), extra_spans=extra)
                          for i in range(5, 8)]
        rec["kernels"] = kernel_times(lambda: step(batches.next(), 8))
    else:
        raw = np.random.RandomState(12345).randint(0, 256, (200, batch, ctx + 1), dtype=np.uint8)
        rec["fixture"] = protocol.sha(raw)
        if not cpu and rec["fixture"] != w1.FIXTURE:
            raise ValueError("Invalid parity fixture")
        batches = [torch.from_numpy(b).long().to(device) for b in raw]
        rec["checkpoints"] = [protocol.state(tr)]
        for i, x in enumerate(batches):
            loss = step(x, i).item()
            if not math.isfinite(loss):
                raise fp16.NonFiniteStep({"loss": {"nan": math.isnan(loss), "inf": math.isinf(loss)}})
            rec["checkpoints"].append(dict(protocol.state(tr), loss=loss))
        rec["final"] = rec["checkpoints"][-1]
        if reference and rec["final"]["packed_sha256"] != w1.TARGET:
            raise RuntimeError("FP32 reference SHA mismatch")

    rec["flips"] = tr.flips
    if not reference:
        audit = tr.precision_audit
        rec.update(fused_casts=audit.casts, fused_votes=audit.votes)
        if (audit.votes != layers * 4 * tr.step_n or audit.casts != 12 * audit.votes
                or audit.pending or audit.poisoned):
            raise RuntimeError("Incomplete fused dispatch or audit")
        if candidate:
            rec["prepared"] = audit.prepared
            if audit.prepared != audit.votes or audit.norms:
                raise RuntimeError("Incomplete NS-3 preparation")
    if (tr.step_n != rec["planned_steps"] or rec["fill_uninitialized_memory"] == candidate
            or not torch.utils.deterministic.fill_uninitialized_memory
            or not torch.are_deterministic_algorithms_enabled()):
        raise RuntimeError("Unexpected update count or determinism policy")
    rec["status"] = "DONE"


def run(args):
    ch, fp16, w1, w3 = load(args)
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
    print(json.dumps({k: v for k, v in rec.items() if k not in ("checkpoints", "profile", "kernels")},
                     allow_nan=False))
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
