"""S-W6: exact 200-step state comparison; isolated T4 timing workers.

CPU correctness (12 blocks, 48 matrices, small width):
    CUBLAS_WORKSPACE_CONFIG=:4096:8 python training/experiments/check_fast_ns3_parity.py
Full-width CUDA correctness (if available):
    CUBLAS_WORKSPACE_CONFIG=:4096:8 python training/experiments/check_fast_ns3_parity.py \
        --device cuda --dim 768 --ctx 512 --batch 12 --hash-every 200

Timing mode is used by the separate, unrun Colab race notebook.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import time
import types

import numpy as np
import torch

BASE = "cb3909eaee8dd3aee69f972aab0ebeba32c65287"
REPO = Path(__file__).resolve().parents[2]
TRAINER = "training/experiments/train.py"
# The existing S-W1 SHA worker accepts these exact deterministic cuBLAS configs.
CUBLAS_CONFIGS = (":4096:8", ":16:8")
LAYERS, PARITY_STEPS, FIXTURE_SEED = 12, 200, 12345
RACE_STEPS, WARMUP_STEPS = 100, 5


def resolve(revision):
    return subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "--verify", f"{revision}^{{commit}}"], text=True
    ).strip()


def load_trainer(revision):
    """Load the actual committed source, not a monkeypatch or a working-tree approximation."""
    source = subprocess.check_output(
        ["git", "-C", str(REPO), "show", f"{revision}:{TRAINER}"])
    module = types.ModuleType("w6_trainer_" + revision[:12])
    module.__file__ = f"{revision}:{TRAINER}"
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module, hashlib.sha256(source).hexdigest()


def deterministic_flags():
    """Require cuBLAS's setting at process launch, then verify the effective torch flags."""
    config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if config not in CUBLAS_CONFIGS:
        raise RuntimeError("Launch parity with CUBLAS_WORKSPACE_CONFIG=:4096:8 "
                           "(or the S-W1 permitted :16:8); got " + repr(config))
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    flags = dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                 deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                 cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                 cudnn_deterministic=torch.backends.cudnn.deterministic,
                 cudnn_benchmark=torch.backends.cudnn.benchmark,
                 fp32_matmul_precision=torch.get_float32_matmul_precision())
    if (not flags["deterministic_algorithms"] or flags["deterministic_warn_only"]
            or flags["cublas_workspace_config"] not in CUBLAS_CONFIGS
            or not flags["cudnn_deterministic"] or flags["cudnn_benchmark"]
            or flags["fp32_matmul_precision"] != "highest"):
        raise RuntimeError(f"Determinism preflight failed: {flags}")
    print("DETERMINISM CONFIRMED", json.dumps(flags, sort_keys=True), flush=True)
    return flags


def _frame(digest, payload):
    digest.update(struct.pack(">Q", len(payload)))
    digest.update(payload)


def _hash_value(digest, value):
    """Canonical typed, length-framed state digest; hash tensor bytes, not pickle IDs."""
    if isinstance(value, torch.Tensor):
        digest.update(b"T")
        _frame(digest, str(value.dtype).encode())
        _frame(digest, json.dumps(list(value.shape)).encode())
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        _frame(digest, raw.numpy().tobytes())
    elif isinstance(value, dict):
        digest.update(b"D")
        digest.update(struct.pack(">Q", len(value)))
        for key in sorted(value, key=lambda k: (type(k).__name__, str(k))):
            _hash_value(digest, key)
            _hash_value(digest, value[key])
    elif isinstance(value, (list, tuple)):
        digest.update(b"L" if isinstance(value, list) else b"U")
        digest.update(struct.pack(">Q", len(value)))
        for item in value:
            _hash_value(digest, item)
    elif value is None or isinstance(value, (bool, int, float, str)):
        digest.update(b"S")
        _frame(digest, json.dumps(value, allow_nan=False).encode())
    else:
        raise TypeError(f"Unexpected trainer-state type: {type(value)}")


def state_sha256(trainer, device):
    """All learned / optimizer / stochastic state, including installed weights.

    Also include live gradients, row-scale anchors, governors, flip and step
    counts, anneal parameters, margin compensation, and global torch RNG state.
    Exclude the execution selector and derived immutable group-index cache:
    different implementations of the same algorithm must hash the same state.
    """
    state = dict(
        model=trainer.model.state_dict(),
        model_gradients={name: p.grad for name, p in trainer.model.named_parameters()},
        bits=trainer.bits, evidence=trainer.evid,
        alpha=trainer.alpha, beta=trainer.beta, alpha_0=trainer.alpha_0,
        alpha_gradients=[p.grad for p in trainer.alpha],
        beta_gradients=[p.grad for p in trainer.beta],
        adamw=trainer.opt.state_dict(), eta_mult=trainer.eta_mult,
        flips=trainer.flips, step_n=trainer.step_n,
        gamma=trainer.gamma, tau=trainer.tau, eta0=trainer.eta0,
        eta_min=trainer.eta_min, total_steps=trainer.total,
        margin_scale=trainer.margin_scale,
        vote_rng=trainer.rng.get_state(), torch_cpu_rng=torch.get_rng_state(),
        torch_cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )
    digest = hashlib.sha256()
    _hash_value(digest, state)
    return digest.hexdigest()


def fixture(steps, batch, ctx):
    # Same seed and byte distribution as the S-W1 exact fixture. The small CPU
    # geometry uses fewer bytes; the full 12x512 geometry uses the original shape.
    raw = np.random.RandomState(FIXTURE_SEED).randint(
        0, 256, (steps, batch, ctx + 1), dtype=np.uint8)
    return [torch.from_numpy(row).long() for row in raw], hashlib.sha256(raw.tobytes()).hexdigest()


def build_trainer(ch, args, device, fast_ns3):
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    ch.VOCAB, ch.CTX = 256, args.ctx
    model = ch.Tiny(layers=LAYERS, dim=args.dim, rotary=True).to(device)
    # The control really takes the original defaults. Only the candidate-on
    # arm passes a fast flag. No autocast or other speed switch in either arm.
    trainer = ch.BiVote(model, **({"fast_ns3": True} if fast_ns3 else {}))
    if trainer.fast_ns3 != fast_ns3 or trainer.fast_sync:
        raise RuntimeError("Wrong speed-flag configuration")
    shapes = Counter(tuple(layer.weight.shape) for layer in trainer.layers)
    d = args.dim
    if shapes != {(3*d, d): 12, (d, d): 12, (4*d, d): 12, (d, 4*d): 12}:
        raise RuntimeError(f"Wrong 48-matrix geometry: {shapes}")
    return trainer, [{"shape": list(shape), "count": count} for shape, count in shapes.items()]


def training_step(ch, trainer, batch, device, done, margin_gate):
    # The same whole step as run_binary_chassis.py, apart from using a fixed
    # progress fraction in place of the runner's wall-clock fraction.
    ch.EASE[0] = min(1.0, done / 0.5)
    x = batch.to(device)
    if margin_gate:
        loss, _, trainer.margin_scale = ch.chunked_margin_gated_loss(
            trainer.model, x[:, :-1], x[:, 1:])
    else:
        loss = ch.chunked_ce_loss(trainer.model, x[:, :-1], x[:, 1:])
    trainer.step(loss, done)
    return loss.detach()


def arm_parity(args, device, revision, name, batches, fast_ns3):
    ch, source_sha = load_trainer(revision)
    trainer, groups = build_trainer(ch, args, device, fast_ns3)
    hashes = {"0": state_sha256(trainer, device)}
    for i, batch in enumerate(batches):
        loss = training_step(ch, trainer, batch, device, i / PARITY_STEPS, args.margin_gate)
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"{name}: non-finite loss at step {i+1}")
        if (i + 1) % args.hash_every == 0 or i + 1 == PARITY_STEPS:
            hashes[str(i+1)] = state_sha256(trainer, device)
    if trainer.step_n != PARITY_STEPS:
        raise RuntimeError(f"{name}: incomplete step count {trainer.step_n}")
    # Confirm the opted-in arm actually used four equal-shape groups and the
    # default-off arm did not build a group plan.
    if fast_ns3 and tuple(map(len, trainer._ns3_groups)) != (12, 12, 12, 12):
        raise RuntimeError("fast_ns3 did not use four 12-matrix groups")
    if not fast_ns3 and hasattr(trainer, "_ns3_groups"):
        raise RuntimeError("Default-off trainer entered the grouped path")
    record = dict(revision=revision, source_sha256=source_sha, fast_ns3=fast_ns3,
                  steps=trainer.step_n, groups=groups, flips=trainer.flips,
                  initial_sha256=hashes["0"], final_sha256=hashes[str(PARITY_STEPS)],
                  checkpoint_sha256=hashes)
    print(name, "initial", record["initial_sha256"], "final", record["final_sha256"],
          "flips", trainer.flips, flush=True)
    return record


def parity(args, candidate, device):
    flags = deterministic_flags()  # Before fixture, module loading, model init or training.
    batches, data_sha = fixture(PARITY_STEPS, args.batch, args.ctx)
    base = arm_parity(args, device, BASE, "baseline", batches, False)
    off = arm_parity(args, device, candidate, "candidate_off", batches, False)
    on = arm_parity(args, device, candidate, "fast_ns3", batches, True)
    def compare(record):
        mismatches = [int(step) for step, sha in base["checkpoint_sha256"].items()
                      if record["checkpoint_sha256"].get(step) != sha]
        return dict(status="PASS" if not mismatches else "FAIL",
                    first_mismatch_step=mismatches[0] if mismatches else None,
                    mismatching_checkpoints=mismatches)
    default_check, fast_check = compare(off), compare(on)
    return dict(status="PASS" if default_check["status"] == fast_check["status"] == "PASS" else "FAIL",
                mode="parity", deterministic=flags, torch=str(torch.__version__),
                cuda=torch.version.cuda, device=str(device), threads=torch.get_num_threads(),
                layers=LAYERS, dim=args.dim, ctx=args.ctx, batch=args.batch,
                seed=args.seed, fixture_seed=FIXTURE_SEED, fixture_sha256=data_sha,
                margin_gate=args.margin_gate, steps=PARITY_STEPS, hash_every=args.hash_every,
                baseline=base, candidate_off=off, fast_ns3=on,
                default_off_parity=default_check, fast_ns3_parity=fast_check)


def timing(args, candidate, device):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Timing requires a CUDA T4, not CPU")
    gpu = torch.cuda.get_device_name(device)
    capability = torch.cuda.get_device_capability(device)
    if "T4" not in gpu or capability != (7, 5):
        raise RuntimeError(f"Timing requires a T4 (sm75), assigned {gpu} {capability}")
    if (args.dim, args.ctx, args.batch) != (768, 512, 12):
        raise RuntimeError("T4 race requires full 12-block, width-768, ctx-512, batch-12 geometry")
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    revision = BASE if args.arm == "baseline" else candidate
    ch, source_sha = load_trainer(revision)
    trainer, groups = build_trainer(ch, args, device, args.arm == "fast_ns3")
    initial_sha = state_sha256(trainer, device)
    total = WARMUP_STEPS + RACE_STEPS
    batches, data_sha = fixture(total, args.batch, args.ctx)
    for i, batch in enumerate(batches[:WARMUP_STEPS]):
        training_step(ch, trainer, batch, device, i / total, args.margin_gate)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for i, batch in enumerate(batches[WARMUP_STEPS:], WARMUP_STEPS):
        loss = training_step(ch, trainer, batch, device, i / total, args.margin_gate)
    torch.cuda.synchronize(device)  # Drain the last step before stopping the wall clock.
    elapsed = time.perf_counter() - start
    if trainer.step_n != total or not math.isfinite(loss.item()):
        raise RuntimeError("Incomplete or non-finite timing run")
    if args.arm == "fast_ns3" and tuple(map(len, trainer._ns3_groups)) != (12, 12, 12, 12):
        raise RuntimeError("Timing did not exercise all four groups")
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"], text=True)
    gpu_uuid, driver = (value.strip() for value in smi.splitlines()[0].split(","))
    return dict(status="DONE", mode="timing", arm=args.arm, revision=revision,
                source_sha256=source_sha, gpu=gpu, gpu_uuid=gpu_uuid, driver=driver,
                capability=list(capability), torch=str(torch.__version__), cuda=torch.version.cuda,
                deterministic=torch.are_deterministic_algorithms_enabled(),
                fp32_matmul_precision=torch.get_float32_matmul_precision(),
                layers=LAYERS, dim=args.dim, ctx=args.ctx, batch=args.batch, groups=groups,
                seed=args.seed, fixture_seed=FIXTURE_SEED, fixture_sha256=data_sha,
                initial_state_sha256=initial_sha, margin_gate=args.margin_gate,
                warmup_steps=WARMUP_STEPS, steps=RACE_STEPS,
                elapsed_s=elapsed, ms_per_step=1000 * elapsed / RACE_STEPS,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("parity", "timing"), default="parity")
    parser.add_argument("--candidate", default="HEAD", help="Committed revision of this branch")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--ctx", type=int, default=32)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--margin-gate", action="store_true", help="Identically enable the existing gate in both arms")
    parser.add_argument("--hash-every", type=int, default=1,
                        help="Parity checkpoint interval (initial and step 200 always hashed)")
    parser.add_argument("--arm", choices=("baseline", "fast_ns3"), help="Timing worker arm")
    parser.add_argument("--out", type=Path, help="Write the complete JSON receipt")
    args = parser.parse_args()
    if min(args.dim, args.ctx, args.batch, args.hash_every) < 1:
        parser.error("geometry and hash interval must be positive")
    if (args.mode == "timing") != (args.arm is not None):
        parser.error("--arm is required only for timing workers")
    # Fixed CPU threading removes a separate source of numerical variation.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    if resolve(BASE) != BASE:
        raise RuntimeError("Pinned baseline does not resolve")
    candidate = resolve(args.candidate)
    subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor", BASE, candidate], check=True)
    record = parity(args, candidate, device) if args.mode == "parity" else timing(args, candidate, device)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    if args.mode == "parity":
        print("PARITY", record["status"], "fast_ns3", record["fast_ns3_parity"]["status"],
              "default_off", record["default_off_parity"]["status"],
              "first_fast_mismatch_step", record["fast_ns3_parity"]["first_mismatch_step"], flush=True)
    else:
        print(json.dumps(record, allow_nan=False), flush=True)
    return 0 if record["status"] in ("PASS", "DONE") else 1


if __name__ == "__main__":
    raise SystemExit(main())
