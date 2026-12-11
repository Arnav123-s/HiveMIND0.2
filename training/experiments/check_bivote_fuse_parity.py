"""S-W7: exact 200-update BiVote parity and isolated T4 timing worker.

CPU gate:
    CUBLAS_WORKSPACE_CONFIG=:4096:8 python training/experiments/check_bivote_fuse_parity.py
CUDA gate (same four logical-state comparisons, optional full width):
    CUBLAS_WORKSPACE_CONFIG=:4096:8 python training/experiments/check_bivote_fuse_parity.py \
        --device cuda --dim 768 --ctx 512 --batch 12 --hash-every 200

The paired timing mode is for the separate Colab notebook, not the parity gate.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import types

import numpy as np
import torch

BASE = "cb3909eaee8dd3aee69f972aab0ebeba32c65287"
REPO = Path(__file__).resolve().parents[2]
TRAINER_DIR = "training/experiments"
FUSED_SOURCES = ("bivote_fuse.py", "bivote_fuse_cpu.c", "bivote_fuse_triton.py")
# The existing S-W1 deterministic SHA worker accepts these two values.
CUBLAS_CONFIGS = (":4096:8", ":16:8")
LAYERS, STEPS, FIXTURE_SEED = 12, 200, 12345
RACE_STEPS, WARMUP = 100, 5
FIELDS = ("evidence_sha256", "packed_bits_sha256", "flip_total", "rng_sha256")


def git(*args):
    return subprocess.check_output(["git", "-C", str(REPO), *args])


def resolve(revision):
    return git("rev-parse", "--verify", revision + "^{commit}").decode().strip()


@contextmanager
def load_trainer(revision, candidate):
    """Isolate the actual Git objects (including the native/JIT sources).

    No candidate code is loaded through the baseline's import path. The
    temporary package stays alive through the run, so relative imports and
    lazy native compilation use bytes from the specified commit only.
    """
    files = ("train.py", *FUSED_SOURCES) if candidate else ("train.py",)
    name = "w7_" + revision[:12]
    with tempfile.TemporaryDirectory(prefix="hive-w7-source-") as folder:
        path = Path(folder)
        hashes = {}
        for filename in files:
            source = git("show", f"{revision}:{TRAINER_DIR}/{filename}")
            (path / filename).write_bytes(source)
            hashes[filename] = hashlib.sha256(source).hexdigest()
        package = types.ModuleType(name)
        package.__path__ = [folder]
        package.__package__ = name
        sys.modules[name] = package
        try:
            module = importlib.import_module(name + ".train")
            yield module, hashes
        finally:
            for key in list(sys.modules):
                if key == name or key.startswith(name + "."):
                    sys.modules.pop(key)


def deterministic_flags():
    config = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if config not in CUBLAS_CONFIGS:
        raise RuntimeError("Before starting parity, launch with CUBLAS_WORKSPACE_CONFIG=:4096:8 "
                           "(or the S-W1 permitted :16:8); got " + repr(config))
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    result = dict(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                  cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                  cudnn_deterministic=torch.backends.cudnn.deterministic,
                  cudnn_benchmark=torch.backends.cudnn.benchmark,
                  fp32_matmul_precision=torch.get_float32_matmul_precision())
    if (not result["deterministic_algorithms"] or result["deterministic_warn_only"]
            or result["cublas_workspace_config"] not in CUBLAS_CONFIGS
            or not result["cudnn_deterministic"] or result["cudnn_benchmark"]
            or result["fp32_matmul_precision"] != "highest"):
        raise RuntimeError(f"Determinism preflight failed: {result}")
    print("DETERMINISM CONFIRMED", json.dumps(result, sort_keys=True), flush=True)
    return result


def sha(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def logical_state(trainer):
    evidence = np.concatenate([e.detach().cpu().contiguous().numpy().reshape(-1)
                               for e in trainer.evid])
    bits = np.concatenate([b.detach().cpu().contiguous().numpy().reshape(-1)
                           for b in trainer.bits])
    if evidence.dtype != np.int8 or bits.dtype != np.uint8 or np.any(bits > 1):
        raise RuntimeError("Trainer returned an invalid binary state")
    # Canonical packed stream used by the existing S-W1 exact-bit receipt:
    # concatenate logical bits in layer / row-major order, then pack MSB-first.
    packed = np.packbits(bits, bitorder="big")
    rng = trainer.rng.get_state().cpu().numpy().copy()
    return dict(evidence=evidence, packed_bits=packed, flips=trainer.flips, rng=rng,
                logical_bits=bits.size)


def state_receipt(state):
    return dict(evidence_sha256=sha(state["evidence"]),
                packed_bits_sha256=sha(state["packed_bits"]),
                flip_total=state["flips"], rng_sha256=sha(state["rng"]))


def exact_differences(base, candidate):
    for key in ("evidence", "packed_bits", "rng"):
        if base[key].shape != candidate[key].shape or base[key].dtype != candidate[key].dtype:
            raise RuntimeError(f"State shape/dtype changed: {key}")
    if base["logical_bits"] != candidate["logical_bits"]:
        raise RuntimeError("Logical bit count changed")
    xor = np.bitwise_xor(base["packed_bits"], candidate["packed_bits"])
    return dict(evidence_entries=int(np.count_nonzero(base["evidence"] != candidate["evidence"])),
                packed_bit_bytes=int(np.count_nonzero(xor)),
                logical_bits=int(np.unpackbits(xor, bitorder="big").sum()),
                flip_total_delta=candidate["flips"] - base["flips"],
                rng_bytes=int(np.count_nonzero(base["rng"] != candidate["rng"])))


def initial_sha(trainer, logical):
    """Pairing guard also covers the initial shared model and row scales."""
    digest = hashlib.sha256(json.dumps(state_receipt(logical), sort_keys=True).encode())
    tensors = [*trainer.model.state_dict().values(), *trainer.alpha,
               *trainer.alpha_0, *trainer.beta]
    for tensor in tensors:
        arr = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(arr.dtype).encode() + str(arr.shape).encode())
        digest.update(arr.tobytes(order="C"))
    digest.update(json.dumps(trainer.eta_mult, separators=(",", ":")).encode())
    return digest.hexdigest()


def fixture(steps, batch, ctx):
    raw = np.random.RandomState(FIXTURE_SEED).randint(0, 256, (steps, batch, ctx+1), dtype=np.uint8)
    return [torch.from_numpy(row).long() for row in raw], sha(raw)


def make_trainer(ch, args, device, fuse):
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    ch.VOCAB, ch.CTX = 256, args.ctx
    model = ch.Tiny(layers=LAYERS, dim=args.dim, rotary=True).to(device)
    trainer = ch.BiVote(model, **({"bivote_fuse": True} if fuse else {}))
    if (bool(getattr(trainer, "bivote_fuse", False)) != fuse or trainer.fast_ns3 or trainer.fast_sync
            or hasattr(trainer, "_fused_vote") != fuse):
        raise RuntimeError("Wrong speed-flag configuration")
    d = args.dim
    shapes = Counter(tuple(m.weight.shape) for m in trainer.layers)
    if shapes != {(3*d,d):12, (d,d):12, (4*d,d):12, (d,4*d):12}:
        raise RuntimeError(f"Wrong 48-matrix geometry: {shapes}")
    return trainer


def train_step(ch, trainer, batch, device, done, margin_gate):
    ch.EASE[0] = min(1.0, done / 0.5)
    x = batch.to(device)
    if margin_gate:
        loss, _, trainer.margin_scale = ch.chunked_margin_gated_loss(trainer.model, x[:, :-1], x[:, 1:])
    else:
        loss = ch.chunked_ce_loss(trainer.model, x[:, :-1], x[:, 1:])
    trainer.step(loss, done)
    return loss.detach()


def arm_parity(args, device, revision, name, batches, candidate, fuse):
    with load_trainer(revision, candidate) as (ch, source_hashes):
        trainer = make_trainer(ch, args, device, fuse)
        calls = 0
        if fuse:
            # Verify the actual opt-in kernel dispatch count, with no changes to
            # arguments, arithmetic, RNG, or ordering. Timing does not wrap it.
            update = trainer._fused_vote
            def counted(*inputs):
                nonlocal calls
                calls += 1
                return update(*inputs)
            trainer._fused_vote = counted
        logical = logical_state(trainer)
        init = initial_sha(trainer, logical)
        checkpoints = {"0": state_receipt(logical)}
        for i, batch in enumerate(batches):
            loss = train_step(ch, trainer, batch, device, i / STEPS, args.margin_gate)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"{name}: non-finite loss at step {i+1}")
            if (i+1) % args.hash_every == 0 or i+1 == STEPS:
                logical = logical_state(trainer)
                checkpoints[str(i+1)] = state_receipt(logical)
        if trainer.step_n != STEPS or (fuse and calls != 48 * STEPS):
            raise RuntimeError(f"Incomplete updates: steps={trainer.step_n}, fused calls={calls}")
        rec = dict(revision=revision, source_sha256=source_hashes, bivote_fuse=fuse,
                   backend=("native_cpu" if device.type == "cpu" else "triton_cuda") if fuse else "eager",
                   fused_matrix_updates=calls, steps=trainer.step_n, initial_state_sha256=init,
                   state_sizes=dict(evidence_entries=logical["evidence"].size,
                                    logical_bits=logical["logical_bits"],
                                    packed_bit_bytes=logical["packed_bits"].size, rng_bytes=logical["rng"].size),
                   initial=checkpoints["0"], final=checkpoints[str(STEPS)], checkpoints=checkpoints)
        print(name, json.dumps({k:rec[k] for k in ("backend", "fused_matrix_updates", "initial", "final")}),
              flush=True)
        return rec, logical


def compare(base, candidate, base_state, candidate_state):
    mismatch = {field: [int(step) for step, digests in base["checkpoints"].items()
                         if digests[field] != candidate["checkpoints"].get(step, {}).get(field)]
                for field in FIELDS}
    diffs = exact_differences(base_state, candidate_state)
    init_equal = base["initial_state_sha256"] == candidate["initial_state_sha256"]
    passed = init_equal and not any(mismatch.values()) and not any(diffs.values())
    return dict(status="PASS" if passed else "FAIL", initial_state_equal=init_equal,
                checkpoints_compared=len(base["checkpoints"]),
                mismatching_checkpoints=mismatch, final_differences=diffs)


def parity(args, device, candidate):
    flags = deterministic_flags()  # before any fixture, trainer load or model init
    batches, fixture_sha = fixture(STEPS, args.batch, args.ctx)
    base, base_state = arm_parity(args, device, BASE, "baseline", batches, False, False)
    off, off_state = arm_parity(args, device, candidate, "candidate_off", batches, True, False)
    on, on_state = arm_parity(args, device, candidate, "bivote_fuse", batches, True, True)
    off_check = compare(base, off, base_state, off_state)
    on_check = compare(base, on, base_state, on_state)
    print("DEFAULT OFF", json.dumps(off_check), flush=True)
    print("FUSED", json.dumps(on_check), flush=True)
    return dict(status="PASS" if off_check["status"] == on_check["status"] == "PASS" else "FAIL",
                mode="parity", deterministic=flags, torch=str(torch.__version__), cuda=torch.version.cuda,
                device=str(device), threads=torch.get_num_threads(), layers=LAYERS,
                dim=args.dim, ctx=args.ctx, batch=args.batch, seed=args.seed,
                fixture_seed=FIXTURE_SEED, fixture_sha256=fixture_sha, margin_gate=args.margin_gate,
                steps=STEPS, hash_every=args.hash_every, baseline=base, candidate_off=off, bivote_fuse=on,
                default_off_parity=off_check, fused_parity=on_check)


def timing(args, device, candidate):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Timing requires CUDA T4, not CPU")
    gpu, capability = torch.cuda.get_device_name(device), torch.cuda.get_device_capability(device)
    if "T4" not in gpu or capability != (7,5):
        raise RuntimeError(f"Timing requires a T4 (sm75), assigned {gpu} {capability}")
    if (args.dim, args.ctx, args.batch) != (768, 512, 12):
        raise RuntimeError("Race requires full 12-block, width-768, ctx-512, batch-12 chassis")
    import triton  # Fail before the race if the CUDA kernel dependency is absent.
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    fuse = args.arm == "bivote_fuse"
    revision = candidate if fuse else BASE
    with load_trainer(revision, fuse) as (ch, sources):
        trainer = make_trainer(ch, args, device, fuse)
        init = initial_sha(trainer, logical_state(trainer))
        total = WARMUP + RACE_STEPS
        batches, data_sha = fixture(total, args.batch, args.ctx)
        # Includes lazy compilation of each of the four CUDA shape/stride variants.
        for i, batch in enumerate(batches[:WARMUP]):
            train_step(ch, trainer, batch, device, i/total, args.margin_gate)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for i, batch in enumerate(batches[WARMUP:], WARMUP):
            loss = train_step(ch, trainer, batch, device, i/total, args.margin_gate)
        torch.cuda.synchronize(device)  # include the final device drain
        elapsed = time.perf_counter() - start
        if trainer.step_n != total or not math.isfinite(loss.item()):
            raise RuntimeError("Incomplete or non-finite timed steps")
        peak = torch.cuda.max_memory_allocated(device)
        flips = trainer.flips
    smi = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"],
                                  text=True)
    uuid, driver = [v.strip() for v in smi.splitlines()[0].split(",")]
    return dict(status="DONE", mode="timing", arm=args.arm, revision=revision, source_sha256=sources,
                backend="triton_cuda" if fuse else "eager", gpu=gpu, capability=list(capability),
                gpu_uuid=uuid, driver=driver, torch=str(torch.__version__), cuda=torch.version.cuda,
                triton=triton.__version__, deterministic=torch.are_deterministic_algorithms_enabled(),
                fp32_matmul_precision=torch.get_float32_matmul_precision(), layers=LAYERS,
                dim=args.dim, ctx=args.ctx, batch=args.batch, seed=args.seed, fixture_seed=FIXTURE_SEED,
                fixture_sha256=data_sha, initial_state_sha256=init, margin_gate=args.margin_gate,
                steps=RACE_STEPS, warmup_steps=WARMUP, elapsed_s=elapsed,
                ms_per_step=1000*elapsed/RACE_STEPS, peak_allocated_bytes=peak, flip_total=flips)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("parity", "timing"), default="parity")
    p.add_argument("--candidate", default="HEAD", help="Committed S-W7 revision")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--ctx", type=int, default=32)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hash-every", type=int, default=1,
                   help="Parity checkpoint interval (initial and step 200 always hashed)")
    p.add_argument("--margin-gate", action="store_true", help="Identical existing margin gate in both arms")
    p.add_argument("--arm", choices=("baseline", "bivote_fuse"), help="Timing worker arm")
    p.add_argument("--out", type=Path, help="Write the complete JSON receipt")
    args = p.parse_args()
    if min(args.dim, args.ctx, args.batch, args.hash_every) <= 0:
        p.error("geometry and checkpoint interval must be positive")
    if (args.mode == "timing") != (args.arm is not None):
        p.error("--arm is required only for timing workers")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but unavailable")
    candidate = resolve(args.candidate)
    if resolve(BASE) != BASE:
        raise RuntimeError("Pinned baseline does not resolve")
    subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor", BASE, candidate], check=True)
    result = parity(args, device, candidate) if args.mode == "parity" else timing(args, device, candidate)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("PARITY " + result["status"] if args.mode == "parity" else json.dumps(result, allow_nan=False), flush=True)
    return 0 if result["status"] in ("PASS", "DONE") else 1


if __name__ == "__main__":
    raise SystemExit(main())
