"""One isolated, fixed-update S-W3 trial; the Colab notebook runs the full race."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

from fp16_matmul import (LOSS_SCALE, NonFiniteStep, StepAudit, enable_fp16_matmul,
                         mm_fp32, observe_fp32_ns3)
from speed_w1_race import read_trainer

BASE = "02dcb60920c29fa2f8d6183ac7164462aaf64d7b"
ARMS = ("s_w1_fp32", "s_w3_fp16")
SEEDS = (0, 1, 2)
PLAN = tuple((seed, arm) for seed in SEEDS for arm in
             (ARMS if seed % 2 == 0 else tuple(reversed(ARMS))))
STEPS, BATCH, CTX = 2000, 12, 512
CORPUS_BYTES, HELD_BYTES, HELD_BLOCKS = 350_000_000, 2_000_000, 256
TRAIN_TARGETS = STEPS * BATCH * CTX
SPEED_LINE, BPB_LINE = 1.3, 0.01


def atomic_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def runtime_info():
    if not torch.cuda.is_available():
        raise RuntimeError("The record race needs a CUDA T4 in Colab")
    gpu = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    if "T4" not in gpu or capability != (7, 5):
        raise RuntimeError(f"Record race requires a T4 (sm75), assigned {gpu} {capability}")
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"], text=True)
    uuid, driver = [v.strip() for v in smi.splitlines()[0].split(",")]
    return dict(gpu=gpu, capability=list(capability), gpu_uuid=uuid, driver=driver,
                torch=str(torch.__version__), cuda=torch.version.cuda)


def verify_fp32_accumulation():
    """Check the actual CUDA overload, dtype and a sum outside the FP16 range."""
    enable_fp16_matmul(torch.device("cuda", 0))
    a = torch.full((32, 256), 300, dtype=torch.float16, device="cuda")
    b = torch.full((256, 32), 300, dtype=torch.float16, device="cuda")
    c = mm_fp32(a, b)
    if c.dtype != torch.float32 or not torch.equal(c, torch.full_like(c, 23_040_000.0)):
        raise RuntimeError("FP16 GEMM did not provide the required FP32 output/accumulation")
    return dict(output_dtype=str(c.dtype), overflow_probe_expected=23_040_000.0,
                overflow_probe_observed=c[0, 0].item(),
                allow_fp16_accumulation=torch.backends.cuda.matmul.allow_fp16_accumulation,
                allow_fp16_reduced_precision_reduction=
                    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction)


def initial_sha(trainer):
    """Same initial installed model and train-state bytes for each seed's pair."""
    digest = hashlib.sha256()
    tensors = [*trainer.model.parameters(), *trainer.bits, *trainer.evid,
               *trainer.alpha, *trainer.beta, trainer.eta_mult, trainer.rng.get_state()]
    for t in tensors:
        a = t.detach().cpu().contiguous().numpy()
        digest.update(str(a.dtype).encode() + str(a.shape).encode())
        digest.update(a.tobytes(order="C"))
    return digest.hexdigest()


@torch.no_grad()
def evaluate(model, tail):
    # Identical to the S-W1/chassis held set. Evaluation uses FP32 in both arms.
    blocks = torch.from_numpy(
        tail[:HELD_BLOCKS * (CTX + 1)].reshape(HELD_BLOCKS, CTX + 1).astype("int64")).cuda()
    model.eval()
    sums = []
    for x in blocks.split(32):
        logits = model.next_piece(x[:, :-1]).reshape(-1, 256)
        sums.append(F.cross_entropy(logits, x[:, 1:].reshape(-1), reduction="sum"))
    values = torch.stack(sums).tolist()
    model.train()
    nan, inf = any(math.isnan(v) for v in values), any(math.isinf(v) for v in values)
    if nan or inf:
        raise NonFiniteStep({"held_eval": {"nan": nan, "inf": inf}})
    return sum(values) / (HELD_BLOCKS * CTX * math.log(2))


def trial(args, rec):
    rec["runtime"] = runtime_info()
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision("highest")
    candidate = args.arm == ARMS[1]
    if args.arm == ARMS[0] and args.revision != BASE:
        raise ValueError("The control must be the pinned S-W1 commit")
    if candidate:
        # No silent FP32 or FP16-output fallback on unsupported PyTorch builds.
        rec["fp16_probe"] = verify_fp32_accumulation()
    ch = read_trainer(args.source, args.revision)
    stream = np.memmap(args.data, dtype=np.uint8, mode="r")
    if len(stream) != CORPUS_BYTES:
        raise ValueError("Expected the 350 MB chassis byte corpus")
    rec["corpus_sha256"] = hashlib.sha256(stream).hexdigest()
    if rec["corpus_sha256"] != args.corpus_sha:
        raise ValueError("Corpus digest does not match the race manifest")
    end = len(stream) - HELD_BYTES
    if TRAIN_TARGETS + 1 > end:
        raise ValueError("The training prefix may not wrap into or through the held split")
    rec["train_prefix_sha256"] = hashlib.sha256(stream[:TRAIN_TARGETS+1]).hexdigest()
    rec["held_sha256"] = hashlib.sha256(stream[end:end+HELD_BLOCKS*(CTX+1)]).hexdigest()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    ch.CTX, ch.VOCAB = CTX, 256
    model = ch.Tiny(layers=12, dim=768, rotary=True).cuda()
    options = {"tensor_cores": True} if candidate else {}
    trainer = ch.BiVote(model, lr=1e-3, gamma=0.98, tau=64, device_stats=True, **options)
    rec["params"] = sum(p.numel() for p in model.parameters())
    if rec["params"] != 85_169_664 or sum(b.numel() for b in trainer.bits) != 84_934_656:
        raise RuntimeError("Wrong champion geometry")
    rec["initial_state_sha256"] = initial_sha(trainer)
    rec["loss_scale"] = LOSS_SCALE if candidate else 1.0

    if candidate:
        audit = trainer.precision_audit
        update = trainer.step
    else:
        # Use the actual S-W1 trainer. Only the read-only numerical observations
        # and gradient precheck are added, with the same audit as the candidate.
        audit = StepAudit(trainer)
        observe_fp32_ns3(ch, audit)
        def update(loss, done):
            audit.update(trainer, loss, done, scale=1.0)

    batches = ch.SequentialBatches(stream, end, BATCH, CTX)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        for i in range(STEPS):
            done = i / STEPS
            ch.EASE[0] = min(1.0, done / 0.5)
            rec["attempted_steps"] = i + 1
            x = batches.next().cuda(non_blocking=True)
            loss, _, trainer.margin_scale = ch.chunked_margin_gated_loss(
                model, x[:, :-1], x[:, 1:], device_stats=True)
            update(loss, done)
            rec["completed_updates"] = i + 1
            if (i + 1) % 100 == 0:
                print(f"{args.arm} seed {args.seed}: {i+1}/{STEPS} updates", flush=True)
    finally:
        torch.cuda.synchronize()
        rec["train_wall_s"] = time.perf_counter() - start
        rec["peak_train_allocated_bytes"] = torch.cuda.max_memory_allocated()
        rec["peak_train_reserved_bytes"] = torch.cuda.max_memory_reserved()
    if trainer.step_n != STEPS or batches.pos != TRAIN_TARGETS or batches.passes != 0:
        raise RuntimeError("The run did not complete the exact fixed training prefix")
    rec["train_targets"] = TRAIN_TARGETS
    rec["ms_per_step"] = 1000 * rec["train_wall_s"] / STEPS
    rec["flips"] = trainer.flips
    rec["held_targets"] = HELD_BLOCKS * CTX
    started_eval = time.perf_counter()
    rec["held_bpb"] = evaluate(model, stream[end:])
    torch.cuda.synchronize()
    rec["eval_wall_s"] = time.perf_counter() - started_eval
    rec["status"] = "DONE"


def run(args):
    rec = dict(arm=args.arm, seed=args.seed, trainer_commit=args.revision,
               status="ERROR", planned_steps=STEPS, attempted_steps=0, completed_updates=0,
               ms_per_step=None, held_bpb=None, nan_events=0, overflow_events=0,
               events=[])
    try:
        trial(args, rec)
    except NonFiniteStep as exc:
        rec["status"] = "NONFINITE"
        rec["nan_events"] = int(any(v["nan"] for v in exc.events.values()))
        rec["overflow_events"] = int(any(v["inf"] for v in exc.events.values()))
        rec["events"].append(dict(step=rec["attempted_steps"], stages=exc.events,
                                  completed_updates=rec["completed_updates"]))
    except Exception:
        rec["error"] = traceback.format_exc()
    atomic_json(args.out, rec)
    print(json.dumps(rec, allow_nan=False), flush=True)
    return rec


def _stats(values):
    if len(values) != len(SEEDS):
        return dict(raw=values, mean=None, sample_sd=None)
    return dict(raw=values, mean=statistics.mean(values), sample_sd=statistics.stdev(values))


def summarize(records, candidate_commit, corpus_sha):
    expected = set(PLAN)
    by_key = {}
    for r in records:
        key = (r["seed"], r["arm"])
        if key not in expected or key in by_key:
            raise ValueError(f"Unexpected or duplicate receipt: {key}")
        by_key[key] = r

    issues = []
    missing = sorted(expected - set(by_key))
    matches = []
    for seed, arm in PLAN:
        r = by_key.get((seed, arm))
        if r is None:
            continue
        commit = BASE if arm == ARMS[0] else candidate_commit
        if r["trainer_commit"] != commit:
            issues.append(f"{arm}/{seed}: wrong trainer commit")
        if r["status"] != "DONE" or r["completed_updates"] != STEPS:
            issues.append(f"{arm}/{seed}: {r['status']} after {r['completed_updates']} updates")
            continue
        if (r.get("corpus_sha256") != corpus_sha or r.get("train_targets") != TRAIN_TARGETS
                or r.get("held_targets") != HELD_BLOCKS * CTX):
            issues.append(f"{arm}/{seed}: data mismatch")
        if any(not isinstance(r.get(k), (float,int)) or not math.isfinite(r[k])
               for k in ("held_bpb", "ms_per_step")) or r.get("ms_per_step",0) <= 0:
            issues.append(f"{arm}/{seed}: invalid metric")
        else:
            matches.append(r)
    for seed in SEEDS:
        pair = [by_key.get((seed,a)) for a in ARMS]
        if all(r is not None and r["status"] == "DONE" for r in pair):
            for field in ("initial_state_sha256", "train_prefix_sha256", "held_sha256"):
                if not pair[0].get(field) or pair[0].get(field) != pair[1].get(field):
                    issues.append(f"seed {seed}: mismatched {field}")
    for field in ("train_prefix_sha256", "held_sha256"):
        if len({r.get(field) for r in matches}) > 1:
            issues.append(f"Different {field} across seeds")
    envs = {tuple(str(r.get("runtime",{}).get(k)) for k in
                  ("gpu","capability","driver","torch","cuda")) for r in matches}
    if len(envs) > 1:
        issues.append("GPU type, driver or PyTorch/CUDA runtime changed during the race")

    arms = {}
    for arm in ARMS:
        rows = [by_key[(s,arm)] for s in SEEDS if (s,arm) in by_key]
        valid = [r for r in rows if r in matches]
        arms[arm] = dict(ms_per_step=_stats([r["ms_per_step"] for r in valid]),
                         held_bpb=_stats([r["held_bpb"] for r in valid]),
                         nan_events=sum(r["nan_events"] for r in rows),
                         overflow_events=sum(r["overflow_events"] for r in rows),
                         completed_seeds=[r["seed"] for r in valid])
    speedup = delta = None
    if len(matches) == len(PLAN):
        a, b = (arms[arm] for arm in ARMS)
        speedup = a["ms_per_step"]["mean"] / b["ms_per_step"]["mean"]
        delta = b["held_bpb"]["mean"] - a["held_bpb"]["mean"]
    all_complete = len(matches) == len(PLAN) and not issues
    saw_nan = any(v["nan_events"] for v in arms.values())
    saw_overflow = any(v["overflow_events"] for v in arms.values())
    no_nan = False if saw_nan else (True if all_complete else None)
    no_unresolved_overflow = False if saw_overflow else (True if all_complete else None)
    if missing:
        decision = "PENDING"
    else:
        decision = ("KEEP" if not issues and no_nan and no_unresolved_overflow
                    and speedup is not None and speedup >= SPEED_LINE and abs(delta) <= BPB_LINE
                    else "DROP")
    return dict(decision=decision, base_commit=BASE, candidate_commit=candidate_commit,
                corpus_sha256=corpus_sha, steps_per_trial=STEPS, plan=[list(p) for p in PLAN],
                arms=arms, speedup=speedup, delta_bpb=delta,
                speed_line=SPEED_LINE, absolute_bpb_line=BPB_LINE,
                no_nan=no_nan,
                unresolved_overflow=None if no_unresolved_overflow is None else not no_unresolved_overflow,
                missing=[list(k) for k in missing], issues=issues,
                raw_trials=[by_key[k] for k in PLAN if k in by_key])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--seed", required=True, type=int, choices=SEEDS)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--corpus-sha", required=True)
    ap.add_argument("--out", required=True, type=Path)
    run(ap.parse_args())
