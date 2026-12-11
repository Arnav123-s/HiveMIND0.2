"""One fresh-process S-W1 trial. The Colab notebook schedules and aggregates trials."""
import argparse
import hashlib
import importlib.util
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

BASE = "cb3909eaee8dd3aee69f972aab0ebeba32c65287"
TRAINER = "c485da97e5dcce58ee85a7b62c6e1d813f56b5a5"
TARGET = "6314729cf36b28b2ff17f7fe91a63d0618c3a7c200a125bdbc26df40b168df5e"
FIXTURE = "af442d9315aeb611fc1494626b5c02ea1853fdc33cc22feeec163f5f45d709da"
BATCH, CTX = 12, 512


def read_trainer(repo, revision):
    rel = "training/experiments/train.py"
    source = (repo / rel).read_bytes()
    recorded = subprocess.check_output(["git", "-C", repo, "show", f"{revision}:{rel}"])
    if source != recorded:
        raise RuntimeError(f"Trainer differs from {revision}:{rel}")
    spec = importlib.util.spec_from_file_location("w1_trainer", repo / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def profile_window(step, batches):
    from torch.profiler import ProfilerActivity, profile, record_function
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        start = time.perf_counter()
        for batch in batches:
            with record_function("W1_training_step"):
                step(batch, 0.0)
        submitted = time.perf_counter()
        torch.cuda.synchronize()
        end = time.perf_counter()
    events = prof.events()
    intervals = [e.time_range for e in events if e.name == "W1_training_step"]
    if len(intervals) != len(batches) or not any(e.device_type == torch.autograd.DeviceType.CUDA for e in events):
        raise RuntimeError("No usable CPU/CUDA profile")
    calls, sources, wait_us, outside = Counter(), Counter(), Counter(), Counter()
    for e in events:
        if not (e.name.startswith(("cuda", "cuStream", "cuCtx", "cuEvent")) and "Synchronize" in e.name):
            continue
        if any(w.start <= e.time_range.start and e.time_range.end <= w.end for w in intervals):
            calls[e.name] += 1
            wait_us[e.name] += e.self_cpu_time_total
            chain = [e.name]
            parent = e.cpu_parent
            while parent and parent.name != "W1_training_step":
                chain.append(parent.name)
                parent = parent.cpu_parent
            sources[" / ".join(reversed(chain))] += 1
        else:
            outside[e.name] += 1
    return dict(steps=len(batches), window_s=end-start, host_submission_s=submitted-start,
                final_drain_s=end-submitted, runtime_sync_calls=dict(calls),
                stream_syncs_per_step=calls["cudaStreamSynchronize"]/len(batches),
                runtime_wait_ms={k: v/1000 for k,v in wait_us.items()},
                sync_ancestry=dict(sources), outside_step_calls=dict(outside))


@torch.no_grad()
def held_bpb(model, tail):
    blocks = torch.from_numpy(tail[:256 * (CTX + 1)].reshape(256, CTX+1).astype("int64")).cuda()
    model.eval()
    sums = []
    for x in blocks.split(32):
        logits = model.next_piece(x[:, :-1]).reshape(-1, 256)
        sums.append(F.cross_entropy(logits, x[:, 1:].reshape(-1), reduction="sum"))
    return sum(torch.stack(sums).tolist()) / (len(blocks) * CTX * math.log(2))


def trial(args):
    colab_version = version("google-colab")
    gpu = torch.cuda.get_device_name(0)
    if "T4" not in gpu:
        raise RuntimeError(f"S-W1 requires a Colab T4, assigned {gpu}")
    exact = args.mode == "sha"
    torch.use_deterministic_algorithms(exact)
    torch.backends.cudnn.deterministic = exact
    if exact and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise ValueError("Set CUBLAS_WORKSPACE_CONFIG before launching SHA worker")
    revision = BASE if args.arm == "baseline" else TRAINER
    ch = read_trainer(args.source, revision)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    model = ch.Tiny(layers=12, dim=768, rotary=True).cuda()
    device_stats = args.arm == "device_stats"
    options = {"device_stats": True} if device_stats else {}
    trainer = ch.BiVote(model, fast_sync=args.arm == "fast_sync", **options)
    if sum(p.numel() for p in model.parameters()) != 85_169_664:
        raise RuntimeError("Wrong champion geometry")

    def step(batch, done):
        ch.EASE[0] = min(1.0, done / 0.5)
        x = batch.to("cuda", non_blocking=device_stats)
        loss, _, trainer.margin_scale = ch.chunked_margin_gated_loss(model, x[:, :-1], x[:, 1:], **options)
        trainer.step(loss, done)
        return loss.detach()

    result = dict(arm=args.arm, mode=args.mode, seed=args.seed, trainer_commit=revision,
                  gpu=gpu, torch=str(torch.__version__), cuda=torch.version.cuda, colab=colab_version,
                  deterministic=exact, cublas=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                  cudnn_deterministic=torch.backends.cudnn.deterministic,
                  cudnn_benchmark=torch.backends.cudnn.benchmark,
                  fp32_matmul_precision=torch.get_float32_matmul_precision())
    if exact:
        rng = np.random.RandomState(12345)
        raw = rng.randint(0, 256, (200, BATCH, CTX+1), dtype=np.uint8)
        result["data_sha256"] = hashlib.sha256(raw.tobytes()).hexdigest()
        if result["data_sha256"] != FIXTURE:
            raise RuntimeError("Wrong P1 fixture")
        batches = [torch.from_numpy(b).long().cuda() for b in raw]
        # P1 preloads data and reads the scalar loss after every step.
        result["loss"] = [step(b, i/200).item() for i,b in enumerate(batches)]
        bits = np.concatenate([b.cpu().numpy().ravel() for b in trainer.bits])
        if len(bits) != 84_934_656:
            raise RuntimeError("Wrong packed-bit count")
        packed = np.packbits(bits, bitorder="big").tobytes()
        result.update(steps=200, packed_bytes=len(packed), packed_sha256=hashlib.sha256(packed).hexdigest(),
                      flips=trainer.flips)
        result["matches_target"] = result["packed_sha256"] == TARGET
    elif args.mode in ("timing", "profile"):
        n = 100 if args.mode == "timing" else 5
        rng = torch.Generator().manual_seed(0)
        batches = [torch.randint(0, 256, (BATCH, CTX+1), generator=rng) for _ in range(n+5)]
        for batch in batches[:5]:
            step(batch, 0.0)
        torch.cuda.synchronize()
        result["warmup_steps"] = 5
        if args.mode == "profile":
            result.update(profile_window(step, batches[5:]))
        else:
            start = time.perf_counter()
            for batch in batches[5:]:
                step(batch, 0.0)
            submitted = time.perf_counter()
            torch.cuda.synchronize()
            end = time.perf_counter()
            result.update(steps=n, elapsed_s=end-start, ms_per_step=1000*(end-start)/n,
                          host_submission_s=submitted-start, final_drain_s=end-submitted)
    else:
        stream = np.memmap(args.data, dtype=np.uint8, mode="r")
        if len(stream) != 350_000_000:
            raise ValueError("Expected the 350 MB FineWeb-Edu chassis stream")
        result["corpus_sha256"] = hashlib.sha256(stream).hexdigest()
        end = len(stream) - 2_000_000
        train = ch.SequentialBatches(stream, end, BATCH, CTX)
        for i in range(1000):
            step(train.next(), i / 1000)
        result.update(steps=1000, train_targets=1000*BATCH*CTX, held_targets=256*CTX,
                      held_sha256=hashlib.sha256(stream[end:end+256*(CTX+1)]).hexdigest(),
                      held_bpb=held_bpb(model, stream[end:]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["sha","timing","profile","quality"])
    parser.add_argument("--arm", required=True, choices=["baseline","device_stats","fast_sync"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = trial(args)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)
    print(json.dumps({k:v for k,v in result.items() if k not in ("loss","sync_ancestry")}), flush=True)
