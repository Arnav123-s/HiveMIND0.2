"""Resumable run grid. Invoke with python -m training.experiments.bit_picture.run."""
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F

from .data import prepare, views_as_bigrams, overlap_slice, compact_bigrams
from .metrics import evaluate
from .model import Machine, bit_modules, Reversions, spread_loss

GRID = {
    **{f"bit_{s}": (True, "picture", v, False) for s, v in [("005", .05), ("02", .2), ("05", .5)]},
    "frozen_02": (True, "picture", .2, True),
    "bit_next": (True, "next", 0., False),
    **{f"float_{s}": (False, "picture", v, False) for s, v in [("005", .05), ("02", .2), ("05", .5)]},
    "untrained": (True, "picture", 0., False),
    "bigram": (False, "bigram", 0., False),
}


def atomic(path, writer):
    tmp = path.with_name(path.name + ".tmp")
    writer(tmp)
    tmp.replace(path)


def json_write(path, payload):
    atomic(path, lambda p: p.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n"))


def save_npz(path, **arrays):
    def write(p):
        with p.open("wb") as f:
            np.savez_compressed(f, **arrays)
    atomic(path, write)


def tensors(data, device):
    return (torch.from_numpy(data["ids"]).to(device),
            torch.from_numpy(data["lengths"]).to(device))


def batch_view(ids, lengths, lo, hi):
    return ids[:, lo:hi].long(), torch.arange(lo, hi, device=ids.device)[None, :] < lengths[:, None]


def encode(model, data, batch, device, causal):
    full, a, b = [], [], []
    model.eval()
    with torch.no_grad():
        ids, lens = tensors(data, device)
        for start in range(0, len(ids), batch):
            x, n = ids[start:start+batch], lens[start:start+batch]
            for dest, lo, hi in [(full, 0, 256), (a, 0, 64), (b, 64, 256)]:
                i, m = batch_view(x, n, lo, hi)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=model.encoder.bit and device.type == "cuda"):
                    raw = model.encoder(i, m, causal=causal)
                dest.append(model.encoder.centered((raw * m.unsqueeze(-1)).sum(1) / m.sum(1, keepdim=True)).cpu().numpy())
        model.clear()
    return tuple(np.concatenate(x) for x in (full, a, b))


def train_one(name, spec, args, train, test, retrieval, overlap, device, out):
    bit, objective, lam, frozen = spec
    config = dict(run=name, seed=args.seed, width=args.width, layers=args.layers, heads=args.heads,
                  batch=args.batch, steps=args.steps, train_size=len(train["ids"]), test_size=len(test["ids"]),
                  train_sha256=train["sha256"], test_sha256=test["sha256"], threshold=args.threshold,
                  lr=args.lr, directions=args.directions, frequencies=args.frequencies,
                  predictor=(not args.no_predictor or frozen) if objective == "picture" else False, lambda_spread=lam, objective=objective, bit=bit, frozen=frozen,
                  format_version=1, data_source="original_csv" if args.csv_dir else "fancyzhx/ag_news")
    metrics_path = out / "metrics.json"
    if metrics_path.exists():
        prior = json.loads(metrics_path.read_text())
        if prior["config"] != config or not (out / "pictures.npz").exists():
            raise ValueError(f"Incompatible or incomplete completed run: {out}")
        print(f"{name}: already complete", flush=True)
        return prior
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    model = Machine(args.width, args.layers, args.heads, bit, objective,
                    predictor=not args.no_predictor or frozen, frozen=frozen).to(device)
    modules = bit_modules(model)
    if bit:
        assert not list(model.parameters())
    optimizer = None if bit else torch.optim.AdamW(model.parameters(), lr=args.lr)
    tracker = Reversions(modules) if name.startswith("bit_") and objective == "picture" else None
    checkpoint = out / "checkpoint.pt"
    history = []
    start_step = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        if saved["config"] != config:
            raise ValueError(f"Resume configuration mismatch: {checkpoint}")
        model.load_state_dict(saved["model"])
        generator.set_state(saved["rng"].cpu())
        if optimizer:
            optimizer.load_state_dict(saved["optimizer"])
        if tracker:
            tracker.load_state_dict(saved["tracker"])
        history, start_step = saved["history"], saved["step"]
    if name != "untrained":
        ids, lens = tensors(train, device)
        model.train()
        started = time.monotonic()
        for step in range(start_step + 1, args.steps + 1):
            index = torch.randint(len(ids), (args.batch,), device=device, generator=generator)
            x, n = ids[index], lens[index]
            if objective == "picture":
                dirs = torch.randn(args.width, args.directions, device=device, generator=generator)
                lattice = model.encoder.picture_scale / min(64, int((n - 64).min())) if bit else 0.

            def forward_loss(half):
                # Bit GEMMs use half on CUDA: binary dot counts <= 512 are exact.
                # All persistent weights and votes are still integers.
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=half):
                    if objective == "picture":
                        a = model.encoder.picture(*batch_view(x, n, 0, 64))
                        b = model.encoder.picture(*batch_view(x, n, 64, 256))
                        pred = model.predictor(a) if model.predictor is not None else a
                        prediction = (pred.float() - b.float()).square().mean()
                    else:
                        inputs, valid = batch_view(x, n, 0, 255)
                        raw = model.encoder(inputs, valid, causal=True)
                        logits = model.head(model.encoder.centered(raw))
                        targets, target_mask = batch_view(x, n, 1, 256)
                        prediction = F.cross_entropy(logits[target_mask].float(), targets[target_mask])
                if objective == "picture":
                    spread, cap = spread_loss(torch.cat([a, b]).float(), dirs, lattice, args.frequencies)
                else:
                    spread, cap = prediction.new_zeros(()), None
                return prediction, spread, cap, prediction + lam * spread

            half = bit and device.type == "cuda"
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
            prediction, spread, cap, loss = forward_loss(half)
            (loss * (128 if half else 1)).backward()
            fp32_retry = False
            if bit:
                # Check before ANY bit mutates. Recompute the same batch/directions
                # in FP32 on overflow; no data resampling or master weights.
                def all_finite():
                    checks = [torch.isfinite(m.transient.grad).all() for m in modules
                              if m.transient is not None and m.transient.grad is not None]
                    return bool(torch.stack([torch.isfinite(loss), *checks]).all())

                if half and not all_finite():
                    model.clear()
                    del prediction, spread, loss
                    prediction, spread, cap, loss = forward_loss(False)
                    loss.backward()
                    fp32_retry = True
                if not all_finite():
                    raise FloatingPointError(f"{name}: nonfinite loss/gradient at step {step}")
                flips = [m.update(args.threshold, check_finite=False) for m in modules]
                if tracker:
                    tracker.observe(step, flips)
            else:
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{name}: nonfinite loss at step {step}")
                optimizer.step()
            history.append(dict(step=step, prediction=float(prediction.detach()), spread=float(spread.detach()),
                                frequency_cap=cap, total=float(loss.detach()), fp32_retry=fp32_retry))
            if step % args.log_every == 0 or step == args.steps:
                print(f"{name} {step}/{args.steps}: pred={history[-1]['prediction']:.5f} spread={history[-1]['spread']:.5f} elapsed={time.monotonic()-started:.1f}s", flush=True)
            if step % args.checkpoint_every == 0 or step == args.steps or step == args.stop_after:
                state = dict(config=config, model=model.state_dict(), step=step, history=history,
                             rng=generator.get_state(), optimizer=optimizer.state_dict() if optimizer else None,
                             tracker=tracker.state_dict() if tracker else None)
                atomic(checkpoint, lambda p: torch.save(state, p))
                json_write(out / "losses.json", history)
            if step == args.stop_after and step < args.steps:
                print(f"Stopped at durable checkpoint: {name}/{step}", flush=True)
                raise SystemExit(0)
    full, a, b = encode(model, test, args.eval_batch, device, objective == "next")
    score = evaluate(full, a, b, test["labels"], retrieval, args.width, device)
    if tracker:
        score.update(tracker.metrics())
    score["config"] = config
    if history:
        score["first_loss"], score["last_loss"] = history[0], history[-1]
    if bit:
        assert all(m.bits.dtype == torch.uint8 and m.votes.dtype == torch.int16 and
                   m.transient is None and bool((m.bits <= 1).all()) for m in modules)
        score["bit_count"] = sum(m.bits.numel() for m in modules)
    save_npz(out / "pictures.npz", full=full, view_a=a, view_b=b, labels=test["labels"],
             article_indices=test["indices"], retrieval_indices=retrieval, overlap=overlap)
    json_write(metrics_path, score)
    return score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--runs", nargs="+", choices=GRID, default=list(GRID))
    p.add_argument("--csv-dir", type=Path)
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--eval-batch", type=int, default=64)
    p.add_argument("--width", type=int, default=256)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--train-size", type=int, default=120000)
    p.add_argument("--test-size", type=int, default=2000)
    p.add_argument("--directions", type=int, default=256)
    p.add_argument("--frequencies", type=int, default=32)
    p.add_argument("--threshold", type=int, default=32)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--no-predictor", action="store_true")
    p.add_argument("--stop-after", type=int, default=0, help="Exit after saving this step (for resume checks or time budgeting)")
    p.add_argument("--checkpoint-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = p.parse_args()
    if not (args.width % args.heads == 0 and 1 <= args.threshold <= 32766 and
            10 <= args.test_size <= 7600 and 1 <= args.train_size <= 120000 and
            min(args.steps, args.batch, args.eval_batch, args.layers, args.directions,
                args.frequencies, args.checkpoint_every, args.log_every, args.threads) > 0):
        p.error("invalid dimensions, sizes, or intervals")
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    train = prepare("train", args.train_size, args.seed, args.csv_dir)
    test = prepare("test", args.test_size, args.seed + 10, args.csv_dir)
    ba, bb, bf = views_as_bigrams(test)
    retrieval, overlap = overlap_slice(ba, bb)
    for name in args.runs:
        out = args.out / name
        if name == "bigram":
            out.mkdir(exist_ok=True)
            config = dict(run=name, seed=args.seed, test_sha256=test["sha256"], format_version=1, data_source="original_csv" if args.csv_dir else "fancyzhx/ag_news")
            if (out / "metrics.json").exists():
                score = json.loads((out / "metrics.json").read_text())
                if score["config"] != config or not (out / "pictures.npz").exists():
                    raise ValueError("Incompatible bigram resume")
            else:
                # Align feature coordinates across A/B/full; preserve original 65,536 width.
                joined, features = compact_bigrams(bf + ba + bb)
                full, a, b = np.split(joined, 3)
                score = evaluate(full, a, b, test["labels"], retrieval, 65536, device)
                score["config"] = config
                save_npz(out / "pictures.npz", full=full, view_a=a, view_b=b, feature_indices=features,
                         original_width=65536, labels=test["labels"], article_indices=test["indices"],
                         retrieval_indices=retrieval, overlap=overlap)
                json_write(out / "metrics.json", score)
        else:
            score = train_one(name, GRID[name], args, train, test, retrieval, overlap, device, out)
        print(name, {k: v for k, v in score.items() if k not in ("config", "first_loss", "last_loss")}, flush=True)
        summary = {p.parent.name: json.loads(p.read_text()) for p in args.out.glob("*/metrics.json")}
        json_write(args.out / "metrics.json", summary)


if __name__ == "__main__":
    main()
