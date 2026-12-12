"""Standalone raw-byte training experiment; see EQUAL_BYTES.md for protocol limits."""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from . import micro_lab
else:
    import micro_lab

TARGETS = {"add": (.055, 1.381), "sub": (.094, 1.371),
           "mul": (.160, 1.217), "logic": (.551, .284), "copyrev": (.051, 1.610)}


def ns3(g):
    """Three Newton-Schulz iterations (provisional Muon polynomial)."""
    x = g.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / x.norm().clamp_min(1e-8)
    for _ in range(3):
        a = x @ x.T
        x = 3.4445 * x + (-4.775 * a + 2.0315 * (a @ a)) @ x
    return x.T if transposed else x


class Projection(nn.Module):
    def __init__(self, n, m, arm):
        super().__init__()
        self.arm = arm
        w = torch.randn(m, n) * math.sqrt(2 / n)
        if arm == "ste":
            self.weight = nn.Parameter(w)
        else:
            self.register_buffer("bits", (w >= 0).to(torch.uint8) if arm == "bivote"
                                 else (w / w.abs().mean()).round().clamp(-1, 1).to(torch.int8))
            self.register_buffer("counter", torch.zeros_like(w, dtype=torch.int8))
            if arm == "bivote":
                self.alpha = nn.Parameter(torch.full((m, 1), 2 * math.sqrt(2 / n)))
                self.beta = nn.Parameter(torch.full((m, 1), -math.sqrt(2 / n)))
            else:
                self.register_buffer("scale", w.abs().mean())
        self.vote = None

    def forward(self, x):
        if self.arm == "ste":
            # Provisional FP-master binary STE yardstick.
            scale = self.weight.detach().abs().mean()
            quant = torch.where(self.weight >= 0, scale, -scale)
            return F.linear(x, self.weight + (quant - self.weight).detach())
        q = self.bits.float()
        if self.arm == "bivote":
            # Preview only toward the opposite bit; counter is signed evidence.
            q = q + torch.where(q == 0, self.counter.float().clamp_min(0),
                                self.counter.float().clamp_max(0)) / 64
        if torch.is_grad_enabled():
            q.requires_grad_()
            self.vote = q
        w = self.alpha * q + self.beta if self.arm == "bivote" else self.scale * q
        return F.linear(x, w)

    @torch.no_grad()
    def update(self, generator):
        if self.arm == "ste":
            return
        if self.vote is None or self.vote.grad is None:
            raise RuntimeError("missing vote gradient")
        g = self.vote.grad.float()
        if self.arm == "bivote":
            g = ns3(g)
        # Normalize RMS, stochastic round, accumulate signed evidence.
        v = (-g / g.square().mean().sqrt().clamp_min(1e-8)).clamp(-8, 8)
        lo = v.floor()
        delta = lo + (torch.rand(v.shape, device=v.device, generator=generator) < v - lo)
        c = (self.counter.float() * .95 if self.arm == "bivote" else self.counter.float())
        c = c.round() + delta
        if self.arm == "bivote":
            flip = ((self.bits == 0) & (c >= 64)) | ((self.bits == 1) & (c <= -64))
            self.bits[flip] = 1 - self.bits[flip]
            c[flip] = 0
            # One-sided hysteresis: discard evidence pointing into current bit.
            c = torch.where(self.bits == 0, c.clamp_min(0), c.clamp_max(0))
        else:
            up, down = c >= 64, c <= -64
            self.bits.copy_((self.bits + up.to(torch.int8) - down.to(torch.int8)).clamp(-1, 1))
            c[up | down] = 0
        self.counter.copy_(c.clamp(-127, 127).to(torch.int8))
        self.vote = None


def rotary(x):
    length, width = x.shape[-2:]
    freq = 10000 ** (-torch.arange(0, width, 2, device=x.device).float() / width)
    angle = torch.arange(length, device=x.device).float()[:, None] * freq
    a, b = x[..., ::2], x[..., 1::2]
    return torch.stack((a * angle.cos() - b * angle.sin(),
                        a * angle.sin() + b * angle.cos()), -1).flatten(-2).to(x.dtype)


class Block(nn.Module):
    def __init__(self, d, heads, arm):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = Projection(d, 3*d, arm)
        self.out = Projection(d, d, arm)
        self.up = Projection(d, 4*d, arm)
        self.down = Projection(4*d, d, arm)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = [z.reshape(b, t, self.heads, d//self.heads).transpose(1, 2)
                   for z in self.qkv(self.n1(x)).chunk(3, -1)]
        y = F.scaled_dot_product_attention(rotary(q), rotary(k), v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.n2(x))))


class Decoder(nn.Module):
    def __init__(self, d, layers, heads, arm):
        super().__init__()
        self.emb = nn.Embedding(256, d)
        self.blocks = nn.Sequential(*(Block(d, heads, arm) for _ in range(layers)))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 256, bias=False)

    def forward(self, x):
        return self.head(self.norm(self.blocks(self.emb(x))))


def record(path, **row):
    with path.open("a") as f:
        line = json.dumps(row, allow_nan=False)
        f.write(line+"\n")
        f.flush()
        os.fsync(f.fileno())
    print(line, flush=True)


def byte_batch(data, rng, batch, ctx, device):
    starts = torch.randint(len(data)-ctx, (batch,), generator=rng)
    idx = starts[:, None] + torch.arange(ctx+1)
    x = data[idx].to(device=device, dtype=torch.long)
    return x[:, :-1], x[:, 1:]


def run_micro(args, arm, task):
    """Use the original CPU lab components, with additional durable probes."""
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    model = micro_lab.Tiny(d=64)
    steps = args.steps or 500
    trainer_name = "bin-pwm" if arm == "bivote" else arm
    if trainer_name == "bin-pwm":
        tr = micro_lab.BiVote(model, gamma=0.95, tau=64, total_steps=steps,
                              ortho=True, pwm=True)
    elif trainer_name == "ternary":
        tr = micro_lab.Vote(model, "ternary", votes=32)
    else:
        tr = micro_lab.STE(model)
    i = micro_lab.TASKS.index(task)
    rng = random.Random(555 + i)
    held = micro_lab.held_set(task)
    xp, yp = micro_lab.make_batch(task, random.Random(31337 + i), 256)
    name = dict(arm=arm, trainer=trainer_name, task=task, dim=64, layers=3,
                provisional=False, source="micro_lab.py")
    record(args.out, **name, event="start", steps=steps, batch=args.batch,
           linear_weights=sum(m.weight.numel() for m in model.qlinears()))
    start = time.monotonic()
    for step in range(1, steps + 1):
        x, y = micro_lab.make_batch(task, rng, args.batch)
        tr.begin()
        loss = F.cross_entropy(model(x).reshape(-1, micro_lab.VOCAB), y.reshape(-1))
        loss.backward()
        tr.finish(model, done=step / steps)
        if step % args.interval == 0 or step == steps:
            em = micro_lab.exact_match(model, held)
            with torch.no_grad():
                probe = float(F.cross_entropy(model(xp).reshape(-1, micro_lab.VOCAB),
                                              yp.reshape(-1)))
            metrics = dict(exact_match=round(em, 4), final_train_loss=round(probe, 4),
                           em=em, probe_loss=probe, flips=tr.flips, bit_balance=tr.balance())
            if arm == "bivote":
                metrics.update(target_em=TARGETS[task][0], target_loss=TARGETS[task][1])
            record(args.out, **name, event="final" if step == steps else "probe",
                   step=step, train_loss=loss.detach().item(),
                   wall_seconds=time.monotonic()-start, **metrics)


def run(args, arm, task=None):
    if task is not None:
        return run_micro(args, arm, task)
    # Full-scale standalone port; the original train.py is still unavailable.
    device = torch.device(args.device)
    torch.manual_seed(1234)
    d, layers, heads = args.dim, args.layers, args.heads
    model = Decoder(d, layers, heads, arm).to(device)
    projections = [m for m in model.modules() if isinstance(m, Projection)]
    ab = [p for m in projections if arm == "bivote" for p in (m.alpha, m.beta)]
    ids = {id(p) for p in ab}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in ids],
                              "lr": 1e-3}, {"params": ab, "lr": 3e-4}], weight_decay=0.)
    vote_rng = torch.Generator(device=device).manual_seed(777)
    # Single immutable byte corpus and fixed tail; no implicit download.
    data = torch.from_file(str(args.data), shared=False, size=args.data.stat().st_size,
                           dtype=torch.uint8)
    if args.held_bytes <= args.ctx or len(data)-args.held_bytes <= args.ctx:
        raise ValueError("corpus or held tail too small")
    train, held = data[:-args.held_bytes], data[-args.held_bytes:]
    rng = torch.Generator().manual_seed(555)
    name = {"arm": arm, "task": task, "dim": d, "layers": layers}
    linear = sum(m.bits.numel() if arm != "ste" else m.weight.numel() for m in projections)
    start = time.monotonic()
    record(args.out, **name, event="start", linear_weights=linear,
           trainable_params=sum(p.numel() for p in model.parameters()),
           logical_packed_bytes=(linear+7)//8 if arm == "bivote" else
           (linear+3)//4 if arm == "ternary" else 4*linear,
           provisional=True)
    step = 0
    limit = args.steps
    while True:
        opt.zero_grad(set_to_none=True)
        x, y = byte_batch(train, rng, args.batch, args.ctx, device)
        loss_t = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss_t.backward()
        loss = loss_t.item()
        if not math.isfinite(loss):
            raise FloatingPointError("nonfinite training loss")
        opt.step()
        for m in projections:
            m.update(vote_rng)
        step += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.monotonic()-start
        done = (limit is not None and step >= limit) or (
            limit is None and elapsed >= args.minutes*60)
        if step % args.interval == 0 or done:
            model.eval()
            with torch.no_grad():
                hr = torch.Generator().manual_seed(9000)
                losses = []
                for _ in range(args.eval_batches):
                    x, y = byte_batch(held, hr, args.batch, args.ctx, device)
                    losses.append(F.cross_entropy(model(x).flatten(0,1), y.flatten()).item())
                probe = sum(losses)/len(losses)
                metrics = {"probe_loss": probe, "bpb": probe/math.log(2)}
            model.train()
            record(args.out, **name, event="final" if done else "probe", step=step,
                   train_loss=loss, wall_seconds=time.monotonic()-start, **metrics)
        if done:
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=["bivote", "ternary", "ste", "all"], default="bivote")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--allow-reconstruction", action="store_true")
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--batch", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--minutes", type=float, default=80)
    p.add_argument("--interval", type=int, default=100)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--data", type=Path)
    p.add_argument("--held-bytes", type=int)
    p.add_argument("--device", default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--route-d", action="store_true")
    args = p.parse_args()
    if args.route_d:
        p.error("Route D requires the missing original train.py chassis")
    if not args.smoke and not args.allow_reconstruction:
        p.error("full-scale train.py is unavailable; use --allow-reconstruction only for exploratory port runs")
    if args.smoke and args.device not in (None, "cpu"):
        p.error("the original micro lab is CPU-only")
    args.device = args.device or ("cpu" if args.smoke else "cuda" if torch.cuda.is_available() else "cpu")
    if not args.smoke and (args.data is None or args.held_bytes is None):
        p.error("full scale requires original raw byte corpus and held-tail size")
    if args.arm == "all" and not args.smoke and args.steps is None:
        p.error("use --steps for equal-step comparisons; timed individual arms are throughput races")
    args.batch = args.batch if args.batch is not None else (256 if args.smoke else 12)
    if min(args.batch, args.interval, args.dim, args.layers, args.heads, args.ctx,
           args.eval_batches) <= 0 or (args.steps is not None and args.steps <= 0) or args.minutes <= 0:
        p.error("positive sizes and budgets required")
    if not args.smoke and (args.dim % args.heads or args.dim // args.heads % 2):
        p.error("rotary requires even head width")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for task in micro_lab.TASKS if args.smoke else [None]:
        for arm in ("bivote", "ternary", "ste") if args.arm == "all" else [args.arm]:
            run(args, arm, task)


if __name__ == "__main__":
    main()
