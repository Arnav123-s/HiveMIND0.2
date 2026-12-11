"""One independent eight-step, last-block CPU update from the P3b export."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch
from torch.optim.adamw import adamw

if __package__:
    from . import train
else:
    import train

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench" / "cpu"))
from checkpoint_inputs import P3B_HASHES
from p3_engine import load_p3b

STEPS = 8
WIDTH = 128
TARGETS = STEPS * WIDTH


class _CPUAdamW:
    """Use the same PyTorch AdamW kernel without loading the graph compiler.

    All optimized parameters receive gradients on every step. The control uses
    torch.optim.AdamW, so a group default or moment mismatch fails replay.
    """

    def __init__(self, groups):
        self.param_groups = groups
        self.state = {}
        for group in groups:
            group.setdefault("betas", (0.9, 0.95))
            group.setdefault("weight_decay", 0.01)
            group.setdefault("eps", 1e-8)
            for p in group["params"]:
                self.state[p] = dict(step=torch.zeros(()), exp_avg=torch.zeros_like(p),
                                     exp_avg_sq=torch.zeros_like(p))

    def zero_grad(self, *, set_to_none):
        for p in self.state:
            p.grad = None

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            params = group["params"]
            states = [self.state[p] for p in params]
            b1, b2 = group["betas"]
            adamw(params, [p.grad for p in params], [s["exp_avg"] for s in states],
                  [s["exp_avg_sq"] for s in states], [], [s["step"] for s in states],
                  foreach=False, amsgrad=False, beta1=b1, beta2=b2, lr=group["lr"],
                  weight_decay=group["weight_decay"], eps=group["eps"], maximize=False)


class LastBlock(train.BiVote):
    """Fresh, bounded S-W8 session. Never resume counters or a training schedule."""

    rate_scale = 0.25

    def __init__(self, model, seed, *, control=False):
        model.requires_grad_(False)
        block = model.blocks[-1].requires_grad_(True)
        self.control = control
        super().__init__(block, total_steps=STEPS, eta0=3., eta_min=1.5, tau=64, seed=seed)
        for group in self.opt.param_groups:
            group["lr"] *= self.rate_scale

    def _optimizer(self, groups):
        return super()._optimizer(groups) if self.control else _CPUAdamW(groups)

    def _initial_state(self, weight, gen):
        # Checkpoint bits replace these placeholders immediately after construction.
        bits = torch.zeros_like(weight, dtype=torch.uint8)
        evidence = torch.zeros_like(weight, dtype=torch.int8) if self.control else None
        return bits, evidence

    def finish(self, model=None, done=0.0):
        if (self.step_n >= STEPS or done != self.step_n / STEPS or
                (self.total, self.eta0, self.eta_min, self.tau) != (8, 3., 1.5, 64)
                or self.margin_scale is None or not 0 <= self.margin_scale <= 1):
            raise ValueError("S-W8 requires eight fresh scheduled margin-gated steps")
        if self.control:
            super().finish(done=done)
            if self.flips:
                raise RuntimeError("unexpected S-W8 control flip")
        else:
            # With zero initial evidence, clip 3, compensation <= 1, governor
            # growth <= 1.05 after step 3 and rounding away from zero, even
            # ignoring decay: 9+8+8+8+7+7+7+6 = 60 < 64. Bits cannot change.
            self.step_n += 1
            with torch.no_grad():
                for i, layer in enumerate(self.layers):
                    self._row_gradients(i, layer.weight.grad)
            self._adam_install()
        params = [p for group in self.opt.param_groups for p in group["params"]]
        state = [v for p in params for v in self.opt.state[p].values()]
        if not torch.isfinite(torch.cat([t.detach().flatten() for t in params + state])).all():
            raise FloatingPointError("nonfinite S-W8 parameter or Adam state")


class AnchoredLastBlock(LastBlock):
    """S-W8b. Learn centered row scales downstream of attention."""

    warmup = 2
    # Preserve the sum of squared scheduled rates of eight full trainer
    # steps on the residual outputs. Use half that rate upstream of GELU.
    rate_scale = math.sqrt(STEPS / (STEPS - warmup))

    def _optimizer(self, groups):
        # Keep the QKV weight gradient for the four-layer voting proof.
        # Its row parameters and both norms stay exactly at the checkpoint.
        self.model.ln1.requires_grad_(False)
        self.model.ln2.requires_grad_(False)
        self.alpha[0].requires_grad_(False)
        for beta in self.beta:
            beta.requires_grad_(False)
        active = groups[2:]  # attention output, MLP input, MLP output
        for group, alpha in zip(active, self.alpha[1:], strict=True):
            group["params"] = [alpha]
        active[1]["lr"] *= 0.5
        return super()._optimizer(active)

    def bind_base(self, *, max_scale_rms=None):
        """Call after installing P3b, before restoring any persistent overlay."""
        self.max_scale_rms = max_scale_rms
        self.rates = [group["lr"] for group in self.opt.param_groups]
        self.anchors = [(bits.float().mean(1), a.detach().clone(), b.detach().clone())
                        for bits, a, b in zip(self.bits[1:], self.alpha[1:], self.beta[1:], strict=True)]

    def begin(self):
        if not hasattr(self, "anchors"):
            self.bind_base()
        super().begin()

    def _row_gradients(self, i, g):
        if i == 0:
            return
        density, _, _ = self.anchors[i-1]
        # dW/dα = B - density. Center before Adam normalizes the gradients.
        self.alpha[i].grad = (g * self.bits[i]).sum(1) - density * g.sum(1)

    @torch.no_grad()
    def _adam_install(self):
        # Update both Adam moments and their bias-correction clocks on every
        # window. Do not move or re-round the base on the first two.
        warming = self.step_n <= self.warmup
        for group, rate in zip(self.opt.param_groups, self.rates, strict=True):
            group["lr"] = 0. if warming else rate
        self.opt.step()
        if warming:
            return
        lo, hi = train.LOCKED["alpha_clamp"]
        for a, b, init, (p, a_base, b_base) in zip(
                self.alpha[1:], self.beta[1:], self.alpha_0[1:], self.anchors, strict=True):
            # With β = mean - pα the original -2α ≤ β ≤ α gives two
            # additional lower bounds on α. Clamp β only for FP32 roundoff.
            mean = b_base + p * a_base
            # The verified base is feasible even at a rounded clamp edge.
            floor = torch.maximum(mean / (1 + p), -mean / (2 - p)).minimum(a_base)
            a.clamp_(min=torch.maximum(floor, lo * init), max=hi * init)
            if self.max_scale_rms is not None:
                # Project the whole vector towards P3b, preserving its direction.
                # init is constant across rows. Both endpoints obey the row clamps.
                radius = self.max_scale_rms * init[0]
                rms = (a - a_base).square().mean().sqrt()
                if rms > radius:
                    a.copy_(torch.lerp(a_base, a, radius / rms))
            b.copy_(b_base - p * (a - a_base)).clamp_(min=-2*a, max=a)
        self.install()


@torch.no_grad()
def load(directory, seed=7, *, control=False, rescue=False):
    layers, shared, manifest = load_p3b(directory)
    # All 99 parameter tensors are restored below. Avoid sampling 85M unused
    # random weights, allocating frozen gradients or retaining unpacked bits.
    model = train.Tiny(init_projections=False)
    update = (AnchoredLastBlock if rescue else LastBlock)(model, seed, control=control)
    model.load_state_dict(shared, strict=False)
    for i, (layer, (raw, alpha, beta)) in enumerate(zip(model.qlinears(), layers, strict=True)):
        bits = torch.from_numpy(np.unpackbits(raw, axis=1, bitorder="big"))
        if i < 44:
            layer.weight.copy_(bits).mul_(alpha[:, None]).add_(beta[:, None])
        else:
            update.bits[i-44].copy_(bits)
            update.alpha[i-44].copy_(alpha)
            update.beta[i-44].copy_(beta)
    update.install()
    return model, update, manifest


def windows(data):
    """Consecutive 128-target sequences, sharing only the boundary byte."""
    if len(data) != TARGETS + 1:
        raise ValueError(f"expected exactly {TARGETS + 1} bytes")
    ids = torch.tensor(list(data), dtype=torch.long)
    return ids[:-1].view(STEPS, WIDTH), ids[1:].view(STEPS, WIDTH)


def adapt_window(model, update, x, y):
    loss, _, update.margin_scale = train.chunked_margin_gated_loss(model, x, y)
    value = loss.item()
    if not math.isfinite(value):
        raise FloatingPointError("nonfinite S-W8 loss")
    update.step(loss, done=update.step_n / STEPS)
    return value


def adapt(model, update, data, *, observe=None):
    x, y = windows(data)
    losses = []
    for i in range(STEPS):
        losses.append(adapt_window(model, update, x[i:i+1], y[i:i+1]))
        if observe is not None:
            observe(model, update)
    return losses


def overlay(update):
    state = {}
    for j in range(4):
        state[f"alpha_{44+j}"] = update.alpha[j]
        state[f"beta_{44+j}"] = update.beta[j]
    for name, param in update.model.named_parameters():
        if name.startswith(("ln1.", "ln2.")):
            state["blocks.11." + name] = param
    return state


def save(path, update, manifest):
    state = overlay(update)
    if update.step_n != STEPS or sum(t.numel() for t in state.values()) != 16_896:
        raise ValueError("incomplete S-W8 update")
    with Path(path).open("xb") as f:
        np.savez(f, base_sha256=P3B_HASHES, packed_sha256=manifest["packed_sha256"],
                 **{key: t.detach().numpy() for key, t in state.items()})


def run(directory, stream, output, *, seed=7, offset=0, threads=4, control=False, rescue=False):
    """Wall includes verification, input, model and optimizer load, steps and save."""
    start = time.perf_counter()
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    if offset < 0:
        raise ValueError("negative byte offset")
    with Path(stream).open("rb") as f:
        f.seek(offset)
        data = f.read(TARGETS + 1)
    if len(data) != TARGETS + 1:
        raise ValueError("short training stream")
    if data in (Path(directory) / "p3b_eval_slice.bin").read_bytes():
        raise ValueError("cannot train on the P3b holdout")
    model, update, manifest = load(directory, seed, control=control, rescue=rescue)
    ready = time.perf_counter()
    losses = adapt(model, update, data)
    trained = time.perf_counter()
    save(output, update, manifest)
    end = time.perf_counter()
    return dict(seed=seed, offset=offset, threads=threads, control=control, rescue=rescue, steps=STEPS,
                flips=update.flips, losses=losses, load_s=ready-start, updates_s=trained-ready,
                save_s=end-trained, wall_s=end-start,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("stream", type=Path)
    parser.add_argument("output", type=Path, help="new S-W8 .npz overlay")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--control", action="store_true", help="run full last-block voting")
    parser.add_argument("--rescue", action="store_true", help="use the S-W8b anchored update")
    args = parser.parse_args()
    print(json.dumps(run(args.export, args.stream, args.output, seed=args.seed,
                         offset=args.offset, threads=args.threads, control=args.control,
                         rescue=args.rescue),
                     allow_nan=False))
