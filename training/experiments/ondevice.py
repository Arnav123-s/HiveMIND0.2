"""Independent eight-step CPU updates from P3b, last block or all projections."""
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

    def __init__(self, model, seed, *, control=False, kernels=None):
        self.kernels = kernels
        # The verified loader restores every layer right after construction.
        # Avoid installing a second, temporary copy of all four projections.
        self._restoring = kernels is not None
        super().__init__(model, seed, control=control)
        self._restoring = False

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

    def begin(self):
        # At construction the bits are placeholders. Anchor to the restored
        # checkpoint before the first backward in either arm.
        if self.step_n == 0:
            self.rates = [group["lr"] for group in self.opt.param_groups]
            self.anchors = [(bits.float().mean(1), a.detach().clone(), b.detach().clone())
                            for bits, a, b in zip(self.bits[1:], self.alpha[1:], self.beta[1:], strict=True)]
        super().begin()

    def _row_gradients(self, i, g):
        if i == 0:
            return
        density, _, _ = self.anchors[i-1]
        # dW/dα = B - density. Center before Adam normalizes the gradients.
        masked = ((g * self.bits[i]).sum(1) if self.kernels is None
                  else self.kernels.masked_sum(self.bits[i], g))
        self.alpha[i].grad = masked - density * g.sum(1)

    @torch.no_grad()
    def install(self):
        if self._restoring:
            return
        if self.kernels is None:
            return super().install()
        for i, layer in enumerate(self.layers):
            self.kernels.install(self.bits[i], self.alpha[i], self.beta[i], layer.weight)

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
            b.copy_(b_base - p * (a - a_base)).clamp_(min=-2*a, max=a)
        self.install()


def load(directory, seed=7, *, control=False, rescue=False, simd=None):
    """Return a fully restored model for inspection, replay or adaptation."""
    return _load(directory, seed, control=control, rescue=rescue, simd=simd, lazy_prefix=False)


@torch.no_grad()
def _load(directory, seed, *, control, rescue, simd, lazy_prefix):
    if simd is not None and (not rescue or control):
        raise ValueError("SIMD requires the anchored S-W8b update without voting")
    if simd is not None:
        from update_kernels import UpdateKernels
        kernels = UpdateKernels(simd)
    layers, shared, manifest = load_p3b(
        directory, simd=simd is not None and kernels.backend == "avx512")
    # Avoid sampling 85M unused random weights, allocating frozen gradients
    # or retaining unpacked bits.
    model = train.Tiny(init_projections=False)
    if simd is not None:
        kernels.allocate_projections(model.qlinears())
        update = AnchoredLastBlock(model, seed, kernels=kernels)
    else:
        update = (AnchoredLastBlock if rescue else LastBlock)(model, seed, control=control)
    model.load_state_dict(shared, strict=False)
    for i, (layer, (raw, alpha, beta)) in enumerate(zip(model.qlinears(), layers, strict=True)):
        if i < 44 and simd is not None:
            # Block zero supplies the dense oracle for every projection shape.
            # Only the private one-shot run may keep blocks 1..10 packed.
            kernels.install_frozen(layer, raw, alpha, beta, defer=lazy_prefix and i >= 4)
            continue
        bits = torch.from_numpy(np.unpackbits(raw, axis=1, bitorder="big"))
        if i < 44:
            layer.weight.copy_(bits).mul_(alpha[:, None]).add_(beta[:, None])
        else:
            update.bits[i-44].copy_(bits)
            update.alpha[i-44].copy_(alpha)
            update.beta[i-44].copy_(beta)
    update.install()
    return model, update, manifest


class FullModel(train.BiVote):
    """Eight CPU steps on every binary projection. Shared FP32 tensors stay fixed."""

    warmup = AnchoredLastBlock.warmup
    rate_scale = AnchoredLastBlock.rate_scale / 32
    initial_governor = 0.5

    # One power-of-two radius just above six nominal residual updates
    # (6 * .015 * sqrt(8/6) / 32). Binary RMS squared is Hamming fraction.
    radius = 1 / 256

    def __init__(self, model, seed, kernels, *, dense=False, continual=False):
        self.continual = continual
        self.base_bits = []
        if __package__:
            from .subspace_ns3 import Projections
        else:
            from subspace_ns3 import Projections
        self.seed = seed
        self.project = Projections(kernels, dense)
        self.kernels = kernels
        self.records = []
        self.anchors = []
        model.requires_grad_(False)
        for layer in model.qlinears():
            layer.requires_grad_(True)
        super().__init__(model, total_steps=STEPS, seed=seed)
        self.eta_mult = [self.initial_governor] * len(self.layers)
        self.rates = [g["lr"] for g in self.opt.param_groups]

    def _initial_state(self, weight, gen):
        return torch.empty_like(weight, dtype=torch.uint8), torch.zeros_like(weight, dtype=torch.int8)

    def _optimizer(self, groups):
        for i, group in enumerate(groups[1:]):
            # Optimize the constrained row directly, including every QKV.
            self.beta[i].requires_grad_(False)
            group["params"] = [self.alpha[i]]
            group["lr"] *= self.rate_scale * (0.5 if i % 4 in (0, 2) else 1.)
        return _CPUAdamW(groups[1:])

    @torch.no_grad()
    def restore_base(self, layers):
        self.density = []
        for i, (layer, (raw, a, b)) in enumerate(zip(self.layers, layers, strict=True)):
            bits = torch.from_numpy(np.unpackbits(raw, axis=1, bitorder="big"))
            if bits.shape != layer.weight.shape:
                raise ValueError("wrong projection shape")
            self.bits[i] = bits
            if self.continual:
                self.base_bits.append(bits.clone())
            self.alpha[i].copy_(a)
            self.beta[i].copy_(b)
            p = bits.float().mean(1)
            self.density.append(p)
            self.anchors.append((p, a.clone(), b.clone()))
        self.install()

    @torch.no_grad()
    def install(self):
        if not self.anchors:  # BiVote.__init__ precedes restore_base.
            return
        for layer, bits, a, b in zip(self.layers, self.bits, self.alpha, self.beta, strict=True):
            self.kernels.install(bits, a, b, layer.weight)

    def _row_gradients(self, i, g):
        start = time.perf_counter()
        masked = self.kernels.masked_sum(self.bits[i], g)
        self.alpha[i].grad = masked - self.density[i] * g.sum(1)
        self.row_s += time.perf_counter() - start

    def _cast_votes(self, i, gv, eta):
        if self.kernels.backend != "avx512":
            return super()._cast_votes(i, gv, eta)
        if self.tau != 64 or train.LOCKED["reset"] != 32:
            raise ValueError("unexpected S-W12 thresholds")
        rms = gv.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
        random = torch.rand(gv.shape, generator=self.rng, device=gv.device)
        gamma = 1 - self.margin_scale * (1 - self.gamma)
        return self.kernels.vote(self.bits[i], self.evid[i], gv.contiguous(), rms, random,
                                 gamma, eta * self.eta_mult[i], self.margin_scale)

    def _orthogonalize(self, i, g):
        start = time.perf_counter()
        vote = self.project.vote(self.layers[i], g)
        if not torch.isfinite(vote.norm()):
            raise FloatingPointError("nonfinite NS-3 vote")
        self.ns_s += time.perf_counter() - start
        return vote

    @torch.no_grad()
    def _bound_displacement(self, i, a0):
        """Project the completed session around P3b before recentering rows."""
        a = self.alpha[i]
        delta = a - a0
        limit = self.radius * self.alpha_0[i][0]
        rms = delta.square().mean().sqrt()
        if rms > limit:
            a.copy_(a0 + delta * (limit / rms))

        bits, base = self.bits[i].view(-1), self.base_bits[i].view(-1)
        changed = torch.nonzero(bits != base, as_tuple=True)[0]
        budget = int(bits.numel() * self.radius**2)
        if changed.numel() > budget:
            # Permit replacement. Prefer current signed evidence, breaking
            # ties by flat index. Do not credit a rejected flip next time.
            evidence = self.evid[i].view(-1)
            votes = evidence[changed].int()
            support = torch.where(bits[changed].bool(), votes, -votes)
            order = torch.argsort(support, descending=True, stable=True)
            revert = changed[order[budget:]]
            bits[revert] = base[revert]
            evidence[revert] = 0

    @torch.no_grad()
    def _adam_install(self):
        self.voted = time.perf_counter()
        warming = self.step_n <= self.warmup
        for group, rate in zip(self.opt.param_groups, self.rates, strict=True):
            group["lr"] = 0. if warming else rate
        self.opt.step()
        if warming and self.flips:
            raise RuntimeError("unexpected flip during warmup")
        if not warming:
            lo, hi = train.LOCKED["alpha_clamp"]
            for i, (p0, a0, b0) in enumerate(self.anchors):
                a, b, init = self.alpha[i], self.beta[i], self.alpha_0[i]
                if self.continual and self.step_n == STEPS:
                    self._bound_displacement(i, a0)
                # Recompute the density AFTER voting. The anchor remains P3b's
                # original row mean, even after a flip or a checkpoint restart.
                p = self.density[i] = self.bits[i].float().mean(1)
                mean = b0 + p0 * a0
                floor = torch.maximum(mean / (1 + p), -mean / (2 - p))
                a.clamp_(min=torch.maximum(floor, lo * init), max=hi * init)
                b.copy_(b0 + (p0 - p) * a0 - p * (a - a0)).clamp_(min=-2*a, max=a)
            self.install()
        state = [v for s in self.opt.state.values() for v in s.values()]
        values = [*self.alpha, *self.beta, *state]
        if not torch.isfinite(torch.cat([t.flatten() for t in values])).all():
            raise FloatingPointError("nonfinite S-W12 parameter or moment")

    def advance(self, x, y):
        """One margin-gated update, including real stochastic BiVote on all bits."""
        start = time.perf_counter()
        if self.step_n >= STEPS or x.shape != (1, WIDTH) or y.shape != x.shape:
            raise ValueError("expected one of eight 1x128 S-W12 steps")
        self.begin()
        h = self.model.tok(x)
        rope = train.rotary_tables(WIDTH, self.model.d // self.model.heads, x.device)
        for block in self.model.blocks:
            h = block(h, rope, project=self.project)
        loss, _, self.margin_scale = train.margin_loss_from_hidden(self.model, self.model.lnf(h), y)
        if not math.isfinite(loss.item()) or not 0 <= self.margin_scale <= 1:
            raise FloatingPointError("invalid S-W12 loss or compensation")
        loss.backward()
        if any(q.weight.grad is None for q in self.layers):
            raise RuntimeError("missing projection gradient")
        self.ns_s = self.row_s = 0.
        flips = self.flips
        backward = time.perf_counter()
        self.finish(done=self.step_n / STEPS)
        end = time.perf_counter()
        self.records.append(dict(
            step=self.step_n, loss=loss.item(), margin_scale=self.margin_scale,
            gradients=len(self.layers), flips=self.flips-flips,
            forward_backward_s=backward-start, ns3_s=self.ns_s, row_s=self.row_s,
            voting_s=self.voted-backward-self.ns_s-self.row_s,
            adam_install_s=end-self.voted, wall_s=end-start))


@torch.no_grad()
def load_full(directory, seed, *, simd="auto", dense=False, continual=False):
    """Fresh P3b and CPU-only optimizer state. No generator from pretraining."""
    from update_kernels import UpdateKernels
    kernels = UpdateKernels(simd)
    layers, shared, manifest = load_p3b(directory, simd=kernels.backend == "avx512")
    model = train.Tiny(init_projections=False)
    kernels.allocate_projections(model.qlinears())
    update = FullModel(model, seed, kernels, dense=dense, continual=continual)
    model.load_state_dict(shared, strict=False)
    update.restore_base(layers)
    return update, manifest


def windows(data):
    """Consecutive 128-target sequences, sharing only the boundary byte."""
    if len(data) != TARGETS + 1:
        raise ValueError(f"expected exactly {TARGETS + 1} bytes")
    ids = torch.tensor(list(data), dtype=torch.long)
    return ids[:-1].view(STEPS, WIDTH), ids[1:].view(STEPS, WIDTH)


@torch.no_grad()
def _prefix(model, x, kernels):
    # All eight windows are independent up to block 11. Do this work once
    # per session, inside the clock. Never cache inputs between sessions.
    rope = train.rotary_tables(WIDTH, model.d // model.heads, x.device)
    h = model.tok(x)
    for i, block in enumerate(model.blocks[:-1]):
        out = block(h, rope, project=kernels.project)
        if not kernels.fast_prefix or (i == 0 and not torch.equal(
                block(h[:1], rope).view(torch.int32), out[:1].view(torch.int32))):
            # A different BLAS panel order or attention implementation.
            # Discard all tentative work before computing even the first loss.
            kernels.fast_prefix = False
            return None, None
        h = out
    return h, rope


def adapt(model, update, data, *, observe=None):
    x, y = windows(data)
    kernels = getattr(update, "kernels", None)
    prefix, rope = None, None
    if kernels is not None and kernels.fast_prefix and model.d == 768 and model.heads == 12:
        prefix, rope = _prefix(model, x, kernels)
    losses = []
    for i in range(STEPS):
        if prefix is None:
            loss, _, update.margin_scale = train.chunked_margin_gated_loss(
                model, x[i:i+1], y[i:i+1])
        else:
            hidden = model.lnf(model.blocks[-1](prefix[i:i+1], rope, project=kernels.project))
            loss, _, update.margin_scale = train.margin_loss_from_hidden(model, hidden, y[i:i+1])
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("nonfinite S-W8 loss")
        update.step(loss, done=i/STEPS)
        losses.append(value)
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


def run(directory, stream, output, *, seed=7, offset=0, threads=4, control=False, rescue=False, simd=None):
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
    model, update, manifest = _load(directory, seed, control=control, rescue=rescue,
                                    simd=simd, lazy_prefix=True)
    ready = time.perf_counter()
    losses = adapt(model, update, data)
    trained = time.perf_counter()
    save(output, update, manifest)
    end = time.perf_counter()
    return dict(seed=seed, offset=offset, threads=threads, control=control, rescue=rescue, steps=STEPS,
                backend=update.kernels.backend if simd is not None else None,
                native_prefix=simd is not None and update.kernels.fast_prefix,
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
    parser.add_argument("--simd", choices=["auto", "scalar", "avx512", "avx2", "neon"],
                        help="S-W10 FP32 update backend (requires --rescue)")
    args = parser.parse_args()
    print(json.dumps(run(args.export, args.stream, args.output, seed=args.seed,
                         offset=args.offset, threads=args.threads, control=args.control,
                         rescue=args.rescue, simd=args.simd),
                     allow_nan=False))
