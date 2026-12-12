"""One independent eight-step, last-block CPU update from the P3b export."""
from __future__ import annotations

import argparse
import json
import math
import operator
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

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
UINT64_MAX = (1 << 64) - 1


def checked_u64(value, increment=0):
    """Check in Python integers before any fixed-width addition or cast."""
    value, increment = operator.index(value), operator.index(increment)
    if increment < 0 or not 0 <= value <= UINT64_MAX - increment:
        raise OverflowError("uint64 learning counter out of range")
    return value + increment


class _CPUAdamW:
    """Single-tensor CPU AdamW with persistent, checked uint64 step counts.

    PyTorch's CPU step_t += 1 does not support uint64. Keep the stock FP32
    operation order for moments and parameters, using integer exponents.
    All optimized parameters receive gradients on every step.
    """

    def __init__(self, groups):
        self.param_groups = groups
        self.state = {}
        for group in groups:
            group.setdefault("betas", (0.9, 0.95))
            group.setdefault("weight_decay", 0.01)
            group.setdefault("eps", 1e-8)
            for p in group["params"]:
                self.state[p] = dict(step=torch.zeros((), dtype=torch.uint64), exp_avg=torch.zeros_like(p),
                                     exp_avg_sq=torch.zeros_like(p))

    def zero_grad(self, *, set_to_none):
        for p in self.state:
            p.grad = None

    @torch.no_grad()
    def step(self):
        # Preflight every group before mutating even the first moment.
        steps = {p: checked_u64(s["step"].item(), 1) for p, s in self.state.items()}
        for group in self.param_groups:
            b1, b2 = group["betas"]
            lr, decay = group["lr"], group["weight_decay"]
            for p in group["params"]:
                state, step = self.state[p], steps[p]
                state["step"].fill_(step)
                if decay:
                    p.mul_(1 - lr * decay)
                m, v = state["exp_avg"], state["exp_avg_sq"]
                m.lerp_(p.grad, 1 - b1)
                v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                denom = (v.sqrt() / (1 - b2**step)**0.5).add_(group["eps"])
                p.addcdiv_(m, denom, value=-lr / (1 - b1**step))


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
        if not self.control:
            return _CPUAdamW(groups)
        # The independent stock control only runs eight steps, never persists
        # and needs an addable counter with the same bytes as the live clocks.
        opt = super()._optimizer(groups)
        for group in opt.param_groups:
            for p in group["params"]:
                opt.state[p] = dict(step=torch.zeros((), dtype=torch.int64),
                                    exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))
        return opt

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
        state = [v for p in params for v in self.opt.state[p].values() if v.is_floating_point()]
        if not torch.isfinite(torch.cat([t.detach().flatten() for t in params + state])).all():
            raise FloatingPointError("nonfinite S-W8 parameter or Adam state")


class AnchoredLastBlock(LastBlock):
    """S-W8b. Learn centered row scales downstream of attention."""

    warmup = 2
    # Preserve the sum of squared scheduled rates of eight full trainer
    # steps on the residual outputs. Use half that rate upstream of GELU.
    rate_scale = math.sqrt(STEPS / (STEPS - warmup))

    def __init__(self, model, seed, *, control=False, kernels=None, low_ram=False):
        self.low_ram = low_ram
        self.kernels = kernels
        # Only the low-memory voting control needs S-W18. The dense
        # control stays independent and the persistent path elides votes.
        self.voter = None
        if low_ram and control:
            from update_kernels import UpdateKernels
            try:
                native = UpdateKernels("auto")
            except OSError:
                pass  # Optional native library absent. Use Torch below.
            else:
                if native.backend == "avx512" and hasattr(native.lib, "hm_vote_rows"):
                    self.voter = native
        # The verified loader restores every layer right after construction.
        # Avoid installing a second, temporary copy of all four projections.
        self._restoring = kernels is not None or low_ram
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
        # The low-memory voting replay still computes every NS-3 vote.
        # Use the same AdamW kernel without importing the graph compiler.
        # W10's independent stock-optimizer control checks all three states.
        return _CPUAdamW(active) if self.low_ram else super()._optimizer(active)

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

    def _cast_votes(self, i, gv, eta):
        if (self.voter is None or gv.shape[1] % 16 or max(gv.shape) > 3072
                or self.tau != 64 or train.LOCKED["reset"] != 32):
            return super()._cast_votes(i, gv, eta)
        gamma = 1 - self.margin_scale * (1 - self.gamma)
        return self.voter.tiled_vote(self.bits[i], self.evid[i], gv, self.rng,
                                     gamma, eta * self.eta_mult[i], self.margin_scale)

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
            if self.max_scale_rms is not None:
                # Project the whole vector towards P3b, preserving its direction.
                # init is constant across rows. Both endpoints obey the row clamps.
                radius = self.max_scale_rms * init[0]
                rms = (a - a_base).square().mean().sqrt()
                if rms > radius:
                    a.copy_(torch.lerp(a_base, a, radius / rms))
            b.copy_(b_base - p * (a - a_base)).clamp_(min=-2*a, max=a)
        self.install()


class _FrozenLinear(train.QLinear):
    """One packed, immutable prefix projection. The FP32 workspace is borrowed.

    A shape-only parameter preserves module traversal and probe shapes. It
    cannot accidentally be used as a dense CPU matrix. Only a synchronous
    forward or digest may borrow the buffer, never an autograd graph.
    """

    def __init__(self, k, n, packed, workspace):
        raw, _, _ = packed
        if raw.dtype != np.uint8 or raw.shape != (n, k//8) or not raw.flags.c_contiguous:
            raise ValueError("invalid packed projection")
        with torch.device("meta"):
            super().__init__(k, n, initialize=False)
        self.weight.requires_grad_(False)
        self.packed = packed
        self.workspace = workspace

    @torch.no_grad()
    def materialize(self):
        raw, alpha, beta = self.packed
        weight = self.workspace[:self.weight.numel()].view(self.weight.shape)
        bits = torch.from_numpy(np.unpackbits(raw, axis=1, bitorder="big"))
        return weight.copy_(bits).mul_(alpha[:, None]).add_(beta[:, None])

    def forward(self, x):
        if torch.is_grad_enabled() and (x.requires_grad or self.weight.requires_grad):
            raise RuntimeError("streamed prefix cannot retain weights for backward")
        return torch.nn.functional.linear(x, self.materialize())


def _streaming_model(layers):
    # Construct directly from the packed export. Even temporarily reserving
    # 297 MiB of uninitialized FP32 storage can fail under strict overcommit.
    prefix = iter(layers[:-4])
    workspace = torch.empty(max(raw.size * 8 for raw, _, _ in layers[:-4]))

    def projection(k, n, *, initialize):
        packed = next(prefix, None)
        if packed is None:
            return train.QLinear(k, n, initialize=initialize)
        return _FrozenLinear(k, n, packed, workspace)

    return train.Tiny(init_projections=False, projection_factory=projection)


def load(directory, seed=7, *, control=False, rescue=False, simd=None, lazy_prefix=False, low_ram=False):
    """Fully restore by default. low_ram is for sequential anchored sessions only."""
    return _load(directory, seed, control=control, rescue=rescue, simd=simd,
                 lazy_prefix=lazy_prefix, low_ram=low_ram)


@torch.no_grad()
def _load(directory, seed, *, control, rescue, simd, low_ram, lazy_prefix=False):
    if low_ram and not rescue:
        raise ValueError("low_ram requires the anchored update")
    if simd is not None and (not rescue or control):
        raise ValueError("SIMD requires the anchored S-W8b update without voting")
    kernels = None
    if simd is not None:
        from update_kernels import UpdateKernels
        kernels = UpdateKernels(simd)
    layers, shared, manifest = load_p3b(
        directory, simd=simd is not None and kernels.backend == "avx512")
    # Avoid sampling 85M unused random weights, allocating frozen gradients
    # or retaining unpacked bits.
    model = _streaming_model(layers) if low_ram else train.Tiny(init_projections=False)
    model.load_state_dict(shared, strict=False)
    if simd is not None:
        kernels.allocate_projections(model.qlinears()[-4:] if low_ram else model.qlinears())
    if rescue:
        update = AnchoredLastBlock(model, seed, control=control, low_ram=low_ram,
                                   kernels=kernels)
    else:
        update = LastBlock(model, seed, control=control)
    for i, (layer, (raw, alpha, beta)) in enumerate(zip(model.qlinears(), layers, strict=True)):
        if i < 44 and low_ram:
            continue
        if i < 44 and simd is not None:
            # Block zero supplies the dense oracle for every projection shape.
            # Opt-in SIMD sessions can keep blocks 1..10 packed until dense use.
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


def windows(data):
    """Consecutive 128-target sequences, sharing only the boundary byte."""
    if len(data) != TARGETS + 1:
        raise ValueError(f"expected exactly {TARGETS + 1} bytes")
    ids = torch.tensor(list(data), dtype=torch.long)
    return ids[:-1].view(STEPS, WIDTH), ids[1:].view(STEPS, WIDTH)


def adapt_window(model, update, x, y, *, prefix=None, rope=None):
    if prefix is None:
        loss, _, update.margin_scale = train.chunked_margin_gated_loss(model, x, y)
    else:
        hidden = model.lnf(model.blocks[-1](prefix, rope, project=update.kernels.project))
        loss, _, update.margin_scale = train.margin_loss_from_hidden(model, hidden, y)
    value = loss.item()
    if not math.isfinite(value):
        raise FloatingPointError("nonfinite S-W8 loss")
    update.step(loss, done=update.step_n / STEPS)
    return value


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


def adapt_windows(model, update, x, y, *, observe=None):
    """Use W10's batched frozen prefix only for complete sessions."""
    kernels = getattr(update, "kernels", None)
    prefix, rope = None, None
    if (len(x) == STEPS and kernels is not None and kernels.fast_prefix
            and model.d == 768 and model.heads == 12):
        prefix, rope = _prefix(model, x, kernels)
    losses = []
    for i in range(len(x)):
        h = None if prefix is None else prefix[i:i+1]
        losses.append(adapt_window(model, update, x[i:i+1], y[i:i+1], prefix=h, rope=rope))
        if observe is not None:
            observe(model, update)
    return losses


def adapt(model, update, data, *, observe=None):
    return adapt_windows(model, update, *windows(data), observe=observe)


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
                                    simd=simd, low_ram=rescue)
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
