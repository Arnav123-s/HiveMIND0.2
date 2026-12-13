"""Binary chassis for run_binary_chassis.py: the from-scratch {0,1} network and its
locked shipping trainer (imported there as ``import train as CH``).

The original 140 KB ternary chassis (``bitnet-lab/train.py``) was never supplied to
this repository. This file is the binary variant written to the interface the
runner calls, and nothing more:

    CH.VOCAB, CH.CTX, CH.EASE         module settings the runner writes
    CH.Tiny(layers=, dim=, rotary=)   the decoder; .next_piece(x) -> logits
    CH.chunked_ce_loss(model, x, y)   mean next-byte cross-entropy
    CH.BiVote(model, lr=, gamma=, tau=, route_d=)
        .step(loss, done)  .layers  .state_bytes()  .flips  .balance()

The trainer is the shipping stack, locked: micro_lab ``bin-muonbivote`` (BiVote-8,
NS-3 orthogonalized votes) with the alpha/beta recalibration ON
(micro_lab ``alpha_beta_adamw=True``, PR #31, on top of the per-step gradient fix,
PR #29), gamma 0.98, tau 64. Route A weights W = alpha * B + beta, B in {0, 1}.
There is no PWM preview anywhere: it was proven harmful and dropped. Route D is
not available.

Its update matches micro_lab's BiVote(ortho=True, alpha_beta_adamw=True) exactly
(same arithmetic in the same order, same RNG draws on CPU);
tests/test_binary_train.py holds a golden digest taken from that reference.
Two storage changes do not change any value: the evidence counter is held as
int8 (micro_lab: int16, always clamped to [-127, 127]) and the bits as uint8
(micro_lab: float 0/1).

Model: micro_lab's Tiny (pre-LayerNorm, bias-free Q/K/V, proj and 4x GELU FFN
projections, tied byte embedding/head), with rotary positions in place of the
learned position table when ``rotary=True`` (the full-scale setting), and the
embedding drawn at std dim^-0.5 instead of 1 so the first loss is near ln 256.
There is no activation quantization: micro_lab has none.

Data: ``fineweb_bytes`` streams FineWeb-Edu sample-10BT in its published order
(no shuffle); ``SequentialBatches`` reads the train region front to back with no
shuffle, each byte predicted once per pass.
"""
import argparse
import json
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB, CTX = 256, 512
# The runner ramps EASE[0] 0 -> 1 over the first half. In the ternary chassis it
# blends a straight-through quantizer; Route A weights are installed exactly on
# grid, so the blend is the identity and nothing here reads it.
EASE = [1.0]

# Locked shipping configuration (micro_lab bin-muonbivote + alpha_beta_adamw).
LOCKED = {"gamma": 0.98, "tau": 64, "eta0": 12.0, "eta_min": 1.5, "ns_steps": 3,
          "lr_shared": 1e-3, "ab_lr_scale": 0.015, "ab_betas": (0.9, 0.99),
          "alpha_clamp": (0.05, 8.0), "reset": 32, "seed": 7}


# ---------------------------------------------------------------- model
class QLinear(nn.Module):
    """A bias-free projection whose weight the trainer overwrites with W = alpha*B + beta."""

    def __init__(self, d_in, d_out):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        nn.init.normal_(self.weight, std=d_in ** -0.5)
        self.fp16_matmul = False
        self.precision_audit = None

    def forward(self, x):
        if self.fp16_matmul and self.training:
            from fp16_matmul import linear_fp16
            return linear_fp16(x, self.weight, self.precision_audit)
        return F.linear(x, self.weight, None)


def rotary_tables(T, head_dim, device, base=10000.0):
    half = head_dim // 2
    inv = 1.0 / (base ** (torch.arange(half, device=device, dtype=torch.float32) / half))
    ang = torch.arange(T, device=device, dtype=torch.float32)[:, None] * inv[None, :]
    return ang.cos(), ang.sin()


def apply_rotary(x, cos, sin):
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Block(nn.Module):
    def __init__(self, d, heads, rotary):
        super().__init__()
        if d % heads or (rotary and (d // heads) % 2):
            raise ValueError(f"dim {d} does not split into {heads} heads for rotary")
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = QLinear(d, 3 * d)
        self.proj = QLinear(d, d)
        self.fc1 = QLinear(d, 4 * d)
        self.fc2 = QLinear(4 * d, d)
        self.heads, self.d, self.rotary = heads, d, rotary

    def forward(self, x, rope=None):
        B, T, d = x.shape
        hd = d // self.heads
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.heads, hd)
        fused_rotary = self.rotary and self.training and getattr(self.qkv, "t4_v3", False)
        if fused_rotary:
            from w26_rotary import rotary_qkv
            q, k, v = rotary_qkv(qkv, *rope)
        elif getattr(self.qkv, "t4_v2", False) and self.training:
            # A single stacked gradient instead of three scatter/add passes.
            q, k, v = (t.transpose(1, 2) for t in qkv.unbind(2))
        else:
            q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
        if self.rotary and not fused_rotary:
            q, k = apply_rotary(q, *rope), apply_rotary(k, *rope)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(h.transpose(1, 2).reshape(B, T, d))
        return x + self.fc2(F.gelu(self.fc1(self.ln2(x))))


class Tiny(nn.Module):
    """Byte-level decoder. Full scale: Tiny(layers=12, dim=768, rotary=True) with
    VOCAB 256, CTX 512 -> 84,934,656 binary linear weights. Heads default to
    max(4, dim // 64): 4 at dim 64 (micro_lab), 12 at 768, 17 at 1088.

    The tied byte embedding starts at std ``emb_std`` (default dim ** -0.5) so the
    first logits are near uniform (loss ~ ln 256). micro_lab's Tiny keeps PyTorch's
    N(0, 1) embedding, whose tied logits grow with sqrt(dim): first loss ~38 nats
    at dim 64 but ~233 at dim 768. Pass emb_std=1.0 for micro_lab's init."""

    def __init__(self, layers=12, dim=768, heads=None, rotary=True, emb_std=None):
        super().__init__()
        heads = heads or max(4, dim // 64)
        self.ctx, self.rotary, self.d, self.heads = CTX, rotary, dim, heads
        self.tok = nn.Embedding(VOCAB, dim)
        nn.init.normal_(self.tok.weight, std=dim ** -0.5 if emb_std is None else emb_std)
        self.pos = None if rotary else nn.Embedding(CTX, dim)
        self.blocks = nn.ModuleList(Block(dim, heads, rotary) for _ in range(layers))
        self.lnf = nn.LayerNorm(dim)

    def hidden(self, x):
        T = x.shape[1]
        if T > self.ctx:
            raise ValueError(f"sequence {T} longer than context {self.ctx}")
        h = self.tok(x)
        rope = None
        if self.rotary:
            rope = rotary_tables(T, self.d // self.heads, x.device)
        else:
            h = h + self.pos(torch.arange(T, device=x.device)[None, :])
        for b in self.blocks:
            h = b(h, rope)
        return self.lnf(h)

    def forward(self, x):
        return F.linear(self.hidden(x), self.tok.weight)

    next_piece = forward

    def qlinears(self):
        return [m for m in self.modules() if isinstance(m, QLinear)]


def chunked_ce_loss(model, x, y, chunk=8192):
    """Mean next-byte cross-entropy over targets != -100, the tied head applied
    a chunk of positions at a time (equal to F.cross_entropy on full logits)."""
    h = model.hidden(x).reshape(-1, model.d)
    y = y.reshape(-1)
    total = h.new_zeros(())
    for s in range(0, h.shape[0], chunk):
        total = total + F.cross_entropy(F.linear(h[s:s + chunk], model.tok.weight),
                                        y[s:s + chunk], ignore_index=-100, reduction="sum")
    return total / (y != -100).sum().clamp(min=1)


def chunked_margin_gated_loss(model, x, y, chunk=8192, *, device_stats=False):
    """Detached next-byte margin gates, normalized by supervised token count.

    Port of micro_lab._margin_gated_loss at a90dd07, retaining the chassis'
    chunked head. Gate mass and compensation are computed across all chunks.
    """
    h = model.hidden(x).reshape(-1, model.d)
    y = y.reshape(-1)
    total = h.new_zeros(())
    mass = h.new_zeros(())
    count = (y != -100).sum().clamp(min=1)
    M_lo, M_hi, eps, rho_0, s_min = 2.0, 5.0, 0.05, 0.25, 0.35
    for s in range(0, h.shape[0], chunk):
        logits = F.linear(h[s:s + chunk], model.tok.weight)
        targets = y[s:s + chunk]
        with torch.no_grad():
            supervised = targets != -100
            safe = targets.masked_fill(~supervised, 0)
            true_logits = logits.gather(1, safe[:, None]).squeeze(1)
            other_logits = logits.detach().clone()
            other_logits.scatter_(1, safe[:, None], -torch.inf)
            margin = true_logits - other_logits.amax(dim=1)
            gates = eps + (1 - eps) * ((M_hi - margin) / (M_hi - M_lo)).clamp(0, 1)
            gates = gates.masked_fill(~supervised, 0)
            mass = mass + gates.sum()
        total = total + (gates * F.cross_entropy(
            logits, targets, ignore_index=-100, reduction="none")).sum()
    ratio = mass / count
    if device_stats:
        # The baseline rounds the reduction at its native precision, then uses
        # Python doubles. min(1.0, NaN) also returns 1.0 in that order.
        rho = ratio.double().nan_to_num(nan=1.0).clamp(eps, 1.0)
        return total / count, rho, (rho / rho_0).clamp(s_min, 1.0)
    rho_t = max(eps, min(1.0, ratio.item()))
    s_t = max(s_min, min(1.0, rho_t / rho_0))
    return total / count, rho_t, s_t


# ---------------------------------------------------------------- trainer
def ns3(g, steps=3, *, fp16_matmul=False, audit=None):
    """Newton-Schulz orthogonalization (Muon NS-3, Keller Jordan coefficients),
    identical to micro_lab.ns3 when the optional FP16 GEMMs are disabled."""
    a, b, c = 3.4445, -4.7750, 2.0315
    norm = g.norm()
    if audit is not None:
        audit.record("ns3_norm", norm)
    x = g / (norm + 1e-8)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    if fp16_matmul:
        from fp16_matmul import half_operand, mm_fp32
        for _ in range(steps):
            x16 = half_operand(x, audit)
            A = mm_fp32(x16, x16.T)
            A16 = half_operand(A, audit)
            B = b * A + c * mm_fp32(A16, A16)
            x = a * x + mm_fp32(half_operand(B, audit), x16)
    else:
        for _ in range(steps):
            A = x @ x.T
            B = b * A + c * (A @ A)
            x = a * x + B @ x
    if audit is not None:
        audit.record("ns3_result", x)
    return x.T if transposed else x


def ns3_batched(g, steps=3):
    """Independent FP32 NS-3 for a stack of same-shape matrices."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.flatten(1).norm(dim=1)[:, None, None] + 1e-8)
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-2, -1)
    for _ in range(steps):
        A = x @ x.transpose(-2, -1)
        B = b * A + c * (A @ A)
        x = a * x + B @ x
    return x.transpose(-2, -1) if transposed else x


class BiVote:
    """BiVote-8 on Route A weights W = alpha * B + beta, B in {0, 1}: the locked
    shipping trainer (micro_lab bin-muonbivote, alpha_beta_adamw=True).

    Per step, per binary layer, with g = dL/dW from this step only:
      alpha.grad = sum_j g * B, beta.grad = sum_j g       (raw gradient)
      v = NS3(g); gt = clip(-v / rowRMS(v), -3, 3)         (NS-3 always on)
      e = SR(gamma * e + eta * mult * gt) clamped to [-127, 127], int8
      Schmitt flips at +-tau, reset to +-32; flip governor per layer
      eta 12 -> 1.5 over the run.
    alpha/beta: physical (not log) AdamW, one group per layer, lr 0.015 * alpha_0,
    weight decay 0, betas (0.9, 0.99), eps 1e-8; after each step alpha is clamped to
    [0.05, 8] * alpha_0 and beta to [-2 alpha, alpha]. Shared (non-binary) parameters:
    AdamW lr ``lr``, betas (0.9, 0.95). No PWM preview, no Route D.

    The anneal runs over ``total_steps`` when given (micro_lab), otherwise over the
    run fraction ``done`` the caller passes (the wall-clock runner)."""

    def __init__(self, model, lr=1e-3, gamma=LOCKED["gamma"], tau=LOCKED["tau"],
                 route_d=False, total_steps=None, eta0=LOCKED["eta0"],
                 eta_min=LOCKED["eta_min"], seed=LOCKED["seed"], fast=False, *,
                 fast_sync=False, fast_ns3=False, device_stats=False, tensor_cores=False,
                 t4_v2=False, t4_v3=False):
        if route_d:
            raise ValueError("Route D is not part of the locked binary trainer")
        self.model = model
        self.fast_sync = fast or fast_sync
        self.fast_ns3 = fast or fast_ns3
        self.device_stats = device_stats
        if device_stats and self.fast_sync:
            raise ValueError("device_stats and fast_sync select different governors")
        self.gamma, self.tau, self.eta0, self.eta_min = gamma, int(tau), eta0, eta_min
        self.total, self.step_n = total_steps, 0
        self.layers = model.qlinears()
        if t4_v2 and t4_v3:
            raise ValueError("Select only one T4 version")
        self.t4_v3 = t4_v3
        t4_v2 = t4_v2 or t4_v3  # V3 retains W22's casting, voting and installation.
        self.t4_v2 = t4_v2
        if t4_v2 and not (tensor_cores and device_stats and self.layers):
            raise ValueError("T4 training requires tensor_cores, device_stats and binary layers")
        self.tensor_cores = tensor_cores
        self.precision_audit = None
        if tensor_cores:
            if self.fast_ns3:
                raise ValueError("tensor_cores uses per-layer NS-3; fast_ns3 is a separate arm")
            from fp16_matmul import enable_fp16_matmul
            enable_fp16_matmul(next(model.parameters()).device)
        own = {id(m.weight) for m in self.layers}
        self.bits, self.alpha, self.alpha_0, self.beta, self.evid = [], [], [], [], []
        self.eta_mult = []
        self._flips = 0
        self.margin_scale = None  # opt-in per-step compensation
        gen = torch.Generator().manual_seed(seed)  # CPU draws: device-independent init
        with torch.no_grad():
            for m in self.layers:
                w0 = m.weight.data
                rows, n = w0.shape
                a0 = torch.full((rows,), math.log(2.0 / math.sqrt(n)), device=w0.device).exp()
                self.alpha_0.append(a0)
                self.alpha.append(nn.Parameter(a0.clone()))
                self.beta.append(nn.Parameter(
                    torch.full((rows,), -1.0 / math.sqrt(n), device=w0.device)))
                self.bits.append((w0 > 0).to(torch.uint8))
                self.evid.append(torch.randint(-32, 33, w0.shape, dtype=torch.int16,
                                               generator=gen).to(torch.int8).to(w0.device, non_blocking=device_stats))
                self.eta_mult.append(1.0)
        shared = [p for p in model.parameters() if id(p) not in own]
        # Every row of a layer starts at the same fan-in scale.
        groups = [{"params": shared, "lr": lr}]
        if device_stats and self.layers:
            dev = self.layers[0].weight.device
            self.eta_mult = torch.ones(len(self.layers), device=dev, dtype=torch.float64)
            self._sizes = torch.tensor([b.numel() for b in self.bits], device=dev)
            self._flips = torch.zeros((), dtype=torch.int64, device=dev)
            initial_scales = torch.stack([a[0] for a in self.alpha_0]).tolist()
        else:
            initial_scales = [a[0].item() for a in self.alpha_0]
        # In V3 group only calibration parameters with exactly equal learning
        # rates. AdamW still tracks separate steps and moments per tensor.
        calibration = {}
        for a, b, scale in zip(self.alpha, self.beta, initial_scales):
            if t4_v3 and scale in calibration:
                calibration[scale].extend((a, b))
                continue
            groups.append({"params": [a, b], "lr": LOCKED["ab_lr_scale"] * scale,
                           "weight_decay": 0.0, "betas": LOCKED["ab_betas"], "eps": 1e-8})
            if t4_v3:
                calibration[scale] = groups[-1]["params"]
        if t4_v3:
            lo, hi = LOCKED["alpha_clamp"]
            self._alpha_min = [lo * a0 for a0 in self.alpha_0]
            self._alpha_max = [hi * a0 for a0 in self.alpha_0]
        self.opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
        dev = self.layers[0].weight.device if self.layers else torch.device("cpu")
        self.rng = torch.Generator(device=dev).manual_seed(seed + 1)
        if t4_v2:
            from w22_kernels import FusedAudit
            from w22_vote import install, vote
            self._install, self._vote = install, vote
            if t4_v3:
                from w26_kernels import PreparedAudit
                self.precision_audit = PreparedAudit(self)
            else:
                self.precision_audit = FusedAudit(self)
        elif self.tensor_cores:
            from fp16_matmul import StepAudit
            self.precision_audit = StepAudit(self)
        for m in self.layers:
            m.t4_v2 = t4_v2
            m.t4_v3 = t4_v3
            m.fp16_matmul = tensor_cores
            m.precision_audit = self.precision_audit
        self.install()

    def install(self):
        with torch.no_grad():
            for i, m in enumerate(self.layers):
                if self.t4_v2:
                    self._install(self.bits[i], self.alpha[i], self.beta[i], m.weight)
                    continue
                b = self.bits[i].to(m.weight.dtype)
                m.weight.data.copy_(self.alpha[i][:, None] * b + self.beta[i][:, None])

    def begin(self):
        self.opt.zero_grad(set_to_none=True)
        # Binary weights are not owned by AdamW: clear their gradients too (PR #29).
        self.model.zero_grad(set_to_none=True)

    def step(self, loss, done=0.0):
        """Runner entry point: one update from this step's loss alone."""
        if self.tensor_cores:
            from fp16_matmul import LOSS_SCALE
            self.precision_audit.update(self, loss, done, scale=LOSS_SCALE)
        else:
            self.begin()
            loss.backward()
            self.finish(done=done)

    def finish(self, model=None, done=0.0):
        self.step_n += 1
        frac = min(1.0, self.step_n / self.total) if self.total else min(1.0, max(0.0, done))
        eta = self.eta0 + (self.eta_min - self.eta0) * frac
        lo, hi = LOCKED["alpha_clamp"]
        R = LOCKED["reset"]
        # Backward is complete; state and NS-3 polynomial arithmetic stay FP32.
        with torch.no_grad():
            if self.fast_ns3:
                groups = {}
                for i, m in enumerate(self.layers):
                    if m.weight.grad is not None:
                        groups.setdefault(m.weight.shape, []).append(i)
                votes = {}
                for indices in groups.values():
                    stacked = torch.stack([self.layers[i].weight.grad.float() for i in indices])
                    votes.update(zip(indices, ns3_batched(stacked, LOCKED["ns_steps"]).unbind()))
                    del stacked
            if self.fast_sync or self.device_stats:
                counts, active = [], []
            if self.device_stats and self.layers:
                # Scalar products round in binary64 before entering FP32 tensor math.
                eta_by_layer = eta * self.eta_mult
            scale = self.margin_scale
            if scale is not None:
                gamma_t = 1 - scale * (1 - self.gamma)
            for i, m in enumerate(self.layers):
                g = m.weight.grad
                if g is None:
                    continue
                st = self.bits[i]
                if self.t4_v3:
                    self.alpha[i].grad, gv = self.precision_audit.scale_grad_and_vote_direction(
                        g, st, LOCKED["ns_steps"])
                    self.beta[i].grad = g.sum(dim=1)
                else:
                    inst = st.to(g.dtype)  # bits used in this step's forward
                    self.alpha[i].grad = (g * inst).sum(dim=1)
                    self.beta[i].grad = g.sum(dim=1)
                    if self.t4_v2:
                        gv = self.precision_audit.ns3(g, LOCKED["ns_steps"])
                    elif self.tensor_cores:
                        gv = ns3(g, LOCKED["ns_steps"], fp16_matmul=True,
                                 audit=self.precision_audit)
                    else:
                        gv = votes.pop(i) if self.fast_ns3 else ns3(g, LOCKED["ns_steps"])
                rms = gv.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
                eta_i = eta_by_layer[i] if self.device_stats else eta * self.eta_mult[i]
                if self.t4_v2:
                    # Retain the original single PyTorch draw per active layer.
                    draw = torch.rand(st.shape, generator=self.rng, device=st.device)
                    self.bits[i], self.evid[i], nf = self._vote(
                        st, self.evid[i], gv, rms, draw, self.gamma if scale is None else gamma_t,
                        eta_i, scale, self.tau, R, self.precision_audit.vote_flags)
                    self.precision_audit.votes += 1
                    counts.append(nf)
                    active.append(i)
                    continue
                gt = (-gv / rms).clamp(-3, 3)
                if scale is None:
                    val = self.gamma * self.evid[i].float() + eta_i * gt
                else:
                    # After NS-3 and clipping, slow the leak and scale the vote together.
                    val = gamma_t * self.evid[i].float() + eta_i * (gt * scale)
                if self.precision_audit is not None:
                    self.precision_audit.record("vote_before_int8", val)
                fl = torch.floor(val)
                sr = fl + (torch.rand(val.shape, generator=self.rng, device=val.device)
                           < (val - fl)).float()
                e = sr.clamp(-127, 127).to(torch.int8)
                up = (st == 0) & (e >= self.tau)
                dn = (st == 1) & (e <= -self.tau)
                self.bits[i] = torch.where(up, torch.ones_like(st),
                                           torch.where(dn, torch.zeros_like(st), st))
                e = torch.where(up, torch.full_like(e, R), torch.where(dn, torch.full_like(e, -R), e))
                self.evid[i] = e
                if self.fast_sync or self.device_stats:
                    counts.append((up | dn).sum())
                    active.append(i)
                    continue
                nf = int((up | dn).sum())
                self._flips += nf
                rho = nf / st.numel()
                if rho > 0.015:
                    self.eta_mult[i] *= 0.85
                elif rho < 1e-5 and done > 0.2:
                    self.eta_mult[i] *= 1.05
            if self.device_stats and counts:
                # A missing gradient skips both flips and governor updates, even
                # after the low-rate branch is enabled. Avoid CUDA advanced indexing.
                present = dict(zip(active, counts))
                missing = self._flips.new_full((), -1) if len(active) < len(self.layers) else None
                n = torch.stack([present.get(i, missing) for i in range(len(self.layers))])
                self._flips += n.clamp_min(0).sum()
                mult = self.eta_mult
                down = n * 1000 > self._sizes * 15
                updated = torch.where(down, mult * 0.85, mult)
                if done > 0.2:
                    up = (n >= 0) & (n * 100000 < self._sizes)
                    updated = torch.where(up, mult * 1.05, updated)
                self.eta_mult = updated
            if self.fast_sync and counts:
                # One transfer rather than a host sync for each layer. Keep the
                # original Python governor arithmetic and layer/RNG order.
                for i, nf in zip(active, torch.stack(counts).tolist()):
                    self._flips += nf
                    rho = nf / self.bits[i].numel()
                    if rho > 0.015:
                        self.eta_mult[i] *= 0.85
                    elif rho < 1e-5 and done > 0.2:
                        self.eta_mult[i] *= 1.05
        self.opt.step()
        with torch.no_grad():
            if self.t4_v3:
                # The post-step audit still sees the unclamped optimizer output.
                torch._foreach_clamp_min_(self.alpha, self._alpha_min)
                torch._foreach_clamp_max_(self.alpha, self._alpha_max)
                torch._foreach_clamp_min_(self.beta, torch._foreach_mul(self.alpha, -2.0))
                torch._foreach_clamp_max_(self.beta, self.alpha)
            else:
                for a, b, a0 in zip(self.alpha, self.beta, self.alpha_0):
                    a.clamp_(min=lo * a0, max=hi * a0)
                    b.clamp_(min=-2 * a, max=a)
        self.install()

    @property
    def flips(self):
        return int(self._flips)

    def balance(self):
        return round(float(torch.cat([s.reshape(-1).float() for s in self.bits]).mean()), 4)

    def state_bytes(self):
        """Lab convention mechanism state: int8 evidence (1 B/weight) + fp32 alpha
        and beta per row. Packed bits (1/8 B/weight) are counted by the runner."""
        return sum(e.numel() for e in self.evid) + sum(8 * a.numel() for a in self.alpha)


def _not_in_binary_chassis(name):
    def make(*_a, **_k):
        raise NotImplementedError(
            f"{name} lives in the ternary chassis, which was not supplied; "
            "this binary chassis ships only BiVote (run with --arm bivote)")
    return make


Layered = _not_in_binary_chassis("Layered")
Direct = _not_in_binary_chassis("Direct")
BinaryDirect = _not_in_binary_chassis("BinaryDirect")


# ---------------------------------------------------------------- data
def fineweb_bytes(target_bytes, name="HuggingFaceFW/fineweb-edu", config="sample-10BT"):
    """The first ``target_bytes`` UTF-8 bytes of FineWeb-Edu in streamed order (no
    shuffle), one newline after each document: the runner's download, verbatim."""
    from datasets import load_dataset
    ds = load_dataset(name, config, split="train", streaming=True)
    buf = bytearray()
    for row in ds:
        buf += row["text"].encode("utf-8", "ignore") + b"\n"
        if len(buf) >= target_bytes:
            break
    return bytes(buf[:target_bytes])


class SequentialBatches:
    """Front-to-back batches from a uint8 byte array, no shuffle. Row r of a batch
    is the window starting ``ctx`` bytes after row r-1, and the next batch starts
    where this one ended, so every byte in [start, end) is a target once per pass.
    Wraps to ``start`` (and counts a pass) when the next batch would cross ``end``."""

    def __init__(self, stream, end, batch, ctx, start=0):
        if end - start < batch * ctx + 1:
            raise ValueError("train region shorter than one batch")
        self.stream, self.end, self.batch, self.ctx = stream, end, batch, ctx
        self.start, self.pos, self.passes = start, start, 0

    def next(self):
        import numpy as np
        span = self.batch * self.ctx
        if self.pos + span + 1 > self.end:
            self.pos, self.passes = self.start, self.passes + 1
        flat = np.asarray(self.stream[self.pos:self.pos + span + 1], dtype=np.int64)
        idx = np.arange(self.batch)[:, None] * self.ctx + np.arange(self.ctx + 1)[None, :]
        self.pos += span
        return torch.from_numpy(flat[idx])


# ---------------------------------------------------------------- smoke CLI
def _smoke_add(dim, layers, steps, batch, every, threads):
    """Micro addition task (micro_lab's frozen generator, held set and greedy exact
    match) through this chassis' Tiny (rotary) and the locked trainer."""
    import random
    import micro_lab as ML
    global CTX
    torch.set_num_threads(threads)
    CTX = ML.CTX
    torch.manual_seed(1234)
    model = Tiny(layers=layers, dim=dim, rotary=True)
    tr = BiVote(model, total_steps=steps)
    rng = random.Random(555)
    xp, yp = ML.make_batch("add", random.Random(31337), 256)
    held = ML.held_set("add")
    t0 = time.time()
    for step in range(1, steps + 1):
        x, y = ML.make_batch("add", rng, batch)
        loss = chunked_ce_loss(model, x, y)
        tr.step(loss, done=step / steps)
        if step == 1 or step % every == 0 or step == steps:
            with torch.no_grad():
                probe = float(chunked_ce_loss(model, xp, yp))
            rec = {"step": step, "train_loss": round(float(loss), 4),
                   "probe_loss": round(probe, 4), "flips": tr.flips,
                   "balance": tr.balance(), "wall_s": round(time.time() - t0, 1)}
            if step % (every * 2) == 0 or step == steps:
                rec["exact_match"] = round(ML.exact_match(model, held), 4)
            print(json.dumps(rec), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--smoke-add", action="store_true", help="micro add-task smoke")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    if not a.smoke_add:
        ap.error("full-scale runs go through run_binary_chassis.py --arm bivote")
    _smoke_add(a.dim, a.layers, a.steps, a.batch, a.every, a.threads)


if __name__ == "__main__":
    main()
