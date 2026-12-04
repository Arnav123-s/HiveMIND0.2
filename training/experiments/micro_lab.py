#!/usr/bin/env python
"""MICRO-LAB v2 (2026-12-01): tiny exact-answer experiments, byte-level in/out.
The improvement engine for the from-scratch {0,1} binary net (Arnav 17:40 PT):
binary is the headline; every weakness gets a diagnosis and a fix tried here
before any big run. Design input: binary-consult-neon-2026-12-01.md
(Route A learned per-row alpha/beta shift; BiVote-8 trainer).

Tasks (formats FROZEN - shared proving ground with the model-scale builder):
    add     a+b=c        1-3 digit + 1-3 digit
    sub     a-b=c        1-3 digit, non-negative result
    mul     a*b=c        1-2 digit x 1-2 digit
    logic   6-bit AND/OR/XOR ("101010&110011=100010") + parity ("P101101=1")
    copyrev copy ("C:abc123=abc123") / reverse ("R:abc123=321cba"), 3-8 chars

Trainers (same chassis, same data stream, same budget; dim 64, bs 256):
    ste        STE + AdamW FP master (yardstick / setup sanity)
    ternary    vote-counter, scratch Direct defaults (PASSIVE reference only)
    bin-raw    {0,1} counter, W = a*b                (no offset: break evidence)
    bin-half   {0,1} counter, W = a*(b - 1/2)        (fixed shift beta=-a/2)
    bin-center {0,1} counter, W = a*(b - rho_row)    (row-mean offset)
    bin-routeA {0,1} counter, W = a*b + beta         (Route A: learned shift)
    bin-covgate Direct vote covariance admission (opt-in).
    bin-covgate-x CovGate with Stage 1 staged potentials (opt-in).
    bin-expbd  E-XPBD Stage 1 on recalibrated Route A + BiVote-8 + NS-3.
    bin-bivote {0,1} BiVote-8 on Route A weights: row-RMS-normalized votes,
               leaky int8 counter (gamma=0.95) + stochastic rounding,
               Schmitt flips (tau=64, reset +-32), per-layer flip governor,
               eta 12 -> 1.5 over the run, alpha/beta AdamW lr 3e-4.

Machine note: this VM is thread-sync-bound; torch threads=1 is ~6x faster
than 2 for this workload (measured). Steps sized so a cell is ~5 min.
"""
import argparse, json, math, os, random, time
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
VOCAB, CTX = 256, 48
NL = 10

# ---------------------------------------------------------------- tasks
def _num(rng, digits):
    lo = 0 if digits == 1 else 10 ** (digits - 1)
    return rng.randint(lo, 10 ** digits - 1)

def gen_example(task, rng):
    if task == "add":
        a, b = _num(rng, rng.randint(1, 3)), _num(rng, rng.randint(1, 3))
        return f"{a}+{b}", str(a + b)
    if task == "sub":
        a = _num(rng, rng.randint(1, 3)); b = rng.randint(0, a)
        return f"{a}-{b}", str(a - b)
    if task == "mul":
        a, b = _num(rng, rng.randint(1, 2)), _num(rng, rng.randint(1, 2))
        return f"{a}*{b}", str(a * b)
    if task == "logic":
        if rng.random() < 0.25:
            x = "".join(rng.choice("01") for _ in range(6))
            return "P" + x, str(bin(int(x, 2)).count("1") % 2)
        x = "".join(rng.choice("01") for _ in range(6))
        y = "".join(rng.choice("01") for _ in range(6))
        op = rng.choice("&|^")
        xi, yi = int(x, 2), int(y, 2)
        r = {"&": xi & yi, "|": xi | yi, "^": xi ^ yi}[op]
        return f"{x}{op}{y}", format(r, "06b")
    if task == "copyrev":
        alpha = "abcdefghijklmnopqrstuvwxyz0123456789"
        s = "".join(rng.choice(alpha) for _ in range(rng.randint(3, 8)))
        return ("C:" + s, s) if rng.random() < 0.5 else ("R:" + s, s[::-1])
    raise ValueError(task)

TASKS = ["add", "sub", "mul", "logic", "copyrev"]

def held_set(task, n=256, *, seed=None):
    rng = random.Random(9000 + TASKS.index(task) if seed is None else seed)
    seen, out = set(), []
    while len(out) < n:
        p, a = gen_example(task, rng)
        if (p, a) not in seen:
            seen.add((p, a)); out.append((p, a))
    return out

def enc(s):
    return list(s.encode("ascii"))

# ---------------------------------------------------------------- model
class QLinear(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        nn.init.normal_(self.weight, std=d_in ** -0.5)
    def forward(self, x):
        return F.linear(x, self.weight, None)

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = QLinear(d, 3 * d)
        self.proj = QLinear(d, d)
        self.fc1 = QLinear(d, 4 * d)
        self.fc2 = QLinear(4 * d, d)
        self.heads, self.d = heads, d
        self.register_buffer("cmask", torch.triu(
            torch.ones(CTX, CTX, dtype=torch.bool), 1), persistent=False)
    def forward(self, x, pad_mask=None, pos_off=None):
        B, T, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.heads, d // self.heads)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d // self.heads)
        att = att.masked_fill(self.cmask[:T, :T], float("-inf"))
        if pad_mask is not None:
            att = att.masked_fill(pad_mask[:, None, None, :], float("-inf"))
        h2 = (att.softmax(-1) @ v).transpose(1, 2).reshape(B, T, d)
        x = x + self.proj(h2)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x

class Tiny(nn.Module):
    def __init__(self, d=64, layers=3, heads=4):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(CTX, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.lnf = nn.LayerNorm(d)
        self.d = d
    def forward(self, x, pad_mask=None, pos_off=None):
        T = x.shape[1]
        pos = torch.arange(T)[None, :]
        if pos_off is not None:
            pos = (pos - pos_off[:, None]).clamp(min=0)
        h = self.tok(x) + self.pos(pos)
        for b in self.blocks:
            h = b(h, pad_mask, pos_off)
        return F.linear(self.lnf(h), self.tok.weight)
    def qlinears(self):
        return [m for m in self.modules() if isinstance(m, QLinear)]

# ---------------------------------------------------------------- batching
def make_batch(task, rng, bs):
    seqs, masks = [], []
    for _ in range(bs):
        p, a = gen_example(task, rng)
        full = enc(p + "=" + a) + [NL]
        seqs.append(full)
        eq = len(enc(p))  # index of '=' in full; loss on targets from eq+1 on
        masks.append([1 if i >= eq else 0 for i in range(len(full) - 1)])
    T = max(len(s) for s in seqs)
    x = torch.zeros(bs, T - 1, dtype=torch.long)
    y = torch.full((bs, T - 1), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s) - 1] = torch.tensor(s[:-1])
        tgt = torch.tensor(s[1:])
        m = torch.tensor(masks[i])
        y[i, :len(s) - 1] = torch.where(m.bool(), tgt, torch.tensor(-100))
    return x, y

@torch.no_grad()
def exact_match(model, held):
    """Free-running greedy exact match. Prompts are grouped by length and
    generated with NO padding: left-padding (v1) produced NaN hidden states
    at fully-masked pad positions, which poisoned real tokens through the
    value pathway (0 x NaN = NaN) - TF-EM was 0.957 while FR-EM read 0.145."""
    model.eval()
    groups = {}
    for idx, (p, _a) in enumerate(held):
        groups.setdefault(len(p), []).append(idx)
    gen = [None] * len(held)
    for _L, idxs in groups.items():
        cur = torch.tensor([enc(held[i][0] + "=") for i in idxs])
        G = len(idxs)
        out = [[] for _ in range(G)]
        done = [False] * G
        for _ in range(14):
            nxt = model(cur)[:, -1].argmax(-1)
            for r in range(G):
                if not done[r]:
                    t = int(nxt[r])
                    if t == NL: done[r] = True
                    else: out[r].append(t)
            if all(done): break
            cur = torch.cat([cur, nxt[:, None]], 1)
        for r, i in enumerate(idxs):
            gen[i] = out[r]
    ok = sum(1 for i, (_, a) in enumerate(held)
             if bytes(gen[i]).decode("ascii", "replace") == a)
    model.train()
    return ok / len(held)

# ---------------------------------------------------------------- trainers
class STE:
    def __init__(self, model, lr=3e-3):
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95))
        self.flips = None
    def begin(self): self.opt.zero_grad(set_to_none=True)
    def finish(self, model, done=0.0):
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); self.opt.step()
    def balance(self): return None

class Vote:
    """Median-gated sign-vote counter (scratch Direct mechanism).
    kind 'ternary' (passive reference, votes=32) or 'binary' with offset
    'raw' | 'half' | 'center' | 'routeA' (learned per-row beta shift)."""
    def __init__(self, model, kind, offset="center", votes=16, gate=True, lr=1e-3):
        self.kind, self.offset, self.V, self.gate = kind, offset, votes, gate
        self.layers = model.qlinears()
        own = {id(m.weight) for m in self.layers}
        self.state, self.log_s, self.beta, self.count = [], [], [], []
        self.flips = 0
        with torch.no_grad():
            for m in self.layers:
                w0 = m.weight.data
                s = w0.abs().mean(dim=1).clamp(min=1e-3)
                self.log_s.append(nn.Parameter(torch.log(s)))
                if kind == "ternary":
                    self.state.append((w0 / s[:, None]).round().clamp(-1, 1))
                    self.beta.append(None)
                else:
                    self.state.append((w0 > 0).float())
                    self.beta.append(nn.Parameter(torch.zeros(w0.shape[0]))
                                     if offset == "routeA" else None)
                self.count.append(torch.zeros_like(w0, dtype=torch.int16))
        params = [p for p in model.parameters() if id(p) not in own] + self.log_s
        params += [b for b in self.beta if b is not None]
        self.opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95))
        self.install()
    def _eff(self, i):
        st, s = self.state[i], self.log_s[i].exp()
        if self.kind == "ternary": q = st
        elif self.offset in ("raw", "routeA"): q = st
        elif self.offset == "half": q = st - 0.5
        elif self.offset == "center": q = st - st.mean(dim=1, keepdim=True)
        eff = s[:, None] * q
        if self.offset == "routeA": eff = eff + self.beta[i][:, None]
        return eff, s[:, None] * q  # (effective W, dW/dlog_s pattern)
    def install(self):
        with torch.no_grad():
            for i, m in enumerate(self.layers):
                m.weight.data.copy_(self._eff(i)[0])
    def begin(self): self.opt.zero_grad(set_to_none=True)
    def finish(self, model, done=0.0):
        with torch.no_grad():
            for i, m in enumerate(self.layers):
                g = m.weight.grad
                if g is None: continue
                eff, pat = self._eff(i)
                self.log_s[i].grad = (g * pat).sum(dim=1)
                if self.beta[i] is not None:
                    self.beta[i].grad = g.sum(dim=1)
                strong = (g.abs() >= g.abs().median()) if self.gate \
                    else torch.ones_like(g, dtype=torch.bool)
                vote = (-g.sign() * strong).to(torch.int16)
                c = self.count[i]
                c.add_(vote).clamp_(-self.V, self.V)
                over = c.abs() >= self.V
                st = self.state[i]
                if self.kind == "ternary":
                    want = (st + c.sign()).clamp(-1, 1)
                    flip = over & (want != st)
                    self.state[i] = torch.where(flip, want, st)
                else:
                    up = over & (c > 0) & (st == 0)
                    dn = over & (c < 0) & (st == 1)
                    flip = up | dn
                    self.state[i] = torch.where(up, torch.ones_like(st), st)
                    self.state[i] = torch.where(dn, torch.zeros_like(st), self.state[i])
                self.flips += int(flip.sum())
                c.masked_fill_(over, 0)
        self.opt.step()
        self.install()
    def balance(self):
        if self.kind != "binary": return None
        return round(float(torch.cat([s.reshape(-1) for s in self.state]).mean()), 4)

def ns3(g, steps=3):
    """Newton-Schulz orthogonalization (Muon NS-3, Keller Jordan coeffs).
    Returns a matrix with (near-)unit singular values, same shape as g."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g / (g.norm() + 1e-8)
    transposed = x.shape[0] > x.shape[1]
    if transposed: x = x.T
    for _ in range(steps):
        A = x @ x.T
        B = b * A + c * (A @ A)
        x = a * x + B @ x
    return x.T if transposed else x

def _lowbit_factor(v, bits, rng):
    """Signed magnitude stochastic quantization along the reduction axis.

    Each column is one input/output feature; rows are example-token pairs.
    v_max is max(abs(v)) over *all* those pairs, independently per feature.
    1-bit magnitude levels: 0, v_max; 2-bit: 0, v_max/3, 2*v_max/3, v_max.
    Sign is retained separately; these are magnitude bits, not total bits.
    """
    vmax = v.abs().amax(dim=0, keepdim=True)
    levels = (1 << bits) - 1
    unit = torch.where(vmax > 0, vmax / levels, 1.0)
    scaled = (v.abs() / unit).clamp(0, levels)
    lo = scaled.floor()
    q = lo + (torch.rand(v.shape, generator=rng) < scaled - lo)
    return v.sign() * q * unit


def ternarize_dw(g):
    """Deadzone-ternarize the upstream factor G (example-token rows, output columns)."""
    tau = 0.7 * g.abs().mean(dim=0, keepdim=True)
    return (g > tau).to(g.dtype) - (g < -tau).to(g.dtype)


def _filter_batch(g, fraction, rng):
    """Select whole samples from exact G (B, ..., output features).

    Energy e_b = sum(abs(G_b)); budget = round(fraction * B).
    Keep top_k = budget // 2 by energy at weight 1 (ties by index).
    Draw sampled_k = budget - top_k without replacement from the remainder,
    weighted by e_b, and scale each sampled row by 1/p_b, where p_b =
    e_b / sum(remaining energies) before any draws. If that sum is zero,
    sample uniformly (p_b = 1 / remaining count). If positive support is
    exhausted mid-draw, fill uniformly from zero-energy samples: their
    gradient contribution is zero regardless of weight.
    """
    b = g.shape[0]
    budget = round(fraction * b)
    top_k = budget // 2
    sampled_k = budget - top_k
    energy = g.reshape(b, -1).abs().sum(dim=1)
    order = energy.argsort(descending=True, stable=True)
    top, remaining = order[:top_k], order[top_k:]
    weights = energy[remaining]
    if not sampled_k:
        return top, g.new_ones(top_k)
    if weights.sum() == 0:
        probs = torch.full_like(weights, 1 / remaining.numel())
    else:
        probs = weights / weights.sum()
    positive = int((probs > 0).sum())
    n = min(positive, sampled_k)
    draws = torch.multinomial(probs, n, replacement=False, generator=rng)
    scales = probs[draws].reciprocal()
    if n < sampled_k:
        zeros = (probs == 0).nonzero().flatten()
        extra = zeros[torch.randperm(zeros.numel(), generator=rng)[:sampled_k - n]]
        draws = torch.cat((draws, extra))
        scales = torch.cat((scales, g.new_ones(extra.numel())))
    return torch.cat((top, remaining[draws])), torch.cat((g.new_ones(top_k), scales))


def _active_rows(g, cursor):
    """Top ceil(rows/4) by L1 energy, ties in row-index order.

    Visit ceil(remaining/16) additional rows in cyclic row-index order,
    skipping top rows, starting at the per-layer cursor. Advance the cursor
    past the last additional row (wrapping); top rows are already served,
    so no row can starve even when the energy ordering changes.
    """
    rows = g.shape[0]
    top = g.abs().sum(dim=1).argsort(descending=True, stable=True)[:(rows + 3)//4]
    active = torch.zeros(rows, dtype=torch.bool)
    active[top] = True
    order = (torch.arange(rows) + cursor) % rows
    remaining = order[~active[order]]
    extra = remaining[:(remaining.numel() + 15)//16]
    active[extra] = True
    if extra.numel():
        cursor = (int(extra[-1]) + 1) % rows
    return active[:, None], cursor


FLIP_SCHEDULES = ("sync", "redblack", "random50", "hybrid")


def _validate_flip_schedule(schedule):
    if schedule not in FLIP_SCHEDULES:
        raise ValueError(f"unknown flip_schedule {schedule!r}; expected one of {FLIP_SCHEDULES}")


class BiVote:
    """BiVote-8 (consult sec.3) on Route A weights W = alpha*B + beta.
    Row-RMS-normalized votes, leaky int8 evidence counter with stochastic
    rounding, Schmitt-trigger flips (tau, reset +-32), flip governor.
    ortho=True -> MUON-BIVOTE: votes extracted from the NS-3 orthogonalized
    gradient; alpha/beta Adam grads still use the raw gradient.
    pwm=True -> + one-sided hysteretic PWM preview weights (ideas consult #1):
    opposing evidence e_ij = max(0, (1-2b) c_ij), q = kappa_t * e_ij / tau,
    golden-ratio blue-noise comparator u = (hash(i,j) + t*phi) mod 1,
    forward uses b~ = b xor 1[u < q]; kappa 0.5 -> 0 over the final 25%.
    trace=True -> per-50-step flip buckets + unique-flip tracking (diagnostic).
    freeze_from=S -> bits locked from step S on (freeze probe; alpha/beta and
    norms keep training).
    stagger=True -> stateless hash-phased initialization and reset.
    servo=True -> per-row FP32 threshold, cosine target flip-rate schedule.
    kawasaki=True -> greedy counter-ranked, density-preserving bit exchanges.
    alpha_beta_adamw=True -> direct Route A alpha/beta AdamW with scale-relative LR.
    flip_schedule="redblack"/"random50" -> two disjoint flip phases; finish
    requires a same-batch refresh_votes callback to recompute phase-2 gradients.
    flip_schedule="hybrid" -> sync for sync_steps steps, then redblack.
    """
    def __init__(self, model, gamma=0.95, tau=64, eta0=12.0, eta_min=1.5,
                 total_steps=500, lr_ab=3e-4, lr_shared=1e-3, seed=7,
                 ortho=False, pwm=False, trace=False, freeze_from=None,
                 stagger=False, servo=False, kawasaki=False,
                 lowbit_dw=0, row_gate=False, counter_bits=8,
                 ternary_dw=False, b_filter=0.0, alpha_beta_adamw=False,
                 flip_schedule="sync", sync_steps=500):
        _validate_flip_schedule(flip_schedule)
        if flip_schedule != "sync" and kawasaki:
            raise ValueError("phased flip_schedule cannot be combined with kawasaki swaps")
        if sync_steps < 0:
            raise ValueError("sync_steps must be nonnegative")
        self.flip_schedule = flip_schedule
        self.sync_steps = sync_steps
        self._schedule_rng = torch.Generator().manual_seed(seed + 3) if flip_schedule == "random50" else None
        if not 0.0 <= b_filter < 1.0:
            raise ValueError("b_filter must satisfy 0.0 <= b_filter < 1.0")
        self.ternary_dw, self.b_filter = ternary_dw, b_filter
        if lowbit_dw not in (0, 1, 2) or counter_bits not in (4, 8):
            raise ValueError("lowbit_dw must be 0, 1 or 2; counter_bits must be 4 or 8")
        if counter_bits == 4 and (stagger or servo or kawasaki):
            raise ValueError("4-bit counters require fixed thresholds and ordinary resets")
        if counter_bits == 4 and tau <= 0:
            raise ValueError("4-bit counters require positive tau")
        self.lowbit_dw, self.row_gate, self.counter_bits = lowbit_dw, row_gate, counter_bits
        # Scale both incoming evidence and threshold by the same ratio,
        # preserving expected normalized drift (not the exact first-passage
        # distribution). At tau=64: prescaler 1/16, effective tau=4.
        # Round effective tau to a reachable positive integer for other taus.
        self.effective_tau = max(1, min(7, round(tau / 16))) if counter_bits == 4 else tau
        self.tau_scale = self.effective_tau / tau if counter_bits == 4 else 1.0
        self._lowbit_grads = {}
        self._lowbit_rng = torch.Generator().manual_seed(seed + 2) if lowbit_dw else None
        self.stagger, self.servo, self.kawasaki = stagger, servo, kawasaki
        self.alpha_beta_adamw = alpha_beta_adamw
        self.alpha, self.alpha_0 = [], []
        self.thresholds = []  # one FP32 value per row, only with servo
        self.flip_ema = []    # another FP32 value per row (8 bytes/row total)
        self.swaps = 0
        self.swap_flips = 0
        self.ortho, self.pwm = ortho, pwm
        self.trace, self.freeze_from = trace, freeze_from
        self.gamma, self.tau, self.eta0, self.eta_min = gamma, tau, eta0, eta_min
        self.total, self.step_n = total_steps, 0
        self.t = 0  # PWM comparator step index
        self.model = model
        self.layers = model.qlinears()
        self._row_cursors = [0] * len(self.layers)
        own = {id(m.weight) for m in self.layers}
        self.state, self.log_a, self.beta, self.evid = [], [], [], []
        self.eta_mult = []
        self.flips = 0
        self.total_flip_count = self.reversed_flips = 0
        self._last_flip = []
        self._inst_bits = []
        self._seen = []       # cumulative unique-flip mask per layer (trace)
        self._bseen = []      # per-bucket unique-flip mask per layer (trace)
        self._bflips = 0
        self.buckets = []     # [step, bucket_flips, bucket_unique, cum_U, cum_F]
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for li, m in enumerate(self.layers):
                w0 = m.weight.data
                n = w0.shape[1]
                log_a0 = torch.full((w0.shape[0],), math.log(2.0 / math.sqrt(n)))
                if alpha_beta_adamw:
                    a0 = log_a0.exp()
                    self.alpha_0.append(a0)
                    self.alpha.append(nn.Parameter(a0.clone()))
                else:
                    self.log_a.append(nn.Parameter(log_a0))
                self.beta.append(nn.Parameter(
                    torch.full((w0.shape[0],), -1.0 / math.sqrt(n))))
                self.state.append((w0 > 0).float())
                self._last_flip.append(torch.full_like(w0, -4, dtype=torch.int32))
                self.evid.append(torch.randint(
                    -32, 33, w0.shape, dtype=torch.int16, generator=gen))
                if counter_bits == 4:
                    self.evid[-1] = (self.evid[-1].float() * self.tau_scale).round().clamp(-8, 7).to(torch.int16)
                if servo:
                    self.thresholds.append(torch.full((w0.shape[0], 1),
                                                      float(tau), dtype=torch.float32).clamp_(8.0, 127.0))
                    self.flip_ema.append(torch.full_like(self.thresholds[-1], 0.015))
                if stagger:
                    phase = self._phase_coords(li, w0.shape, self._threshold(li))
                    self.evid[-1] = torch.where(self.state[-1] == 1, -phase, phase)
                self.eta_mult.append(1.0)
                self._seen.append(torch.zeros_like(w0, dtype=torch.bool))
                self._bseen.append(torch.zeros_like(w0, dtype=torch.bool))
        shared = [p for p in model.parameters() if id(p) not in own]
        if alpha_beta_adamw:
            # Every row of a layer starts at the same fan-in scale. One group
            # per layer gives each row its fixed initial-scale LR without
            # splitting row tensors or changing the shared-parameter optimizer.
            groups = [{"params": shared, "lr": lr_shared}]
            for a, b, a0 in zip(self.alpha, self.beta, self.alpha_0):
                groups.append({"params": [a, b], "lr": 0.015 * a0[0].item(),
                               "weight_decay": 0.0, "betas": (0.9, 0.99),
                               "eps": 1e-8})
            self.opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
        else:
            self.opt = torch.optim.AdamW(
                [{"params": shared, "lr": lr_shared},
                 {"params": self.log_a + self.beta, "lr": lr_ab}], betas=(0.9, 0.95))
        self.rng = torch.Generator().manual_seed(seed + 1)
        self.install()
        if lowbit_dw or ternary_dw or b_filter:
            for i, m in enumerate(self.layers):
                m.register_forward_hook(self._capture_factors(i))

    def _capture_factors(self, i):
        def capture(module, inputs, output):
            if not output.requires_grad:
                return
            x = inputs[0].detach().reshape(-1, module.weight.shape[1])

            def capture_grad(dy):
                # Linear dW = dY.T @ X, reducing over examples AND token
                # positions. Quantize both factors before that reduction.
                # Only the counter vote sees this estimate: exact autograd
                # gradients still train shared parameters and alpha/beta.
                with torch.no_grad():
                    if self.b_filter:
                        indices, scales = _filter_batch(dy, self.b_filter, self.rng)
                    dy = dy.reshape(-1, module.weight.shape[0])
                    qx, qdy = x, dy
                    if self.lowbit_dw:
                        qx = _lowbit_factor(x, self.lowbit_dw, self._lowbit_rng)
                        if not self.ternary_dw:
                            qdy = _lowbit_factor(dy, self.lowbit_dw, self._lowbit_rng)
                    if self.ternary_dw:
                        qdy = ternarize_dw(dy)
                    if self.b_filter:
                        b = output.shape[0]
                        qx = qx.reshape(b, -1, qx.shape[-1])[indices].flatten(0, 1)
                        qdy = qdy.reshape(b, -1, qdy.shape[-1])[indices]
                        qdy = (qdy * scales[:, None, None]).flatten(0, 1)
                    g = qdy.T @ qx
                    if i in self._lowbit_grads:
                        self._lowbit_grads[i].add_(g)
                    else:
                        self._lowbit_grads[i] = g
            output.register_hook(capture_grad)
        return capture

    def _kappa(self, t):
        if t < 0.75 * self.total: return 0.5
        return 0.5 * max(0.0, 1.0 - (t - 0.75 * self.total) / (0.25 * self.total))
    def _hash(self, li, shape, salt=0):
        # stateless golden-ratio blue-noise base phase per (layer, i, j)
        i = torch.arange(shape[0], dtype=torch.int64)[:, None]
        j = torch.arange(shape[1], dtype=torch.int64)[None, :]
        h = (i + 1) * 2654435761 + (j + 1) * 2246822519 + (li + 1) * 3266489917
        h = h + salt
        h = (h ^ (h >> 13)) * 1274126177
        h = h ^ (h >> 16)
        return (h & 0xFFFFFF).float() / float(0x1000000)
    def _threshold(self, i):
        return self.thresholds[i] if self.servo else self.effective_tau

    def _phase_coords(self, i, shape, threshold):
        # Uniform over integer coordinates in [-T/2, T); h = 1/2.
        tau = torch.as_tensor(threshold, dtype=torch.float32)
        lo, hi = (-0.5 * tau).ceil(), tau.ceil()
        return (lo + (self._hash(i, shape, salt=0x9E3779B9) * (hi - lo)).floor()).to(torch.int16)

    def _servo_update(self, i, fraction):
        # Step 1 observes the initial target; the final step observes the late target.
        progress = min(1.0, max(0.0, (self.step_n - 1) / max(1, self.total - 1)))
        target = 0.0005 + (0.015 - 0.0005) * (1 + math.cos(math.pi * progress)) / 2
        eps = max(1 / self.state[i].shape[1], target)
        ema = self.flip_ema[i]
        ema.mul_(0.9).add_(fraction, alpha=0.1)
        t = self.thresholds[i]
        t.copy_((t.log() + 0.05 * ((ema + eps) / (target + eps)).log())
                .clamp(math.log(8), math.log(127)).exp().clamp(8.0, 127.0))

    def _reset(self, i, e, up, dn, threshold):
        if self.stagger:
            phase = self._phase_coords(i, e.shape, threshold)
            # Read "inside the hysteresis zone" as the full band in the
            # new bit direction: a reset can be one unit from flipping back.
            return torch.where(up, -phase, torch.where(dn, phase, e))
        if self.servo:
            half = (threshold * 0.5).round().to(e.dtype)
            return torch.where(up, half, torch.where(dn, -half, e))
        reset = round(32 * self.tau_scale)
        e = torch.where(up, torch.full_like(e, reset), e)
        return torch.where(dn, torch.full_like(e, -reset), e)

    def _kawasaki_masks(self, st, e, threshold):
        # Bounded integer evidence allows a counting/bucket scan in O(D+255)
        # time per row, including ordered extraction. Ties use column order.
        up, dn = torch.zeros_like(st, dtype=torch.bool), torch.zeros_like(st, dtype=torch.bool)
        k = max(1, st.shape[1] // 100)
        for i, (bits, counters) in enumerate(zip(st.tolist(), e.tolist())):
            zeros, ones = [[] for _ in range(255)], [[] for _ in range(255)]
            for j, (b, c) in enumerate(zip(bits, counters)):
                (ones if b else zeros)[c + 127].append(j)
            top = [j for bucket in reversed(zeros) for j in bucket][:k]
            bottom = [j for bucket in ones for j in bucket][:k]
            limit = 1.2 * (float(threshold[i]) if self.servo else threshold)
            for j, l in zip(top, bottom):
                if counters[j] - counters[l] <= limit:
                    break
                up[i, j], dn[i, l] = True, True
        return up, dn

    def _bits_for_install(self, i):
        st = self.state[i]
        if not self.pwm:
            return st
        c = self.evid[i].float()
        e = ((1 - 2 * st) * c).clamp(min=0)          # opposing evidence
        q = self._kappa(self.t) * (e / self._threshold(i))
        phi = (math.sqrt(5) - 1) / 2
        u = (self._hash(i, st.shape) + self.t * phi) % 1.0
        return torch.where(u < q, 1 - st, st)
    def _alpha(self, i):
        return self.alpha[i] if self.alpha_beta_adamw else self.log_a[i].exp()

    def _eff(self, i):
        a = self._alpha(i)
        bits = self._bits_for_install(i)
        if len(self._inst_bits) == i: self._inst_bits.append(bits)
        else: self._inst_bits[i] = bits
        return a[:, None] * bits + self.beta[i][:, None], a
    def install(self):
        with torch.no_grad():
            for i, m in enumerate(self.layers):
                m.weight.data.copy_(self._eff(i)[0])
    def begin(self):
        self.opt.zero_grad(set_to_none=True)
        # QLinear weights are not owned by AdamW; clear their grads too.
        self.model.zero_grad(set_to_none=True)
        self._lowbit_grads.clear()
    def finish(self, model, done=0.0, *, refresh_votes=None):
        if self.flip_schedule != "sync" and not (
                self.flip_schedule == "hybrid" and self.step_n < self.sync_steps):
            return self._finish_phased(model, done, refresh_votes)
        self.step_n += 1
        self.t = self.step_n  # next forward uses comparator index = step_n
        eta = self.eta0 + (self.eta_min - self.eta0) * min(1.0, self.step_n / self.total)
        frozen = self.freeze_from is not None and self.step_n >= self.freeze_from
        with torch.no_grad():
            for i, m in enumerate(self.layers):
                g = m.weight.grad
                if g is None: continue
                a = self._alpha(i)
                inst = self._inst_bits[i]  # bits actually used this step
                if self.alpha_beta_adamw:
                    self.alpha[i].grad = (g * inst).sum(dim=1)
                else:
                    self.log_a[i].grad = (g * (a[:, None] * inst)).sum(dim=1)
                self.beta[i].grad = g.sum(dim=1)
                e = self._vote_evidence(i, g, eta)
                active = None
                if self.row_gate:
                    active, self._row_cursors[i] = _active_rows(g, self._row_cursors[i])
                if active is not None:
                    e = torch.where(active, e, self.evid[i])
                st = self.state[i]
                threshold = self._threshold(i)
                potential = self._flip_potentials(i, e)
                up = (st == 0) & (potential >= threshold)
                dn = (st == 1) & (potential <= -threshold)
                if active is not None:
                    up, dn = up & active, dn & active
                if frozen:
                    up = torch.zeros_like(up); dn = torch.zeros_like(dn)
                flip = up | dn
                # Ordinary flips happen first, then density-preserving swaps.
                self.state[i] = torch.where(up, torch.ones_like(st), st)
                self.state[i] = torch.where(dn, torch.zeros_like(st), self.state[i])
                e = self._reset(i, e, up, dn, threshold)
                row_flips = flip.sum(dim=1, keepdim=True) if self.servo else None
                nf = int(flip.sum())
                pairs = 0
                if self.kawasaki and not frozen:
                    su, sd = self._kawasaki_masks(self.state[i], e, threshold)
                    if active is not None:
                        su, sd = su & active, sd & active
                    self.state[i] = torch.where(su, torch.ones_like(st), self.state[i])
                    self.state[i] = torch.where(sd, torch.zeros_like(st), self.state[i])
                    # Read Kawasaki "partial reset" as the standard signed +/-32
                    # flip reset, which can raise a counter.
                    e = torch.where(su, torch.full_like(e, 32),
                                    torch.where(sd, torch.full_like(e, -32), e))
                    pairs = int(su.sum())
                    self.swaps += pairs
                    self.swap_flips += 2 * pairs
                    flip |= su | sd
                    if self.servo:
                        row_flips += (su | sd).sum(dim=1, keepdim=True)
                if self.servo and not frozen:
                    self._servo_update(i, row_flips.float() / st.shape[1])
                self.flips += nf
                if self.trace:
                    self._bflips += nf + 2 * pairs
                    self._bseen[i] |= flip
                    self._seen[i] |= flip
                rho = nf / st.numel()
                if rho > 0.015: self.eta_mult[i] *= 0.85
                elif rho < 1e-5 and done > 0.2: self.eta_mult[i] *= 1.05
                self.evid[i] = e.clamp(-8, 7) if self.counter_bits == 4 else e
                self._record_flips(i, st != self.state[i])
        self._finish_step()

    def _flip_potentials(self, i, e):
        return e

    def _vote_evidence(self, i, g, eta):
        raw_vote = self._lowbit_grads[i] if (self.lowbit_dw or self.ternary_dw or self.b_filter) else g
        gv = ns3(raw_vote) if self.ortho else raw_vote
        rms = gv.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
        gt = (-gv / rms).clamp(-3, 3)
        val = self.gamma * self.evid[i].float() \
            + eta * self.eta_mult[i] * gt
        if self.counter_bits == 4:
            # Stochastic prescaling: round the scaled incoming vote
            # jointly with leaky evidence, unbiased before saturation.
            val = self.gamma * self.evid[i].float() \
                + eta * self.eta_mult[i] * gt * self.tau_scale
        fl = torch.floor(val)
        frac = val - fl
        sr = fl + (torch.rand(val.shape, generator=self.rng) < frac).float()
        e = sr.clamp(-8, 7).to(torch.int16) if self.counter_bits == 4 else sr.clamp(-127, 127).to(torch.int16)
        return e

    def _finish_step(self):
        with torch.no_grad():
            if self.trace and self.step_n % 50 == 0:
                tot = sum(s.numel() for s in self.state)
                bu = int(sum(int(x.sum()) for x in self._bseen))
                cu = int(sum(int(x.sum()) for x in self._seen))
                self.buckets.append([self.step_n, self._bflips, bu,
                                     round(cu / tot, 4), round((self.flips + self.swap_flips) / tot, 4)])
                self._bflips = 0
                self._bseen = [torch.zeros_like(x) for x in self._bseen]
        self.opt.step()
        if self.alpha_beta_adamw:
            with torch.no_grad():
                for a, b, a0 in zip(self.alpha, self.beta, self.alpha_0):
                    a.clamp_(min=0.05 * a0, max=8.0 * a0)
                    b.clamp_(min=-2 * a, max=a)
        self.install()

    def _record_flips(self, i, flip):
        # Only the nearest subsequent flip can reverse a given earlier flip.
        # Count net committed bit changes (not PWM previews or transient swaps).
        last = self._last_flip[i]
        self.total_flip_count += int(flip.sum())
        self.reversed_flips += int((flip & (self.step_n - last <= 4)).sum())
        last.masked_fill_(flip, self.step_n)

    @property
    def flip_reversal_rate_4step(self):
        return self.reversed_flips / self.total_flip_count if self.total_flip_count else 0.0

    def _first_phase(self, st):
        if self.flip_schedule in ("redblack", "hybrid"):
            return (torch.arange(st.numel(), device=st.device) % 2 == 0).reshape(st.shape)
        first = torch.zeros(st.numel(), dtype=torch.bool, device=st.device)
        first[torch.randperm(st.numel(), generator=self._schedule_rng)[:st.numel() // 2]] = True
        return first.reshape(st.shape)

    def _finish_phased(self, model, done, refresh_votes):
        # Given frozen votes the Schmitt rule is elementwise: merely splitting
        # its mask is mathematically identical to sync. A fresh same-batch
        # forward/backward after installing phase 1 supplies phase 2's votes.
        # The optimizer (including alpha/beta) still uses the ORIGINAL grads
        # exactly once; only the black/complement counters see refreshed votes.
        if refresh_votes is None:
            raise ValueError("phased flip_schedule requires a refresh_votes callback for the same batch")
        self.step_n += 1
        self.t = self.step_n
        eta = self.eta0 + (self.eta_min - self.eta0) * min(1.0, self.step_n / self.total)
        frozen = self.freeze_from is not None and self.step_n >= self.freeze_from
        with torch.no_grad():
            before = list(self.state)
            masks = [self._first_phase(st) for st in before]
            active_rows = []
            for i, m in enumerate(self.layers):
                g = m.weight.grad
                active = None
                if g is not None:
                    inst = self._inst_bits[i]
                    if self.alpha_beta_adamw:
                        self.alpha[i].grad = (g * inst).sum(dim=1)
                    else:
                        self.log_a[i].grad = (g * (self._alpha(i)[:, None] * inst)).sum(dim=1)
                    self.beta[i].grad = g.sum(dim=1)
                    if self.row_gate:
                        active, self._row_cursors[i] = _active_rows(g, self._row_cursors[i])
                active_rows.append(active)
            grads = [p.grad for p in model.parameters()]
            rounding_state = self.rng.get_state()
        for phase in (0, 1):
            if phase:
                # Every tensor's first half is committed before ANY second
                # half vote is recomputed. Keep the original PWM clock.
                self.t -= 1
                self.install()
                self.t += 1
                model.zero_grad(set_to_none=True)
                self._lowbit_grads.clear()
                refresh_votes()
                # Reuse the first phase's per-coordinate rounding draws.
                # For ordinary votes this advances the stream once per step,
                # just as sync does. (Filtering hooks have their own draws.)
                if not self.b_filter:
                    self.rng.set_state(rounding_state)
            with torch.no_grad():
                for i, m in enumerate(self.layers):
                    g = m.weight.grad
                    if g is None:
                        continue
                    select = masks[i] if phase == 0 else ~masks[i]
                    if active_rows[i] is not None:
                        select = select & active_rows[i]
                    st = self.state[i]
                    e = torch.where(select, self._vote_evidence(i, g, eta), self.evid[i])
                    threshold = self._threshold(i)
                    up = select & (st == 0) & (e >= threshold)
                    dn = select & (st == 1) & (e <= -threshold)
                    if frozen:
                        up.zero_(); dn.zero_()
                    self.state[i] = torch.where(up, torch.ones_like(st),
                                                torch.where(dn, torch.zeros_like(st), st))
                    self.evid[i] = self._reset(i, e, up, dn, threshold)
        with torch.no_grad():
            for p, grad in zip(model.parameters(), grads):
                p.grad = grad
            for i, st in enumerate(before):
                flip = st != self.state[i]
                nf = int(flip.sum())
                self.flips += nf
                self._record_flips(i, flip)
                if self.servo and not frozen:
                    self._servo_update(i, flip.float().mean(dim=1, keepdim=True))
                if self.trace:
                    self._bflips += nf
                    self._bseen[i] |= flip
                    self._seen[i] |= flip
                rho = nf / st.numel()
                if rho > 0.015: self.eta_mult[i] *= 0.85
                elif rho < 1e-5 and done > 0.2: self.eta_mult[i] *= 1.05
        self._finish_step()

    def balance(self):
        return round(float(torch.cat([s.reshape(-1) for s in self.state]).mean()), 4)

# ---------------------------------------------------------------- diagnostics
class _FlipDiagnostics:
    """Observe net committed binary changes, including both phased updates.

    A forward pre-hook sees the actual QLinear inputs on the original
    training forward (all example-token positions, including padding).
    The same pre-update correlation is used for the whole step, including
    phased trainers; refresh forwards and evaluation never enter the EMA.
    """
    def __init__(self, layers):
        self.layers = layers
        self.moments = {}
        self.hist = torch.zeros(1 + max((m.weight.shape[1] for m in layers),
                                        default=0), dtype=torch.int64)
        self.shock_sum = 0.0
        self.events = 0
        self.active = False
        self.handles = [m.register_forward_pre_hook(self._input) for m in layers]

    @torch.no_grad()
    def _input(self, layer, args):
        if not self.active:
            return
        h = args[0].detach().reshape(-1, args[0].shape[-1]).double()
        a = h.T @ h / h.shape[0]
        if layer in self.moments:
            self.moments[layer].mul_(0.98).add_(a, alpha=0.02)
        else:
            self.moments[layer] = a

    @torch.no_grad()
    def record(self, before, after):
        for layer, old, new in zip(self.layers, before, after):
            delta = new - old
            counts = delta.count_nonzero(dim=1)
            self.hist += torch.bincount(counts, minlength=self.hist.numel())
            multi = counts >= 2
            if not multi.any():
                continue
            a = self.moments[layer]
            # Zero-energy coordinates have no measured cross-correlation;
            # give them a unit diagonal like all other coordinates.
            diag = a.diagonal()
            scale = torch.where(diag > 0, diag.sqrt(), 1.0)
            corr = a / scale[:, None] / scale[None, :]
            corr.fill_diagonal_(1.0)
            d = delta[multi].double()
            ratios = ((d @ corr) * d).sum(dim=1) / counts[multi]
            self.shock_sum += float(ratios.clamp_min(0).sum())
            self.events += d.shape[0]

    def result(self):
        for handle in self.handles:
            handle.remove()
        values = torch.arange(self.hist.numel())
        total = int((self.hist * values).sum())
        rows = int(self.hist.sum())
        cumulative = self.hist.cumsum(0)

        def percentile(q):
            if not rows:
                return 0.0
            rank = q * (rows - 1)
            lo, hi = math.floor(rank), math.ceil(rank)
            a = int(torch.searchsorted(cumulative, lo + 1))
            b = int(torch.searchsorted(cumulative, hi + 1))
            return a + (rank - lo) * (b - a)

        return {
            "multi_flip_collision_rate": (total - int(self.hist[1]) if self.hist.numel() > 1
                                          else 0) / total if total else 0.0,
            "flips_per_row_per_step": {
                "mean": total / rows if rows else 0.0,
                "p50": percentile(0.5),
                "p90": percentile(0.9),
                "max": int(values[self.hist > 0][-1]) if rows else 0,
            },
            "correlation_shock_ratio": self.shock_sum / self.events if self.events else None,
            "multi_flip_row_events": self.events,
        }

# ---------------------------------------------------------------- E-XPBD Stage 1
# All strain quantities are in vote units, not the diagnostic shock ratio.
EXPBD_K = 2
EXPBD_TAU_0 = 48
EXPBD_RHO_ROW = 16
EXPBD_ALPHA_REST = 0.25
EXPBD_ALPHA_COV = 1.0
EXPBD_LAMBDA_MAX = 10.0
EXPBD_ETA_U = 0.0


@torch.no_grad()
def _expbd_solve(x, v, previous_v, bits, corr, tau=64, eta_u=EXPBD_ETA_U, *,
                 return_deferred=False):
    """Return new FP32 potentials; neither the rest shape V nor bits are mutated.

    Unit inverse mass, unit step: compliant rest projection dx=(V-X)/(1+alpha).
    In the staging band, use signed excursion d=sign(flip)*clamp(p-48,0,16).
    Excess joint strain is alpha_cov*d.T@(C-I)@d/(tau-48), in vote units.
    The diagonal is independent motion, not correlation shock. A full-width
    perfectly correlated same-direction pair has strain 32, a swap -32.
    Threshold crossings saturate the staging excursion at the upper endpoint.
    Project infeasible crossings to the largest FP32 value below threshold;
    the next iteration can retry them. The legal leader survives, and votes
    remain available for future steps. Identity is represented by None.
    """
    direction = 1 - 2 * bits
    x = x.clone()
    if eta_u:
        x = x + eta_u * (v.float() - previous_v.float())
    v_before = v.clone()
    below = torch.nextafter(x.new_tensor(float(tau)), x.new_tensor(0.0))
    width = tau - EXPBD_TAU_0
    for _ in range(EXPBD_K):
        deferred_count = 0
        x = x + (v.float() - x) / (1 + EXPBD_ALPHA_REST)
        p = direction * x
        crossing = p >= tau
        # Only simultaneous prospective crossings can cause a joint shock.
        # Stable evidence order makes ties deterministic (column order).
        minimum = EXPBD_RHO_ROW if corr is None else 1
        for row in torch.where(crossing.sum(dim=1) > minimum)[0].tolist():
            cols = torch.where(crossing[row])[0]
            order = (direction[row, cols] * v[row, cols]).argsort(descending=True, stable=True)
            cols = cols[order]
            if corr is None:
                rejected = cols[EXPBD_RHO_ROW:]
            else:
                # Local signed correlation Gram matrix: independent motion
                # contributes zero; a cancelling opposite-direction pair
                # contributes negative strain and is admitted together.
                d = direction[row, cols].double() * (
                    p[row, cols] - EXPBD_TAU_0).clamp(0, width).double()
                cross = corr[cols[:, None], cols[None, :]] * d[:, None] * d[None, :]
                cross = cross * (EXPBD_ALPHA_COV / width)
                cross.fill_diagonal_(0)
                accepted, deferred = [], []
                strain = 0.0
                for j in range(len(cols)):
                    proposed = strain + 2 * float(cross[j, accepted].sum())
                    if len(accepted) < EXPBD_RHO_ROW and proposed <= EXPBD_LAMBDA_MAX:
                        accepted.append(j)
                        strain = proposed
                    else:
                        deferred.append(j)
                rejected = cols[deferred]
            x[row, rejected] = direction[row, rejected] * below
            if return_deferred:
                deferred_count += rejected.numel()
    assert torch.equal(v, v_before), "E-XPBD must not overwrite votes"
    # Count final-iteration rejections, not repeated projections of the same
    # crossing within a step (CovGate counts deferred crossings per step).
    return (x, deferred_count) if return_deferred else x


class EXPBD(BiVote):
    """Opt-in Route A recalibrated + BiVote-8 + NS-3 with separate X and V."""
    def __init__(self, model, *, total_steps=500, seed=7, trace=False,
                 freeze_from=None, expbd_identity=False):
        super().__init__(model, gamma=0.98, tau=64, total_steps=total_steps,
                         seed=seed, trace=trace, freeze_from=freeze_from,
                         ortho=True, alpha_beta_adamw=True)
        self.x = [v.float() for v in self.evid]
        self.expbd_identity = expbd_identity
        # Reuse the diagnostics branch's exact activation EMA hook. It is
        # independent of optional reporting; identity never installs it.
        self._expbd_moments = None if expbd_identity else _FlipDiagnostics(self.layers)

    def begin(self):
        super().begin()
        if self._expbd_moments is not None:
            self._expbd_moments.active = True

    def finish(self, model, done=0.0, *, refresh_votes=None):
        if self._expbd_moments is not None:
            self._expbd_moments.active = False
        super().finish(model, done, refresh_votes=refresh_votes)

    def _flip_potentials(self, i, e):
        corr = None
        if self._expbd_moments is not None:
            a = self._expbd_moments.moments[self.layers[i]]
            diag = a.diagonal()
            scale = torch.where(diag > 0, diag.sqrt(), 1.0)
            corr = a / scale[:, None] / scale[None, :]
            corr.fill_diagonal_(1.0)
        self.x[i] = _expbd_solve(self.x[i], e, self.evid[i], self.state[i], corr)
        return self.x[i]

    def _reset(self, i, e, up, dn, threshold):
        # Ordinary committed-flip resets are still part of BiVote, outside
        # the solve. Deferred bits retain their updated votes and projected X.
        e = super()._reset(i, e, up, dn, threshold)
        self.x[i] = torch.where(up | dn, e.float(), self.x[i])
        return e


# ---------------------------------------------------------------- covariance gate
@torch.no_grad()
def _covgate_admit(v, bits, corr, tau_defer=63.99):
    """Cap rejected votes in-place; return the number of deferred crossings."""
    direction = 1 - 2 * bits
    p = direction * v
    crossing = p >= 64
    count = 0
    # Same correlated admission predicate as _expbd_solve, without X.
    for row in torch.where(crossing.sum(dim=1) > 1)[0].tolist():
        cols = torch.where(crossing[row])[0]
        order = p[row, cols].argsort(descending=True, stable=True)
        cols = cols[order]
        width = 64 - EXPBD_TAU_0
        d = direction[row, cols].double() * (
            p[row, cols] - EXPBD_TAU_0).clamp(0, width).double()
        cross = corr[cols[:, None], cols[None, :]] * d[:, None] * d[None, :]
        cross = cross * (EXPBD_ALPHA_COV / width)
        cross.fill_diagonal_(0)
        accepted, deferred = [], []
        strain = 0.0
        for j in range(len(cols)):
            proposed = strain + 2 * float(cross[j, accepted].sum())
            if len(accepted) < EXPBD_RHO_ROW and proposed <= EXPBD_LAMBDA_MAX:
                accepted.append(j)
                strain = proposed
            else:
                deferred.append(j)
        rejected = cols[deferred]
        v[row, rejected] = direction[row, rejected] * tau_defer
        count += len(deferred)
    return count


class CovGate(BiVote):
    """Shipping BiVote with direct vote admission and cached FP32 correlation."""
    def __init__(self, model, *, total_steps=500, seed=7, trace=False,
                 freeze_from=None, tau_defer=63.99, covgate_identity=False,
                 flip_telemetry=False):
        if not 0 <= tau_defer < 64 or torch.tensor(tau_defer, dtype=torch.float32) >= 64:
            raise ValueError("tau_defer must satisfy 0 <= tau_defer < 64")
        super().__init__(model, gamma=0.98, tau=64, total_steps=total_steps,
                         seed=seed, trace=trace, freeze_from=freeze_from,
                         ortho=True, alpha_beta_adamw=True)
        self.tau_defer = tau_defer
        self.covgate_identity = covgate_identity
        self.flip_telemetry = flip_telemetry
        self.deferred_crossings = 0
        self.moments = {}
        self.corr = {m: torch.eye(m.weight.shape[1], dtype=torch.float32,
                                  device=m.weight.device) for m in self.layers}
        self._capture_active = False
        if not covgate_identity:
            for m in self.layers:
                m.register_forward_pre_hook(self._capture_moment)

    def begin(self):
        super().begin()
        self._capture_active = not self.covgate_identity and self.step_n % 10 == 0

    @torch.no_grad()
    def _capture_moment(self, layer, args):
        if not self._capture_active:
            return
        h = args[0][:64].detach().reshape(-1, args[0].shape[-1]).float()
        a = h.T @ h / h.shape[0]
        if layer in self.moments:
            self.moments[layer].mul_(0.98).add_(a, alpha=0.02)
        else:
            self.moments[layer] = a
        a = self.moments[layer]
        diag = a.diagonal()
        scale = torch.where(diag > 0, diag.sqrt(), 1.0)
        corr = a / scale[:, None] / scale[None, :]
        corr.fill_diagonal_(1.0)
        self.corr[layer] = corr

    def finish(self, model, done=0.0, *, refresh_votes=None):
        self._capture_active = False
        super().finish(model, done, refresh_votes=refresh_votes)

    def _vote_evidence(self, i, g, eta):
        e = super()._vote_evidence(i, g, eta)
        # Keep ordinary stochastic rounding, but retain fractional deferred
        # caps in storage. Identity preserves the original integer dtype too.
        return e if self.covgate_identity else e.float()

    def _flip_potentials(self, i, e):
        if not self.covgate_identity and not (
                self.freeze_from is not None and self.step_n >= self.freeze_from):
            deferred = _covgate_admit(e, self.state[i], self.corr[self.layers[i]],
                                      self.tau_defer)
            if self.flip_telemetry:
                self.deferred_crossings += deferred
        return e


class CovGateX(CovGate):
    """Arm A + X: reuse CovGate's tracker and Stage 1's staged solver."""
    def __init__(self, model, *, total_steps=500, seed=7, trace=False,
                 freeze_from=None, flip_telemetry=False):
        super().__init__(model, total_steps=total_steps, seed=seed, trace=trace,
                         freeze_from=freeze_from, flip_telemetry=flip_telemetry)
        self.x = [v.float() for v in self.evid]

    def _flip_potentials(self, i, e):
        # Stage 1 stages on X; never call direct admission, which caps V.
        if self.freeze_from is not None and self.step_n >= self.freeze_from:
            return self.x[i]
        self.x[i], deferred = _expbd_solve(
            self.x[i], e, self.evid[i], self.state[i], self.corr[self.layers[i]],
            return_deferred=True)
        if self.flip_telemetry:
            self.deferred_crossings += deferred
        return self.x[i]

    def _reset(self, i, e, up, dn, threshold):
        # Copied from EXPBD: reset X only on committed flips.
        e = super()._reset(i, e, up, dn, threshold)
        self.x[i] = torch.where(up | dn, e.float(), self.x[i])
        return e


# ---------------------------------------------------------------- one cell
def run_cell(task, trainer_name=None, steps=None, bs=256, dim=64, votes=16, gate=True,
             gamma=None, tau=64, eval_every=100, trace=False, freeze_from=None,
             stagger=False, servo=False, kawasaki=False,
             lowbit_dw=0, row_gate=False, counter_bits=8,
             ternary_dw=False, b_filter=0.0, alpha_beta_adamw=False, *, trainer=None, flip_schedule="sync", sync_steps=500,
             seed=None, held_seed=None, held_n=None, diagnostics=False, expbd_identity=False,
             tau_defer=63.99, covgate_identity=False, flip_telemetry=False):
    """Run a cell with optional paired seeds.

    seed controls model init, BiVote randomness and the training stream.
    held_seed and held_n independently override the fixed held exam.
    None preserves each corresponding legacy default.
    diagnostics=True adds run-wide committed binary flip telemetry (no PWM
    previews or transient changes). No multi-flip events means a null shock
    ratio; non-binary trainers have no binary row observations.
    bin-expbd fixes the shipping stack at gamma=0.98, tau=64 and
    recalibrated Route A; expbd_identity=True removes only correlations.
    bin-covgate uses the same stack with direct vote admission;
    covgate_identity=True bypasses admission (including the row cap).
    tau_defer sets the fractional vote cap; flip_telemetry enables its diagnostics.
    bin-covgate-x stages crossings on X instead and never caps deferred votes.
    """
    _validate_flip_schedule(flip_schedule)
    # Accept the Colab-facing trainer keyword while retaining trainer_name.
    if trainer is not None:
        if trainer_name is not None and trainer_name != trainer:
            raise ValueError("trainer and trainer_name disagree")
        trainer_name = trainer
    if trainer_name is None or steps is None:
        raise TypeError("trainer and steps are required")
    if trainer_name in ("bin-covgate", "bin-covgate-x"):
        diagnostics = diagnostics or flip_telemetry
    if gamma is None:
        gamma = 0.98 if trainer_name in ("bin-expbd", "bin-covgate", "bin-covgate-x") else 0.95
    if trainer_name in ("bin-covgate", "bin-covgate-x") and (gamma != 0.98 or tau != 64):
        raise ValueError(f"{trainer_name} requires gamma=0.98 and tau=64")
    if covgate_identity and trainer_name != "bin-covgate":
        raise ValueError("covgate_identity requires bin-covgate")
    if expbd_identity and trainer_name != "bin-expbd":
        raise ValueError("expbd_identity requires bin-expbd")
    if trainer_name == "bin-expbd" and (gamma != 0.98 or tau != 64):
        raise ValueError("E-XPBD Stage 1 requires gamma=0.98 and tau=64")

    if not 0.0 <= b_filter < 1.0:
        raise ValueError("b_filter must satisfy 0.0 <= b_filter < 1.0")
    if stagger and kawasaki:
        raise ValueError("stagger and kawasaki cannot be combined: phased resets cause swap oscillation")
    if (stagger or servo or kawasaki or lowbit_dw or row_gate or counter_bits != 8 or ternary_dw or b_filter or (alpha_beta_adamw and trainer_name not in ("bin-expbd", "bin-covgate", "bin-covgate-x")) or flip_schedule != "sync") and trainer_name not in (
            "bin-bivote", "bin-muonbivote", "bin-pwm"):
        raise ValueError("BiVote variant flags require a BiVote trainer")
    torch.manual_seed(1234 if seed is None else seed)  # same init across trainers
    bivote_seed = {} if seed is None else {"seed": seed}
    model = Tiny(d=dim)
    if trainer_name == "ste":
        tr = STE(model)
    elif trainer_name == "ternary":
        tr = Vote(model, "ternary", votes=32)
    elif trainer_name == "bin-covgate":
        tr = CovGate(model, total_steps=steps, trace=trace, freeze_from=freeze_from,
                     tau_defer=tau_defer, covgate_identity=covgate_identity,
                     flip_telemetry=diagnostics, **bivote_seed)
        alpha_beta_adamw = True
    elif trainer_name == "bin-covgate-x":
        tr = CovGateX(model, total_steps=steps, trace=trace, freeze_from=freeze_from,
                      flip_telemetry=diagnostics, **bivote_seed)
        alpha_beta_adamw = True
    elif trainer_name == "bin-expbd":
        tr = EXPBD(model, total_steps=steps, trace=trace, freeze_from=freeze_from,
                   expbd_identity=expbd_identity, **bivote_seed)
        alpha_beta_adamw = True
    elif trainer_name == "bin-bivote":
        tr = BiVote(model, gamma=gamma, tau=tau, total_steps=steps,
                    trace=trace, freeze_from=freeze_from, stagger=stagger,
                    servo=servo, kawasaki=kawasaki, lowbit_dw=lowbit_dw,
                    row_gate=row_gate, counter_bits=counter_bits,
                    ternary_dw=ternary_dw, b_filter=b_filter,
                    alpha_beta_adamw=alpha_beta_adamw, flip_schedule=flip_schedule,
                    sync_steps=sync_steps, **bivote_seed)
    elif trainer_name == "bin-muonbivote":
        tr = BiVote(model, gamma=gamma, tau=tau, total_steps=steps, ortho=True,
                    stagger=stagger, servo=servo, kawasaki=kawasaki, lowbit_dw=lowbit_dw,
                    row_gate=row_gate, counter_bits=counter_bits,
                    ternary_dw=ternary_dw, b_filter=b_filter,
                    alpha_beta_adamw=alpha_beta_adamw, flip_schedule=flip_schedule,
                    sync_steps=sync_steps, **bivote_seed)
    elif trainer_name == "bin-pwm":
        tr = BiVote(model, gamma=gamma, tau=tau, total_steps=steps,
                    ortho=True, pwm=True, stagger=stagger, servo=servo,
                    kawasaki=kawasaki, lowbit_dw=lowbit_dw,
                    row_gate=row_gate, counter_bits=counter_bits,
                    ternary_dw=ternary_dw, b_filter=b_filter,
                    alpha_beta_adamw=alpha_beta_adamw, flip_schedule=flip_schedule,
                    sync_steps=sync_steps, **bivote_seed)
    elif trainer_name.startswith("bin-"):
        tr = Vote(model, "binary", offset=trainer_name[4:], votes=votes, gate=gate)
    else:
        raise ValueError(trainer_name)
    diag = _FlipDiagnostics(tr.layers if trainer_name.startswith("bin-") else []) if diagnostics else None
    rng = random.Random(555 + TASKS.index(task) if seed is None else seed)
    held = held_set(task, n=256 if held_n is None else held_n, seed=held_seed)
    curve, t90, t0 = [], None, time.time()
    loss150 = None
    probe100 = probe450 = None
    threshold_snapshots, eta_mult_history = {}, []
    prng = random.Random(31337 + TASKS.index(task))
    xp, yp = make_batch(task, prng, 256)
    for step in range(1, steps + 1):
        x, y = make_batch(task, rng, bs)
        tr.begin()
        if diag is not None:
            diag.active = True
            before = [st.clone() for st in tr.state] if diag.layers else []
        loss = F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1))
        if diag is not None:
            diag.active = False
        loss.backward()
        if flip_schedule == "sync":
            tr.finish(model, done=step / steps)
        else:
            def refresh_votes():
                F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1)).backward()
            tr.finish(model, done=step / steps, refresh_votes=refresh_votes)
        if diag is not None:
            diag.record(before, tr.state if diag.layers else [])
        if servo:
            eta_mult_history.append(tr.eta_mult.copy())
            if step in (100, 250, 500):
                threshold_snapshots[str(step)] = [t.flatten().tolist() for t in tr.thresholds]
        if step == 150: loss150 = round(float(loss), 4)
        if step == 100:
            with torch.no_grad():
                probe100 = round(float(F.cross_entropy(
                    model(xp).reshape(-1, VOCAB), yp.reshape(-1))), 4)
        if step == 450:
            with torch.no_grad():
                probe450 = round(float(F.cross_entropy(
                    model(xp).reshape(-1, VOCAB), yp.reshape(-1))), 4)
        if step % eval_every == 0 or step == steps:
            em = exact_match(model, held)
            curve.append([step, round(em, 4)])
            if t90 is None and em >= 0.90: t90 = step
    with torch.no_grad():
        probe = float(F.cross_entropy(model(xp).reshape(-1, VOCAB), yp.reshape(-1)))
    return {"task": task, "trainer": trainer_name, "dim": dim, "votes": votes,
            "gate": gate, "gamma": gamma, "tau": tau, "steps": steps,
            "exact_match": curve[-1][1], "steps_to_90": t90,
            "final_train_loss": round(probe, 4), "curve": curve,
            "loss150": loss150, "probe100": probe100, "probe450": probe450,
            "stagger": stagger, "servo": servo, "kawasaki": kawasaki,
            **({"alpha_beta_adamw": True} if alpha_beta_adamw else {}),
            "swaps": getattr(tr, "swaps", 0),
            "swap_flips": getattr(tr, "swap_flips", 0),
            **({"threshold_snapshots": threshold_snapshots,
                "eta_mult_history": eta_mult_history} if servo else {}),
            **({"lowbit_dw": lowbit_dw, "row_gate": row_gate,
                "counter_bits": counter_bits, "tau_scale": tr.tau_scale,
                "effective_tau": tr.effective_tau}
               if lowbit_dw or row_gate or counter_bits != 8 else {}),
            **({"ternary_dw": ternary_dw, "b_filter": b_filter}
               if ternary_dw or b_filter else {}),
            "buckets": getattr(tr, "buckets", None),
            **({"flip_schedule": flip_schedule,
                "total_flip_count": tr.total_flip_count,
                "flip_reversal_rate_4step": tr.flip_reversal_rate_4step}
               if isinstance(tr, BiVote) else {}),
            **({"sync_steps": sync_steps} if flip_schedule == "hybrid" else {}),
            "flips": tr.flips, "bit_balance": tr.balance(),
            "wall_s": round(time.time() - t0, 1),
            **({"expbd_identity": expbd_identity} if trainer_name == "bin-expbd" else {}),
            **({"tau_defer": tau_defer, "covgate_identity": covgate_identity}
               if trainer_name == "bin-covgate" else {}),
            **({"diagnostics": {**diag.result(),
                               **({"deferred_crossings": tr.deferred_crossings}
                                  if trainer_name in ("bin-covgate", "bin-covgate-x") else {})}}
               if diag is not None else {})}

def main():
    torch.set_num_threads(1)  # measured: threads=1 is ~6x faster here
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="A")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--only", default="")
    ap.add_argument("--best", default="bin-routeA")
    for flag in ("stagger", "servo", "kawasaki"):
        ap.add_argument("--" + flag, action="store_true")
    ap.add_argument("--lowbit-dw", type=int, choices=(0, 1, 2), default=0)
    ap.add_argument("--row-gate", action="store_true")
    ap.add_argument("--counter-bits", type=int, choices=(4, 8), default=8)
    ap.add_argument("--alpha-beta-adamw", action="store_true")
    ap.add_argument("--ternary-dw", action="store_true")
    ap.add_argument("--b-filter", type=float, default=0.0)
    ap.add_argument("--flip-schedule", choices=FLIP_SCHEDULES, default="sync")
    ap.add_argument("--sync-steps", type=int, default=500)
    ap.add_argument("--tau-defer", type=float, default=63.99)
    ap.add_argument("--covgate-identity", action="store_true")
    ap.add_argument("--flip-telemetry", action="store_true")
    args = ap.parse_args()
    cells = []
    if args.stage == "A":
        trainers = ["ste", "ternary", "bin-raw", "bin-half", "bin-center",
                    "bin-routeA", "bin-bivote", "bin-muonbivote", "bin-pwm"]
        if "bin-covgate-x" in args.only:
            trainers.append("bin-covgate-x")
        elif "bin-covgate" in args.only:
            trainers.append("bin-covgate")
        for task in TASKS:
            for tn in trainers:
                cells.append((task, tn, {}))
    else:  # stage B: improve the winning binary config
        b = args.best
        for task in TASKS:
            if b in ("bin-covgate", "bin-covgate-x"):
                cells.append((task, b, {}))
                continue
            if b == "bin-bivote":
                cells.append((task, b, {"gamma": 0.92}))
                cells.append((task, b, {"gamma": 0.98}))
                cells.append((task, b, {"tau": 48}))
                cells.append((task, b, {"tau": 96}))
            else:
                cells.append((task, b, {"votes": 8}))
                cells.append((task, b, {"votes": 32}))
                cells.append((task, b, {"gate": False}))
            cells.append((task, b, {"dim": 88}))  # ~equal bytes vs ternary d64
    path = os.path.join(HERE, "results.json")
    results = json.load(open(path)) if os.path.exists(path) else []
    for task, tn, kw in cells:
        tag = f"{task}/{tn}/{kw}"
        if args.only and args.only not in tag: continue
        if any((args.stagger, args.servo, args.kawasaki,
                args.lowbit_dw, args.row_gate, args.counter_bits != 8,
                args.ternary_dw, args.b_filter, args.alpha_beta_adamw,
                args.flip_schedule != "sync")):
            if tn not in ("bin-bivote", "bin-muonbivote", "bin-pwm"):
                continue
            kw.update(stagger=args.stagger, servo=args.servo, kawasaki=args.kawasaki,
                      lowbit_dw=args.lowbit_dw, row_gate=args.row_gate,
                      counter_bits=args.counter_bits, ternary_dw=args.ternary_dw,
                      b_filter=args.b_filter, alpha_beta_adamw=args.alpha_beta_adamw,
                      flip_schedule=args.flip_schedule, sync_steps=args.sync_steps)
        if tn == "bin-covgate":
            kw.update(tau_defer=args.tau_defer, covgate_identity=args.covgate_identity,
                      flip_telemetry=args.flip_telemetry)
        if tn == "bin-covgate-x":
            kw.update(flip_telemetry=args.flip_telemetry)
        r = run_cell(task, tn, args.steps, **kw)
        r["stage"] = args.stage
        results.append(r)
        json.dump(results, open(path, "w"), indent=1)
        print(f"DONE {tag} em={r['exact_match']} t90={r['steps_to_90']} "
              f"loss={r['final_train_loss']} flips={r['flips']} "
              f"swaps={r['swaps']} swap_flips={r['swap_flips']} bal={r['bit_balance']} wall={r['wall_s']}s", flush=True)
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
