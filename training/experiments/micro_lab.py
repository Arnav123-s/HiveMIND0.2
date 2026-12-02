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

def held_set(task, n=256):
    rng = random.Random(9000 + TASKS.index(task))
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

SPLIT_K = 8
SPLIT_HELD = 3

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
    """
    def __init__(self, model, gamma=0.95, tau=64, eta0=12.0, eta_min=1.5,
                 total_steps=500, lr_ab=3e-4, lr_shared=1e-3, seed=7,
                 ortho=False, pwm=False, trace=False, freeze_from=None,
                 stagger=False, servo=False, kawasaki=False, split_filter=False):
        self.split_filter = split_filter
        self.stagger, self.servo, self.kawasaki = stagger, servo, kawasaki
        self.thresholds = []  # one FP32 value per row, only with servo
        self.flip_ema = []    # another FP32 value per row (8 bytes/row total)
        self.swaps = 0
        self.swap_flips = 0
        self.ortho, self.pwm = ortho, pwm
        self.trace, self.freeze_from = trace, freeze_from
        self.gamma, self.tau, self.eta0, self.eta_min = gamma, tau, eta0, eta_min
        self.total, self.step_n = total_steps, 0
        self.t = 0  # PWM comparator step index
        self.layers = model.qlinears()
        own = {id(m.weight) for m in self.layers}
        self.state, self.log_a, self.beta, self.evid = [], [], [], []
        self.eta_mult = []
        self.flips = 0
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
                self.log_a.append(nn.Parameter(
                    torch.full((w0.shape[0],), math.log(2.0 / math.sqrt(n)))))
                self.beta.append(nn.Parameter(
                    torch.full((w0.shape[0],), -1.0 / math.sqrt(n))))
                self.state.append((w0 > 0).float())
                self.evid.append(torch.randint(
                    -32, 33, w0.shape, dtype=torch.int16, generator=gen))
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
        self.opt = torch.optim.AdamW(
            [{"params": shared, "lr": lr_shared},
             {"params": self.log_a + self.beta, "lr": lr_ab}], betas=(0.9, 0.95))
        self.rng = torch.Generator().manual_seed(seed + 1)
        if split_filter:
            # The effective counter retains the original initialization.
            self.c_mean = [e.float() for e in self.evid]
            self.c_res = [torch.zeros_like(c) for c in self.c_mean]
            self.mean_vote = [torch.zeros_like(c) for c in self.c_mean]
        self.install()
    def _raw_vote(self, g):
        gv = ns3(g) if self.ortho else g
        rms = gv.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
        return (-gv / rms).clamp(-3, 3)

    def _batch_votes(self, model, batch):
        model.zero_grad(set_to_none=True)
        x, y = batch
        loss = F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1))
        grads = torch.autograd.grad(loss, [m.weight for m in self.layers])
        return [self._raw_vote(g) for g in grads]

    def estimate_mean(self, model, live_batch, draw_batch, draw_held=None):
        """Use the live backward as sample one; retain its grads for finish."""
        self.begin()
        model.zero_grad(set_to_none=True)
        x, y = live_batch
        loss = F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1))
        loss.backward()
        live_grads = [(p, p.grad) for p in model.parameters()]
        for m, layer in zip(self.mean_vote, self.layers):
            m.copy_(self._raw_vote(layer.weight.grad))
        for _ in range(SPLIT_K - 1):
            for m, v in zip(self.mean_vote, self._batch_votes(model, draw_batch())):
                m.add_(v)
        for m in self.mean_vote:
            m.div_(SPLIT_K)
        ratio = None
        if draw_held is not None:
            err2 = fresh2 = 0.0
            for _ in range(SPLIT_HELD):
                for m, v in zip(self.mean_vote, self._batch_votes(model, draw_held())):
                    err2 += float((m - v).square().sum())
                    fresh2 += float(v.square().sum())
            ratio = math.sqrt(err2 / max(fresh2, 1e-30))
        # set_to_none above leaves the saved live tensors intact.
        for p, grad in live_grads:
            p.grad = grad
        return loss.detach(), ratio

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
        return self.thresholds[i] if self.servo else self.tau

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
        e = torch.where(up, torch.full_like(e, 32), e)
        return torch.where(dn, torch.full_like(e, -32), e)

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
    def _eff(self, i):
        a = self.log_a[i].exp()
        bits = self._bits_for_install(i)
        if len(self._inst_bits) == i: self._inst_bits.append(bits)
        else: self._inst_bits[i] = bits
        return a[:, None] * bits + self.beta[i][:, None], a
    def install(self):
        with torch.no_grad():
            for i, m in enumerate(self.layers):
                m.weight.data.copy_(self._eff(i)[0])
    def begin(self): self.opt.zero_grad(set_to_none=True)
    def finish(self, model, done=0.0):
        self.step_n += 1
        self.t = self.step_n  # next forward uses comparator index = step_n
        eta = self.eta0 + (self.eta_min - self.eta0) * min(1.0, self.step_n / self.total)
        frozen = self.freeze_from is not None and self.step_n >= self.freeze_from
        with torch.no_grad():
            for i, m in enumerate(self.layers):
                g = m.weight.grad
                if g is None: continue
                a = self.log_a[i].exp()
                inst = self._inst_bits[i]  # bits actually used this step
                self.log_a[i].grad = (g * (a[:, None] * inst)).sum(dim=1)
                self.beta[i].grad = g.sum(dim=1)
                gt = self._raw_vote(g)
                if self.split_filter:
                    scale = eta * self.eta_mult[i]
                    mean = self.mean_vote[i]
                    self.c_mean[i].mul_(0.98).add_(mean, alpha=0.25 * scale)
                    self.c_res[i].mul_(0.92).add_(gt - mean,
                                                  alpha=scale * math.sqrt(SPLIT_K / (SPLIT_K - 1)))
                    val = self.c_mean[i] + self.c_res[i]
                else:
                    val = self.gamma * self.evid[i].float() \
                        + eta * self.eta_mult[i] * gt
                fl = torch.floor(val)
                frac = val - fl
                sr = fl + (torch.rand(val.shape, generator=self.rng) < frac).float()
                e = sr.clamp(-127, 127).to(torch.int16)
                st = self.state[i]
                threshold = self._threshold(i)
                up = (st == 0) & (e >= threshold)
                dn = (st == 1) & (e <= -threshold)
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
                if self.split_filter:
                    # Quantize the sum once, using the original stochastic
                    # rounding/clamp. Carry its correction in the slow counter
                    # so the stored sum tracks the effective integer evidence.
                    # On any flip discard both histories and use the same reset.
                    self.c_mean[i].copy_(torch.where(flip, e.float(),
                                                     e.float() - self.c_res[i]))
                    self.c_res[i].masked_fill_(flip, 0)
                self.evid[i] = e
            if self.trace and self.step_n % 50 == 0:
                tot = sum(s.numel() for s in self.state)
                bu = int(sum(int(x.sum()) for x in self._bseen))
                cu = int(sum(int(x.sum()) for x in self._seen))
                self.buckets.append([self.step_n, self._bflips, bu,
                                     round(cu / tot, 4), round((self.flips + self.swap_flips) / tot, 4)])
                self._bflips = 0
                self._bseen = [torch.zeros_like(x) for x in self._bseen]
        self.opt.step()
        self.install()
    def balance(self):
        return round(float(torch.cat([s.reshape(-1) for s in self.state]).mean()), 4)

# ---------------------------------------------------------------- one cell
def run_cell(task, trainer_name, steps, bs=256, dim=64, votes=16, gate=True,
             gamma=0.95, tau=64, eval_every=100, trace=False, freeze_from=None,
             stagger=False, servo=False, kawasaki=False, split_filter=False,
             seed=1234):
    if stagger and kawasaki:
        raise ValueError("stagger and kawasaki cannot be combined: phased resets cause swap oscillation")
    if (stagger or servo or kawasaki or split_filter) and trainer_name not in (
            "bin-bivote", "bin-muonbivote", "bin-pwm"):
        raise ValueError("BiVote variant flags require a BiVote trainer")
    torch.manual_seed(seed)  # same init for every trainer on this task/dim
    model = Tiny(d=dim)
    if trainer_name == "ste":
        tr = STE(model)
    elif trainer_name == "ternary":
        tr = Vote(model, "ternary", votes=32)
    elif trainer_name == "bin-bivote":
        tr = BiVote(model, gamma=gamma, tau=tau, total_steps=steps,
                    trace=trace, freeze_from=freeze_from, stagger=stagger,
                    servo=servo, kawasaki=kawasaki, split_filter=split_filter, seed=seed - 1227)
    elif trainer_name == "bin-muonbivote":
        tr = BiVote(model, gamma=gamma, tau=tau, total_steps=steps, ortho=True,
                    stagger=stagger, servo=servo, kawasaki=kawasaki, split_filter=split_filter, seed=seed - 1227)
    elif trainer_name == "bin-pwm":
        tr = BiVote(model, gamma=gamma, tau=tau, total_steps=steps,
                    ortho=True, pwm=True, stagger=stagger, servo=servo,
                    kawasaki=kawasaki, split_filter=split_filter, seed=seed - 1227)
    elif trainer_name.startswith("bin-"):
        tr = Vote(model, "binary", offset=trainer_name[4:], votes=votes, gate=gate)
    else:
        raise ValueError(trainer_name)
    rng = random.Random(seed - 679 + TASKS.index(task))  # same data stream per task
    held = held_set(task)
    if split_filter:
        # Independent streams for the seven extra estimates and held-out accuracy.
        est_rng = random.Random(seed + 100000 + TASKS.index(task))
        acc_rng = random.Random(seed + 200000 + TASKS.index(task))
        accuracy = []
    curve, t90, t0 = [], None, time.time()
    loss150 = None
    probe100 = probe450 = None
    threshold_snapshots, eta_mult_history = {}, []
    prng = random.Random(31337 + TASKS.index(task))
    xp, yp = make_batch(task, prng, 256)
    for step in range(1, steps + 1):
        x, y = make_batch(task, rng, bs)
        if split_filter:
            check = step in (1, max(1, steps // 2), steps)
            loss, ratio = tr.estimate_mean(
                model, (x, y), lambda: make_batch(task, est_rng, bs),
                (lambda: make_batch(task, acc_rng, bs)) if check else None)
            if check:
                accuracy.append({"step": step, "relative_rms": ratio})
        else:
            tr.begin()
            loss = F.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1))
            loss.backward()
        tr.finish(model, done=step / steps)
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
            "swaps": getattr(tr, "swaps", 0),
            "swap_flips": getattr(tr, "swap_flips", 0),
            **({"threshold_snapshots": threshold_snapshots,
                "eta_mult_history": eta_mult_history} if servo else {}),
            **({"split_filter": True, "split_k": SPLIT_K,
                "m_t_accuracy": accuracy, "m_t_accuracy_batches": SPLIT_HELD}
               if split_filter else {}),
            "buckets": getattr(tr, "buckets", None),
            "flips": tr.flips, "bit_balance": tr.balance(),
            "wall_s": round(time.time() - t0, 1)}

def main():
    torch.set_num_threads(1)  # measured: threads=1 is ~6x faster here
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="A")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--only", default="")
    ap.add_argument("--best", default="bin-routeA")
    ap.add_argument("--split-filter", action="store_true")
    ap.add_argument("--seed", type=int, default=1234)
    for flag in ("stagger", "servo", "kawasaki"):
        ap.add_argument("--" + flag, action="store_true")
    args = ap.parse_args()
    cells = []
    if args.stage == "A":
        trainers = ["ste", "ternary", "bin-raw", "bin-half", "bin-center",
                    "bin-routeA", "bin-bivote", "bin-muonbivote", "bin-pwm"]
        for task in TASKS:
            for tn in trainers:
                cells.append((task, tn, {}))
    else:  # stage B: improve the winning binary config
        b = args.best
        for task in TASKS:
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
        if any((args.stagger, args.servo, args.kawasaki, args.split_filter)):
            if tn not in ("bin-bivote", "bin-muonbivote", "bin-pwm"):
                continue
            kw.update(stagger=args.stagger, servo=args.servo, kawasaki=args.kawasaki,
                      split_filter=args.split_filter)
        r = run_cell(task, tn, args.steps, seed=args.seed, **kw)
        r["stage"] = args.stage
        results.append(r)
        json.dump(results, open(path, "w"), indent=1)
        print(f"DONE {tag} em={r['exact_match']} t90={r['steps_to_90']} "
              f"loss={r['final_train_loss']} flips={r['flips']} "
              f"swaps={r['swaps']} swap_flips={r['swap_flips']} bal={r['bit_balance']} wall={r['wall_s']}s", flush=True)
        if args.split_filter:
            print(f"m_t accuracy (K={SPLIT_K}): {r['m_t_accuracy']}", flush=True)
    print("ALL DONE", flush=True)

if __name__ == "__main__":
    main()
