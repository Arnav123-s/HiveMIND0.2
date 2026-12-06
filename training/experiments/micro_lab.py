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
import argparse, hashlib, json, math, os, random, time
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

# Keep TASKS frozen: its indices are legacy RNG seeds and CLI sweep order.
MIX_COUNTS = {"mul": 77, "add": 56, "sub": 56, "copyrev": 41, "logic": 26}
# Explicit requested bench protocol; leave the pinned legacy mix untouched.
LOCKED_MIX_COUNTS = {"add": 77, "sub": 56, "mul": 56, "logic": 41, "copyrev": 26}
LOCKED_MUL_N = 90 * 10  # exactly two digits times one digit (including zero)
MIX_MARKERS = {task: chr(i + 1) for i, task in enumerate(TASKS)}
MIX_OPERATORS = {"add": "+", "sub": "-", "mul": "*"}
MIX_HELD_SEED = 777000
MIX_HELD_N = 2048
MIX_PROBE_N = 1000


def mix_prompt(task, prompt):
    """Reserve ASCII bytes 1–5 (unused by the generators, padding or NL)."""
    if task in MIX_OPERATORS:
        prompt = prompt.replace(MIX_OPERATORS[task], "|")
    return MIX_MARKERS[task] + prompt


def _locked_example(task, rng):
    if task == "mul":
        a, b = _num(rng, 2), _num(rng, 1)
        return f"{a}*{b}", str(a * b)
    return gen_example(task, rng)


def mix_examples(rng, bs, *, locked=False):
    counts = LOCKED_MIX_COUNTS if locked else MIX_COUNTS
    if bs != sum(counts.values()):
        raise ValueError("mix5 requires batch size 256")
    tasks = [task for task, count in counts.items() for _ in range(count)]
    rng.shuffle(tasks)
    for task in tasks:
        prompt, answer = (_locked_example if locked else gen_example)(task, rng)
        yield mix_prompt(task, prompt), answer


def mix_held_set(n=MIX_HELD_N, seed=MIX_HELD_SEED, *, locked=False):
    if locked:
        return {task: [(mix_prompt(task, p), a) for p, a in
                       held_set(task, min(n, LOCKED_MUL_N) if task == "mul" else n,
                                seed=seed, locked=True)] for task in TASKS}
    return {task: [(mix_prompt(task, p), a) for p, a in held_set(task, n, seed=seed)]
            for task in TASKS}


def marker_probe_pairs(n=MIX_PROBE_N, seed=MIX_HELD_SEED + 1, *, locked=False):
    """Draw distinct pairs in the common arithmetic support (0 <= b <= a <= 99).

    Sample from the existing MUL generator, rejecting negative SUB results.
    Use an independent RNG, never the training or held-set RNG object.
    The locked profile has only 900 common pairs; cap the panel accordingly.
    """
    if locked:
        n = min(n, LOCKED_MUL_N)
    rng = random.Random(seed)
    seen, pairs = set(), []
    while len(pairs) < n:
        prompt, _ = (_locked_example if locked else gen_example)("mul", rng)
        a, b = map(int, prompt.split("*"))
        if b <= a and (a, b) not in seen:
            seen.add((a, b))
            pairs.append((a, b))
    return pairs


def marker_probe_examples(pairs):
    """Three prompts for each pair, differing only at byte zero."""
    return {task: [(MIX_MARKERS[task] + f"{a}|{b}", str(op(a, b)))
                   for a, b in pairs]
            for task, op in (("add", lambda a, b: a + b),
                             ("sub", lambda a, b: a - b),
                             ("mul", lambda a, b: a * b))}


def marker_obedience(correct):
    """Fraction of marked presentations correct, conditional on a solvable pair.

    correct is a sequence of [ADD, SUB, MUL] boolean rows. A pair is eligible
    if any of its three presentations is correct. No eligible pairs => None.
    """
    eligible = [row for row in correct if any(row)]
    hits = sum(sum(row) for row in eligible)
    return {"accuracy": hits / (3 * len(eligible)) if eligible else None,
            "eligible_pairs": len(eligible), "total_pairs": len(correct),
            "correct_presentations": hits}


def held_set(task, n=256, *, seed=None, locked=False):
    if locked and task == "mul" and n > LOCKED_MUL_N:
        raise ValueError("locked MUL has only 900 distinct examples")
    rng = random.Random(9000 + TASKS.index(task) if seed is None else seed)
    seen, out = set(), []
    while len(out) < n:
        p, a = (_locked_example if locked else gen_example)(task, rng)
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
    def forward(self, x, pad_mask=None, pos_off=None, doses=None):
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
        if doses is None:
            x = x + self.proj(h2)
            x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
            return x
        # Exact exit actuator from 129313f: FFN sees unscaled attention.
        attn = self.proj(h2)
        ff = self.fc2(F.gelu(self.fc1(self.ln2(x + attn))))
        gains = doses.repeat_interleave(16, dim=-1)[:, None, :]
        return (x + attn * gains) + ff * gains

class Tiny(nn.Module):
    def __init__(self, d=64, layers=3, heads=4):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(CTX, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.lnf = nn.LayerNorm(d)
        self.d = d
    def enable_constant_gains(self):
        if self.d != 64:
            raise ValueError("CONSTANT requires dim=64")
        # Keep the original redundant parameterization and optimizer dynamics;
        # do not replace it with four independently optimized scalars.
        with torch.random.fork_rng(devices=[]):
            self.dose_head = nn.Linear(self.d, 4)
        nn.init.zeros_(self.dose_head.weight)
        nn.init.zeros_(self.dose_head.bias)

    def doses(self, context_embedding):
        # Same constant arm as 129313f. Shape/dtype only, never token values.
        context_embedding = torch.ones_like(context_embedding)
        return (1.0 + self.dose_head(context_embedding)).clamp(0.5, 1.5)

    def forward(self, x, pad_mask=None, pos_off=None):
        T = x.shape[1]
        pos = torch.arange(T)[None, :]
        if pos_off is not None:
            pos = (pos - pos_off[:, None]).clamp(min=0)
        if hasattr(self, "dose_head"):
            embedded = self.tok(x)
            doses = self.doses(embedded[:, 0])
            h = embedded + self.pos(pos)
            for b in self.blocks:
                h = b(h, pad_mask, pos_off, doses=doses)
        else:
            h = self.tok(x) + self.pos(pos)
            for b in self.blocks:
                h = b(h, pad_mask, pos_off)
        return F.linear(self.lnf(h), self.tok.weight)
    def qlinears(self):
        return [m for m in self.modules() if isinstance(m, QLinear)]

# ---------------------------------------------------------------- batching
def make_batch(task, rng, bs, *, locked=False):
    seqs, masks = [], []
    if task == "mix5":
        examples = mix_examples(rng, bs, locked=True) if locked else mix_examples(rng, bs)
    else:
        examples = (gen_example(task, rng) for _ in range(bs))
    for p, a in examples:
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
def _exact_match_flags(model, held):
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
    correct = [bytes(gen[i]).decode("ascii", "replace") == a
               for i, (_, a) in enumerate(held)]
    model.train()
    return correct


def exact_match(model, held):
    return sum(_exact_match_flags(model, held)) / len(held)


def _mix_exact_match_flags(model, held):
    # Bound eval memory for the larger exam, without padding or teacher forcing.
    return [ok for start in range(0, len(held), 256)
            for ok in _exact_match_flags(model, held[start:start + 256])]


def mix_evaluate(model, held, probe):
    per_task = {}
    for task, examples in held.items():
        per_task[task] = sum(_mix_exact_match_flags(model, examples)) / len(examples)
    correct = [_mix_exact_match_flags(model, probe[task]) for task in ("add", "sub", "mul")]
    return sum(per_task.values()) / len(per_task), per_task, marker_obedience(list(zip(*correct)))


def _answer_loss(logits, targets):
    """Give every example equal weight; NL is the answer terminator as before."""
    ce = F.cross_entropy(logits.reshape(-1, VOCAB), targets.reshape(-1),
                         reduction="none").reshape_as(targets)
    return (ce.sum(dim=1) / (targets != -100).sum(dim=1)).mean()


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
                 flip_schedule="sync", sync_steps=500, raw_grad_gate=False,
                 raw_grad_gate_veto_clamp="none"):
        _validate_flip_schedule(flip_schedule)
        if flip_schedule != "sync" and kawasaki:
            raise ValueError("phased flip_schedule cannot be combined with kawasaki swaps")
        if sync_steps < 0:
            raise ValueError("sync_steps must be nonnegative")
        if raw_grad_gate and (not ortho or pwm or kawasaki):
            raise ValueError("raw_grad_gate requires MuonBiVote without PWM or Kawasaki swaps")
        if raw_grad_gate_veto_clamp not in ("none", "tau"):
            raise ValueError("raw_grad_gate_veto_clamp must be 'none' or 'tau'")
        self.raw_grad_gate = raw_grad_gate
        self.raw_grad_gate_veto_clamp = raw_grad_gate_veto_clamp
        if raw_grad_gate:
            self.raw_grad_stats = {"candidates": 0, "vetoes": 0,
                                   "per_layer_vetoes": [0] * len(model.qlinears())}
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
        self.margin_scale = None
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
                # Capture the fresh effective-weight gradient before vote transforms.
                raw_grad = g.detach().clone() if self.raw_grad_gate else None
                e = self._vote_evidence(i, g, eta)
                active = None
                if self.row_gate:
                    active, self._row_cursors[i] = _active_rows(g, self._row_cursors[i])
                if active is not None:
                    e = torch.where(active, e, self.evid[i])
                st = self.state[i]
                threshold = self._threshold(i)
                up = (st == 0) & (e >= threshold)
                dn = (st == 1) & (e <= -threshold)
                if active is not None:
                    up, dn = up & active, dn & active
                if frozen:
                    up = torch.zeros_like(up); dn = torch.zeros_like(dn)
                if self.raw_grad_gate:
                    up, dn, e = self._raw_grad_masks(i, raw_grad, a, up, dn, e, threshold)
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

    def _raw_grad_masks(self, i, raw_grad, alpha, up, dn, e, threshold):
        # W = alpha * bit + beta. The bit-only delta is +alpha for up
        # and -alpha for down, at the scale used in this step's forward.
        # Compare signs rather than multiply tiny floats (which can underflow).
        # Zero or NaN gradients/scales do not agree with either direction.
        descent_up = ((raw_grad < 0) & (alpha[:, None] > 0)
                      | (raw_grad > 0) & (alpha[:, None] < 0))
        descent_dn = ((raw_grad > 0) & (alpha[:, None] > 0)
                      | (raw_grad < 0) & (alpha[:, None] < 0))
        veto = (up & ~descent_up) | (dn & ~descent_dn)
        vetoes = int(veto.sum())
        self.raw_grad_stats["candidates"] += int((up | dn).sum())
        self.raw_grad_stats["vetoes"] += vetoes
        self.raw_grad_stats["per_layer_vetoes"][i] += vetoes
        # Default: filter only the flip masks. Optionally cap vetoed evidence
        # at the active threshold to prevent counter windup. Leave every
        # non-vetoed coordinate untouched, including the ordinary flip resets.
        if self.raw_grad_gate_veto_clamp == "tau":
            limit = torch.as_tensor(threshold, device=e.device, dtype=e.dtype)
            e = torch.where(veto, e.clamp(min=-limit, max=limit), e)
        return up & descent_up, dn & descent_dn, e

    def _vote_evidence(self, i, g, eta):
        raw_vote = self._lowbit_grads[i] if (self.lowbit_dw or self.ternary_dw or self.b_filter) else g
        gv = ns3(raw_vote) if self.ortho else raw_vote
        rms = gv.pow(2).mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
        gt = (-gv / rms).clamp(-3, 3)
        if self.margin_scale is None:
            val = self.gamma * self.evid[i].float() \
                + eta * self.eta_mult[i] * gt
        else:
            # Scale the already-clipped vote and slow the counter leak together.
            scale = self.margin_scale
            gamma_t = 1 - scale * (1 - self.gamma)
            val = gamma_t * self.evid[i].float() \
                + eta * self.eta_mult[i] * (gt * scale)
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
                    raw_grad = g.detach().clone() if self.raw_grad_gate else None
                    e = torch.where(select, self._vote_evidence(i, g, eta), self.evid[i])
                    threshold = self._threshold(i)
                    up = select & (st == 0) & (e >= threshold)
                    dn = select & (st == 1) & (e <= -threshold)
                    if frozen:
                        up.zero_(); dn.zero_()
                    if self.raw_grad_gate:
                        up, dn, e = self._raw_grad_masks(
                            i, raw_grad, self._alpha(i), up, dn, e, threshold)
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

# ---------------------------------------------------------------- one cell
def _margin_gated_loss(logits, targets, *, M_lo, M_hi, eps, rho_0, s_min):
    """Detached margin weights on exactly the CE-supervised positions."""
    targets = targets.reshape(-1)
    supervised = targets != -100
    logits = logits.reshape(-1, logits.shape[-1])[supervised]
    targets = targets[supervised]
    with torch.no_grad():
        true_logits = logits.gather(1, targets[:, None]).squeeze(1)
        other_logits = logits.detach().clone()
        other_logits.scatter_(1, targets[:, None], -torch.inf)
        margin = true_logits - other_logits.amax(dim=1)
        gates = eps + (1 - eps) * ((M_hi - margin) / (M_hi - M_lo)).clamp(0, 1)
        rho_t = gates.mean().item()
        # Avoid float32 representation error at the endpoints in telemetry.
        rho_t = max(eps, min(1.0, rho_t))
        s_t = max(s_min, min(1.0, rho_t / rho_0))
    loss = (gates * F.cross_entropy(logits, targets, reduction="none")).sum() / targets.numel()
    return loss, gates, rho_t, s_t


# Checkpoints are taken between updates, never during a phased update.
# Keep optimizer-owned Parameter identities intact when restoring.
_TRAINER_STATE = (
    "state", "count", "evid", "log_s", "log_a", "alpha", "alpha_0", "beta",
    "flips", "swaps", "swap_flips", "step_n", "t", "eta_mult", "thresholds",
    "flip_ema", "_row_cursors", "_last_flip", "_inst_bits", "_seen", "_bseen",
    "_bflips", "buckets", "total_flip_count", "reversed_flips", "margin_scale",
    "_lowbit_grads",
)
_TRAINER_RNG = ("rng", "_lowbit_rng", "_schedule_rng")


def _cell_state(model, tr, rng, config, step, history):
    return {
        "version": 1, "config": config, "step": step,
        "model": model.state_dict(),
        # Vote's QLinear gradients accumulate in the legacy implementation.
        "grads": [p.grad for p in model.parameters()],
        "trainer": {k: getattr(tr, k) for k in _TRAINER_STATE if hasattr(tr, k)},
        "optimizer": tr.opt.state_dict(),
        "trainer_rng": {k: getattr(tr, k).get_state() for k in _TRAINER_RNG
                        if getattr(tr, k, None) is not None},
        "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
        "data_rng": rng.getstate(), "history": history,
    }


def _restore_cell(state, model, tr, rng, config):
    if state["version"] != 1 or state["config"] != config:
        raise ValueError("checkpoint version or cell configuration mismatch")
    model.load_state_dict(state["model"])
    for p, grad in zip(model.parameters(), state["grads"]):
        p.grad = grad
    with torch.no_grad():
        for k, value in state["trainer"].items():
            if k in ("log_s", "log_a", "alpha", "beta"):
                for p, saved in zip(getattr(tr, k), value):
                    if p is not None:
                        p.copy_(saved)
            else:
                setattr(tr, k, value)
    tr.opt.load_state_dict(state["optimizer"])
    for k, value in state["trainer_rng"].items():
        getattr(tr, k).set_state(value)
    torch.set_rng_state(state["torch_rng"])
    random.setstate(state["python_rng"])
    rng.setstate(state["data_rng"])


def _state_digest(state):
    """Hash values, not serialization metadata or tensor storage identities."""
    h = hashlib.sha256()
    def visit(value):
        if isinstance(value, torch.Tensor):
            t = value.detach().cpu().contiguous()
            h.update(repr((str(t.dtype), tuple(t.shape))).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(value, dict):
            h.update(b"{")
            for key in sorted(value, key=repr):
                visit(key)
                visit(value[key])
            h.update(b"}")
        elif isinstance(value, (list, tuple)):
            h.update(b"[")
            for item in value:
                visit(item)
            h.update(b"]")
        else:
            h.update(repr(value).encode() + b";")
    visit({k: v for k, v in state.items() if k != "python_rng"})
    return h.hexdigest()


def run_cell(task, trainer_name=None, steps=None, bs=256, dim=64, votes=16, gate=True,
             gamma=None, tau=64, eval_every=None, trace=False, freeze_from=None,
             stagger=False, servo=False, kawasaki=False,
             lowbit_dw=0, row_gate=False, counter_bits=8,
             ternary_dw=False, b_filter=0.0, alpha_beta_adamw=False, *, trainer=None, flip_schedule="sync", sync_steps=500,
             seed=None, held_seed=None, held_n=None,
             margin_gate=False, M_lo=2.0, M_hi=5.0, eps=0.05,
             rho_0=0.25, s_min=0.35, flip_telemetry=False,
             checkpoint_path=None, checkpoint_step=None, resume_from=None,
             stop_at_checkpoint=False, state_digest=False, raw_grad_gate=False,
             raw_grad_gate_veto_clamp="none", final_held_n=None, final_held_seed=888000,
             arm="PLAIN", mix_profile="legacy"):
    """Run a cell with optional paired seeds.

    seed controls model init, BiVote randomness and the training stream.
    held_seed and held_n independently override the fixed held exam.
    None preserves each corresponding legacy seed default.
    arm="CONSTANT" enables the original RGB constant exit gains without
    carry/context tokens; "PLAIN" leaves the model unchanged.
    mix_profile="locked" explicitly selects the requested 30/22/22/16/10
    bench and exactly two-digit by one-digit MUL; legacy preserves 5291ed9.
    For mix5 only, final_held_n opts into a separately seeded final exam
    after the full schedule, capped at 1000 examples for MUL.
    margin_gate is an opt-in synchronous MuonBiVote update (gamma=0.98);
    the ungated default remains gamma=0.95. flip_telemetry records the
    per-step margin gate mean and counter scale when the gate is enabled.

    raw_grad_gate is an opt-in MuonBiVote flip veto using the fresh gradient
    of the effective weight and the signed row scale. By default, counters
    keep their ordinary no-flip update on a veto. Telemetry counts candidates
    and vetoes (per-layer vetoes follow model.qlinears() order).
    raw_grad_gate_veto_clamp="tau" saturates only vetoed counters at the
    active flip threshold; "none" keeps the ordinary no-flip update.
    The clamp option has no effect when the raw-gradient gate is disabled.

    steps is the absolute schedule horizon (including resumed steps). To split
    a 2000-step run, use steps=2000, checkpoint_step=1000, checkpoint_path=...
    and stop_at_checkpoint=True; then resume_from=... with steps=2000.
    Only margin settings (including gamma) and raw-gradient gate options may
    differ on resume. Raw gate telemetry is preserved in checkpoint history
    (not used for training); when enabled from a gate-off checkpoint it starts at zero.
    Load only checkpoints from trusted sources. state_digest adds a SHA-256
    state hash.
    """
    _validate_flip_schedule(flip_schedule)
    # Accept the Colab-facing trainer keyword while retaining trainer_name.
    if trainer is not None:
        if trainer_name is not None and trainer_name != trainer:
            raise ValueError("trainer and trainer_name disagree")
        trainer_name = trainer
    if trainer_name is None or steps is None:
        raise TypeError("trainer and steps are required")
    if not 0.0 <= b_filter < 1.0:
        raise ValueError("b_filter must satisfy 0.0 <= b_filter < 1.0")
    if stagger and kawasaki:
        raise ValueError("stagger and kawasaki cannot be combined: phased resets cause swap oscillation")
    if (stagger or servo or kawasaki or lowbit_dw or row_gate or counter_bits != 8 or ternary_dw or b_filter or alpha_beta_adamw or flip_schedule != "sync") and trainer_name not in (
            "bin-bivote", "bin-muonbivote", "bin-pwm"):
        raise ValueError("BiVote variant flags require a BiVote trainer")
    mix = task == "mix5"
    if arm not in ("PLAIN", "CONSTANT"):
        raise ValueError("arm must be PLAIN or CONSTANT")
    if arm == "CONSTANT" and (not mix or trainer_name != "bin-muonbivote" or dim != 64):
        raise ValueError("CONSTANT requires mix5, bin-muonbivote and dim=64")
    if mix_profile not in ("legacy", "locked") or (mix_profile == "locked" and not mix):
        raise ValueError("mix_profile must be legacy, or locked for mix5")
    locked = mix_profile == "locked"
    if eval_every is None:
        eval_every = 500 if mix else 100
    if mix:
        if trainer_name != "bin-muonbivote" or bs != 256:
            raise ValueError("mix5 requires bin-muonbivote and batch size 256")
        if margin_gate:
            raise ValueError("mix5 requires ordinary per-example answer loss, not margin_gate")
        held_seed = MIX_HELD_SEED if held_seed is None else held_seed
        held_n = MIX_HELD_N if held_n is None else held_n
        # LOGIC has 3 * 64 * 64 binary prompts plus 64 parity prompts.
        if final_held_n is not None and not 1 <= final_held_n <= 3 * 64 * 64 + 64:
            raise ValueError("final_held_n must be between 1 and 12352")
    if gamma is None:
        gamma = 0.98 if margin_gate or mix else 0.95
    if margin_gate and (trainer_name != "bin-muonbivote" or gamma != 0.98
                        or tau != 64 or flip_schedule != "sync" or stagger
                        or servo or kawasaki or counter_bits != 8):
        raise ValueError("margin_gate requires sync bin-muonbivote with gamma=0.98, tau=64 and ordinary 8-bit resets")
    if raw_grad_gate_veto_clamp not in ("none", "tau"):
        raise ValueError("raw_grad_gate_veto_clamp must be 'none' or 'tau'")
    if raw_grad_gate and (trainer_name != "bin-muonbivote" or kawasaki):
        raise ValueError("raw_grad_gate requires bin-muonbivote without Kawasaki swaps")
    if (checkpoint_path is None) != (checkpoint_step is None):
        raise ValueError("checkpoint_path and checkpoint_step must be supplied together")
    if checkpoint_step is not None and not 1 <= checkpoint_step <= steps:
        raise ValueError("checkpoint_step must be within the schedule")
    if stop_at_checkpoint and checkpoint_path is None:
        raise ValueError("stop_at_checkpoint requires a checkpoint")
    config = dict(task=task, trainer=trainer_name, steps=steps, bs=bs, dim=dim,
                  votes=votes, gate=gate, tau=tau, eval_every=eval_every,
                  trace=trace, freeze_from=freeze_from, stagger=stagger,
                  servo=servo, kawasaki=kawasaki, lowbit_dw=lowbit_dw,
                  row_gate=row_gate, counter_bits=counter_bits,
                  ternary_dw=ternary_dw, b_filter=b_filter,
                  alpha_beta_adamw=alpha_beta_adamw, flip_schedule=flip_schedule,
                  sync_steps=sync_steps, seed=seed, held_seed=held_seed, held_n=held_n)
    if arm == "CONSTANT":
        config["arm"] = arm
    if locked:
        config["mix_profile"] = mix_profile
    margin_history = []
    torch.manual_seed(1234 if seed is None else seed)  # same init across trainers
    bivote_seed = {} if seed is None else {"seed": seed}
    model = Tiny(d=dim)
    if arm == "CONSTANT":
        model.enable_constant_gains()
    if trainer_name == "ste":
        tr = STE(model)
    elif trainer_name == "ternary":
        tr = Vote(model, "ternary", votes=32)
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
                    sync_steps=sync_steps, raw_grad_gate=raw_grad_gate,
                    raw_grad_gate_veto_clamp=raw_grad_gate_veto_clamp, **bivote_seed)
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
    task_index = len(TASKS) if mix else TASKS.index(task)
    rng = random.Random(555 + task_index if seed is None else seed)
    if mix:
        held = mix_held_set(held_n, held_seed, locked=True) if locked else mix_held_set(held_n, held_seed)
    else:
        held = held_set(task, n=256 if held_n is None else held_n, seed=held_seed)
    if mix:
        marker_probe = marker_probe_examples(marker_probe_pairs(locked=True) if locked else marker_probe_pairs())
        task_curve = []
    curve, t90, t0 = [], None, time.time()
    loss150 = None
    probe100 = probe450 = None
    threshold_snapshots, eta_mult_history = {}, []
    prng = random.Random(31337 + task_index)
    def batch(data_rng, size):
        return make_batch(task, data_rng, size, locked=True) if locked else make_batch(task, data_rng, size)

    xp, yp = batch(prng, 256)
    start = 0
    if resume_from is not None:
        state = torch.load(resume_from, map_location="cpu", weights_only=True)
        _restore_cell(state, model, tr, rng, config)
        start = state["step"]
        if not 0 <= start <= steps or (checkpoint_step is not None and checkpoint_step <= start):
            raise ValueError("checkpoint step must precede the next save and not exceed steps")
        history = state["history"]
        curve, t90 = history["curve"], history["t90"]
        if mix:
            task_curve = history["task_curve"]
        loss150, probe100, probe450 = (history[k] for k in ("loss150", "probe100", "probe450"))
        threshold_snapshots = history["threshold_snapshots"]
        eta_mult_history, margin_history = history["eta_mult_history"], history["margin_history"]
        if raw_grad_gate and "raw_grad_gate" in history:
            tr.raw_grad_stats = history["raw_grad_gate"]
        if isinstance(tr, BiVote) and not margin_gate:
            tr.margin_scale = None

    def snapshot(step):
        history = dict(curve=curve, t90=t90, loss150=loss150, probe100=probe100,
                       probe450=probe450, threshold_snapshots=threshold_snapshots,
                       eta_mult_history=eta_mult_history, margin_history=margin_history)
        if mix:
            history["task_curve"] = task_curve
        if raw_grad_gate:
            history["raw_grad_gate"] = tr.raw_grad_stats
        # Global Python RNG is not used by training; the data RNG is private.
        return _cell_state(model, tr, rng, config, step, history)

    def cell_loss(logits, targets):
        if mix:
            return _answer_loss(logits, targets)
        return F.cross_entropy(logits.reshape(-1, VOCAB), targets.reshape(-1))

    def evaluate(step):
        if mix:
            em, per_task, obedience = mix_evaluate(model, held, marker_probe)
            record = {"step": step, "per_task_em": per_task, "macro_em": em,
                      "marker_obedience": obedience}
            task_curve.append(record)
            print("MIX5 EVAL " + json.dumps(record), flush=True)
            return em
        return exact_match(model, held)

    end = checkpoint_step if stop_at_checkpoint else steps
    for step in range(start + 1, end + 1):
        x, y = batch(rng, bs)
        tr.begin()
        if margin_gate:
            loss, _, rho_t, s_t = _margin_gated_loss(
                model(x), y, M_lo=M_lo, M_hi=M_hi, eps=eps, rho_0=rho_0, s_min=s_min)
            tr.margin_scale = s_t
        else:
            loss = cell_loss(model(x), y)
        loss.backward()
        if flip_schedule == "sync":
            tr.finish(model, done=step / steps)
        else:
            def refresh_votes():
                cell_loss(model(x), y).backward()
            tr.finish(model, done=step / steps, refresh_votes=refresh_votes)
        if margin_gate:
            margin_history.append({"step": step, "rho_t": rho_t, "s_t": s_t})
        if servo:
            eta_mult_history.append(tr.eta_mult.copy())
            if step in (100, 250, 500):
                threshold_snapshots[str(step)] = [t.flatten().tolist() for t in tr.thresholds]
        if step == 150: loss150 = round(float(loss), 4)
        if step == 100:
            with torch.no_grad():
                probe100 = round(float(cell_loss(model(xp), yp)), 4)
        if step == 450:
            with torch.no_grad():
                probe450 = round(float(cell_loss(model(xp), yp)), 4)
        if step % eval_every == 0 or step == steps:
            em = evaluate(step)
            curve.append([step, round(em, 4)])
            if t90 is None and em >= 0.90: t90 = step
        if step == checkpoint_step:
            torch.save(snapshot(step), checkpoint_path)
    digest = _state_digest(snapshot(end)) if state_digest else None
    if not curve or curve[-1][0] != end:
        em = evaluate(end)
        curve.append([end, round(em, 4)])
        if t90 is None and em >= 0.90: t90 = end
    with torch.no_grad():
        probe = float(cell_loss(model(xp), yp))
    final_metrics = {}
    if mix and final_held_n is not None and end == steps:
        per_task_final = {}
        for final_task in TASKS:
            n = min(final_held_n, LOCKED_MUL_N if locked else 1000) if final_task == "mul" else final_held_n
            rows = (held_set(final_task, n, seed=final_held_seed, locked=True) if locked else
                    held_set(final_task, n, seed=final_held_seed))
            panel = [(mix_prompt(final_task, p), a) for p, a in rows]
            per_task_final[final_task] = sum(_mix_exact_match_flags(model, panel)) / len(panel)
        final_metrics = {"per_task_em_final": per_task_final,
                         "macro_em_final": sum(per_task_final.values()) / len(per_task_final)}
    gain_metrics = {}
    if arm == "CONSTANT":
        with torch.no_grad():
            table = model.doses(model.tok.weight[:1])[0]
            gain_metrics = {"arm": arm, "constant_gains": table.tolist()}
    return {"task": task, "trainer": trainer_name, "dim": dim, "votes": votes,
            **gain_metrics,
            **({"arm": arm, "mix_profile": mix_profile, "mix_counts": LOCKED_MIX_COUNTS.copy(),
                "held_n_by_task": {t: len(rows) for t, rows in held.items()}} if locked else {}),
            "gate": gate, "gamma": gamma, "tau": tau, "steps": end,
            **({"state_digest": digest} if state_digest else {}),
            "exact_match": curve[-1][1], "steps_to_90": t90,
            **({"per_task_em": task_curve[-1]["per_task_em"],
                "macro_em": task_curve[-1]["macro_em"],
                "marker_obedience": task_curve[-1]["marker_obedience"],
                "task_curve": task_curve, "held_seed": held_seed, "held_n": held_n}
               if mix else {}),
            **final_metrics,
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
            **({"margin_gate": True} if margin_gate else {}),
            **({"raw_grad_gate": tr.raw_grad_stats} if raw_grad_gate else {}),
            **({"raw_grad_gate_veto_clamp": "tau"}
               if raw_grad_gate and raw_grad_gate_veto_clamp == "tau" else {}),
            **({"margin_history": margin_history} if (margin_gate or margin_history) and (flip_telemetry or trace) else {}),
            "flips": tr.flips, "bit_balance": tr.balance(),
            "wall_s": round(time.time() - t0, 1)}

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
    ap.add_argument("--raw-grad-gate", action="store_true",
                    help="veto MuonBiVote flips that disagree with the fresh raw gradient")
    ap.add_argument("--raw-grad-gate-veto-clamp", choices=("none", "tau"), default="none",
                    help="optionally cap vetoed counters at the flip threshold")
    ap.add_argument("--final-held-n", type=int, help="mix5-only additional final exam size per task")
    ap.add_argument("--final-held-seed", type=int, default=888000,
                    help="seed for the optional mix5 final exam")
    ap.add_argument("--arm", choices=("PLAIN", "CONSTANT"), default="PLAIN")
    ap.add_argument("--mix-profile", choices=("legacy", "locked"), default="legacy")
    ap.add_argument("--margin-gate", action="store_true")
    ap.add_argument("--flip-telemetry", action="store_true")
    args = ap.parse_args()
    if (args.arm == "CONSTANT" or args.mix_profile == "locked") and not args.only.startswith("mix5"):
        ap.error("CONSTANT and locked mix profile require --only mix5/bin-muonbivote")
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
    # Explicit opt-in only: legacy stage sweeps and trainer filters are unchanged.
    if args.only.startswith("mix5"):
        cells = [("mix5", "bin-muonbivote", {"gamma": 0.98})]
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
        if args.margin_gate:
            if tn != "bin-muonbivote":
                continue
            kw.update(margin_gate=True, flip_telemetry=args.flip_telemetry)
        if args.raw_grad_gate:
            if tn != "bin-muonbivote":
                continue
            kw.update(raw_grad_gate=True,
                      raw_grad_gate_veto_clamp=args.raw_grad_gate_veto_clamp)
        if task == "mix5" and args.final_held_n is not None:
            kw.update(final_held_n=args.final_held_n, final_held_seed=args.final_held_seed)
        if args.arm == "CONSTANT":
            kw["arm"] = args.arm
        if args.mix_profile == "locked":
            kw["mix_profile"] = args.mix_profile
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
