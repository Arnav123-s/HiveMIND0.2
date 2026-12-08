"""T1: paired noisy streams and independent, later probation evidence."""
from dataclasses import dataclass
from itertools import combinations
import hashlib
from statistics import mean

import numpy as np
import torch

from training.experiments.switch_org.machine import Machine, Switch, tensor, winner

ARMS = ("immediate", "evidence", "sham")
WIDTH = 9
MASKS = tuple(sum(1 << i for i in ws) for n in (1, 2, 3)
              for ws in combinations(range(WIDTH), n))
RULES = ("stable-0", "stable-1", "overlap-a", "overlap-b", "rare-a", "rare-b")


def truth(x):
    """Ordered exceptions overlap; higher priority wins, stable rule is bit 0."""
    b = [(x >> i) & 1 for i in range(WIDTH)]
    if b[4] and b[6] and b[7]:
        return "rare-b", 0
    if b[4] and b[5] and b[7]:
        return "rare-a", 1
    if b[2] and b[3]:
        return "overlap-b", 0
    if b[1] and b[2]:
        return "overlap-a", 1
    return f"stable-{b[0]}", b[0]


@dataclass
class Pending:
    switch: Switch
    born: int
    support: int = 0
    oppose: int = 0


class ProbationMachine(Machine):
    """Immutable appended switches, lifecycle events, and reversible provisional votes.

    Graduation never changes a vote. Rejection deactivates only provisional votes;
    admitted switches are never removed. Both waiting arms reserve the same slots.
    """
    def __init__(self, x, y, arm, window, min_hits, budget):
        super().__init__("random", x, y, (0, 1), "cpu")
        self.policy, self.window, self.min_hits, self.budget = arm, window, min_hits, budget
        self.pending = []
        self.active = 0
        self.events = []
        self.graduated = self.rejected = 0

    def admit(self, switch, step):
        if self.active >= self.budget:
            return False
        self.append(switch)
        self.active += 1
        self.events.append((step, "append", len(self.switches)-1))
        if self.policy == "immediate":
            self.graduated += 1
        else:
            self.pending.append((len(self.switches)-1, Pending(switch, step)))
        return True

    def observe(self, step, x, noisy_label):
        """Only independent evidence strictly after birth, for an identical fixed window."""
        keep = []
        for index, p in self.pending:
            if step <= p.born:
                keep.append((index, p))
                continue
            s = p.switch
            if x & s.mask == s.value:
                p.support += int(noisy_label == s.label)
                p.oppose += int(noisy_label != s.label)
            if step - p.born < self.window:
                keep.append((index, p))
                continue
            if self.policy == "sham" or (p.support + p.oppose >= self.min_hits and p.support > p.oppose):
                self.graduated += 1
                self.events.append((step, "graduate", index))
            else:
                # Machine.append's exact same firing semantics, with no weight edits.
                fire = self.fire(self.x, tensor([s.mask], "cpu"), tensor([s.value], "cpu"), s.group)[:, 0]
                self.votes[:, s.label] -= fire.to(torch.int64)
                self.rejected += 1
                self.active -= 1
                self.events.append((step, "reject", index))
        self.pending = keep


def generate(seed, initial, gap, returns, retention):
    """One clean stream, paired independent evidence, separate retention probes.

    The rare categories are absent throughout the gap. Return rows are stratified
    (alternating rare categories plus stable/overlap) to avoid empty denominators.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, 101]))
    pools = {r: [] for r in RULES}
    for x in range(1 << WIDTH):
        pools[truth(x)[0]].append(x)
    def draw(rule):
        return int(rng.choice(pools[rule]))
    def category(phase, i):
        if phase == "return":
            return RULES[4 + i % 2] if i % 4 < 2 else RULES[int(rng.integers(4))]
        if phase == "initial" and i % 32 in (0, 1):
            return RULES[4 + i % 2]
        return RULES[int(rng.integers(4))]
    train, evidence, phases = [], [], []
    for phase, count in (("initial", initial), ("gap", gap), ("return", returns)):
        for i in range(count):
            train.append(draw(category(phase, i)))
            # Independent category and nuisance draw, not the proposal's training row.
            evidence.append(draw(category(phase, int(rng.integers(0, 10000)))))
            phases.append(phase)
    probes = [draw(r) for r in RULES[:4] for _ in range(retention)]
    return np.array(train + evidence + probes, dtype=np.int64), phases


def run(seed, cfg, noise, arm):
    x, phases = generate(seed, cfg.initial, cfg.gap, cfg.returns, cfg.retention)
    n = len(phases)
    labels = [truth(int(v)) for v in x]
    clean = np.array([y for _, y in labels], dtype=np.int64)
    noisy = clean.copy()
    flips = np.random.default_rng(np.random.SeedSequence([seed, 102])).random(2*n) < noise
    noisy[:2*n] ^= flips.astype(np.int64)
    m = ProbationMachine(x, noisy, arm, cfg.window, cfg.min_hits, cfg.budget)
    counts = {r: [0, 0] for r in RULES[4:]}
    attempts = blocked = capacity = guard_rejects = 0
    stable = slice(2*n, len(x))
    before = None
    for t, phase in enumerate(phases):
        if t == cfg.initial:
            before = (winner(m.votes[stable]).numpy() == clean[stable])
        # Prediction happens before observing this step's labels or evidence.
        pred = int(winner(m.votes[t:t+1]).item())
        rule = labels[t][0]
        if phase == "return" and rule in counts:
            counts[rule][0] += int(pred == clean[t])
            counts[rule][1] += 1
        m.observe(t, int(x[n+t]), int(noisy[n+t]))
        if pred != noisy[t]:
            attempts += 1
            if m.active >= cfg.budget:
                blocked += 1
                capacity += 1
                continue
            rng = np.random.default_rng(np.random.SeedSequence([seed, 103, t]))
            masks = rng.permutation(MASKS)[:cfg.candidates].tolist()
            # A revealed recent training prefix + distinct past evidence guard.
            train = tensor(range(max(0, t-cfg.history+1), t+1), "cpu")
            guard = tensor(range(n+max(0, t-cfg.guard), n+t), "cpu")
            chosen, rejected = m.choose(masks, t, train, guard, 0)
            guard_rejects += rejected
            if chosen is None:
                blocked += 1
            else:
                m.admit(Switch(*chosen, phase), t)
    end = winner(m.votes[stable]).numpy() == clean[stable]
    return {"accuracy": mean(a/b for a,b in counts.values()), "per_rule": counts,
            "retention_before": float(before.mean()), "retention_after": float(end.mean()),
            "retained_correct": float(end[before].mean()) if before.any() else None,
            "attempts": attempts, "blocked": blocked, "capacity_blocked": capacity,
            "guard_rejected_candidates": guard_rejects, "blocked_rate": blocked/max(1, attempts),
            "appends": len(m.switches), "graduated": m.graduated, "pending": len(m.pending),
            "rejected": m.rejected, "active": m.active, "flips": int(flips.sum()), "noisy_label_count": 2*n,
            "stream_digest": hashlib.sha256(x.tobytes()+clean.tobytes()+repr(phases).encode()).hexdigest(),
            "label_digest": hashlib.sha256(noisy.tobytes()).hexdigest()}
