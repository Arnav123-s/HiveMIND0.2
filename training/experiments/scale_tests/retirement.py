"""T3: bounded live slots with immutable switch versions and dependency edges."""
from dataclasses import dataclass
import hashlib
from statistics import mean

import numpy as np
import torch

from training.experiments.switch_org.machine import Switch, matches, tensor, winner

ARMS = ("recent_hit", "dependency_preserving")
RAW = 12
CODE_MASK = (1 << RAW) - 1


@dataclass(frozen=True)
class Version:
    switch: Switch
    feature_only: bool = False


class Slots:
    """Slot IDs are wire IDs; recycling appends a new immutable version.

    A downstream reference to a recycled slot observes its new semantics.
    Dependencies must point to earlier slots (DAG); new learners use raw wires
    only. Feature-only trunk uses the same exact-match primitive, without a vote.
    """
    def __init__(self, versions, policy, idle):
        self.live = list(versions)
        self.last_hit = [0] * len(versions)
        self.policy, self.idle = policy, idle
        self.events = [(0, i, v) for i,v in enumerate(versions)]
        for i,v in enumerate(versions):
            assert v.switch.mask >> (RAW+i) == 0

    def dependents(self, i):
        return [j for j,v in enumerate(self.live) if v.switch.mask & (1 << (RAW+i))]

    def evaluate(self, xs):
        packed = tensor(xs, "cpu").clone()
        votes = torch.zeros((len(xs), 4), dtype=torch.int64)
        hits = []
        for i,v in enumerate(self.live):
            s = v.switch
            fire = matches(packed, tensor([s.mask], "cpu"), tensor([s.value], "cpu"))[:, 0]
            packed |= fire.to(torch.int64) << (RAW+i)
            if not v.feature_only:
                votes[:, s.label] += fire
            hits.append(fire)
        return winner(votes).tolist(), hits

    def observe(self, x, time):
        answers, hits = self.evaluate([x])
        for i,fire in enumerate(hits):
            if fire.item():
                self.last_hit[i] = time
        return answers[0]

    def recycle(self, x, label, time):
        eligible = [i for i,t in enumerate(self.last_hit) if time-t >= self.idle
                    and (self.policy == "recent_hit" or not self.dependents(i))]
        if not eligible:
            return None
        i = min(eligible)  # all have zero hits in the recent window; stable slot tie-break
        v = Version(Switch(CODE_MASK, x, label, 0, "dormancy"))
        self.live[i], self.last_hit[i] = v, time
        self.events.append((time, i, v))
        return i


def fixture(seed, cfg, saturated=False):
    """Explicit already-trained graph to isolate retirement from graph discovery."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 301]))
    # One trunk (raw bit 0); all rare leaves share its output and disjoint code.
    rare_codes = rng.choice(np.arange(1, 32), cfg.rare_rules, replace=False).tolist()
    rare = [(int(c) << 1) | 1 for c in rare_codes]
    trunk_wire = 1 << RAW
    versions = [Version(Switch(1, 1, 0, 0, "initial"), True)]
    leaf_mask = 62 | trunk_wire
    versions += [Version(Switch(leaf_mask, (x & 62) | trunk_wire, 1, 0, "initial")) for x in rare]
    # Remaining capacity holds active stable rules, each on a distinct even code.
    stable = [int(x) << 1 for x in rng.choice(np.arange(32, 100), cfg.capacity-1-len(rare), replace=False)]
    # A frequently used stable leaf also references the FALSE trunk output.
    # This ensures the trunk is genuinely protected even after rare leaves go.
    versions += [Version(Switch(CODE_MASK | (trunk_wire if i == 0 else 0), x, 1, 0, "initial"))
                 for i,x in enumerate(stable)]
    # Distinct novel positive examples arrive during the rare-free dormancy.
    novel = [int(x) << 1 for x in rng.choice(np.arange(100, 200), (cfg.rare_rules + 1 if saturated else cfg.pressure), replace=False)]
    warm = [rare[int(i)] for i in rng.permutation(len(rare))] + stable
    gap = [(stable[(i//2) % len(stable)], 1) if i % 2 == 0 else (400 + 2*(i % 16), 0)
           for i in range(cfg.dormancy)]
    # After the gap, new positive rules recur amidst stable distractors.
    pressure = [row for i,novel_x in enumerate(novel)
                for row in ((novel_x, 1), (stable[i % len(stable)], 1), (400 + 2*(i % 16), 0))]
    return versions, rare, stable, warm, gap, pressure


def run(seed, cfg, arm, saturated=False):
    versions, rare, stable, warm, gap, pressure = fixture(seed, cfg, saturated)
    m = Slots(versions, arm, cfg.idle)
    assert len(m.live) == cfg.capacity
    initial, _ = m.evaluate(rare)
    assert initial == [1]*len(rare)
    for t,x in enumerate(warm):
        assert m.observe(x, t) == 1
    attempts = blocked = 0
    retired = []
    for t,(x,label) in enumerate(gap+pressure, len(warm)):
        if m.observe(x, t) != label:
            attempts += 1
            slot = m.recycle(x, label, t)
            if slot is None:
                blocked += 1
            else:
                retired.append(slot)
    # All first return answers in a read-only batch. No hits or labels update state.
    before = len(m.events)
    first, _ = m.evaluate(rare)
    assert len(m.events) == before
    stable_answers, _ = m.evaluate(stable)
    return {"accuracy": mean(first), "per_rule": {str(x): int(y == 1) for x,y in zip(rare,first)},
            "initial_accuracy": mean(initial), "stable_retention": mean(stable_answers),
            "attempts": attempts, "blocked": blocked, "blocked_rate": blocked/max(1, attempts),
            "retired_slots": retired, "trunk_recycled": 0 in retired,
            "capacity": cfg.capacity, "live": len(m.live), "dormancy": len(gap),
            "first_answer_count": len(first), "appends": len(m.events),
            "stream_digest": hashlib.sha256(repr((versions, rare, warm, gap, pressure)).encode()).hexdigest()}
