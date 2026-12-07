"""Standalone append-only binary-stream experiment. Nothing imports this on the training path."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from itertools import combinations
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

WIDTH = 64
CAP = 6
TTL = 75
POOL = 128
MAX_LITERALS = 6
MAX_REWIRES = 4
MIN_DISTANCE = 8
MIN_SUPPORT = 12
MIN_LIFT = .10
OUTCOMES = ("flipped", "cap_exceeded", "headroom_rejected", "threshold_noop", "quarantined")
EXPIRY_OUTCOMES = ("expiry_committed", "expiry_blocked_into_freeze", "expiry_blocked_and_deferred")
WIRES = tuple(1 << i for i in range(WIDTH))
MASK64 = (1 << WIDTH) - 1


@dataclass(frozen=True, slots=True)
class Pattern:
    mask: int
    value: int
    threshold: int

    def __post_init__(self):
        if self.value & ~self.mask or self.threshold != self.mask.bit_count():
            raise ValueError("only integer-threshold conjunctions are allowed")

    def matches(self, x: int) -> bool:
        return x & self.mask == self.value

    def extend(self, x: int, wire: int) -> Pattern:
        return pattern(self.mask | wire, x)


def pattern(mask: int, x: int) -> Pattern:
    return Pattern(mask, mask & x, mask.bit_count())


@dataclass(frozen=True, slots=True)
class Link:
    pair: Pattern


@dataclass(frozen=True, slots=True)
class Switch:
    id: int
    scope: Pattern
    vote: int
    link: Link | None = None

    def __post_init__(self):
        if self.vote not in (-1, 1):
            raise ValueError("switch votes must be unit signed integers")
        if self.link and (self.scope.mask & self.link.pair.mask != self.link.pair.mask
                          or self.scope.value & self.link.pair.mask != self.link.pair.value):
            raise ValueError("link must be included in switch conjunction")


@dataclass(frozen=True, slots=True)
class Mute:
    target: int
    scope: Pattern


@dataclass(frozen=True, slots=True)
class PredictionState:
    frozen: tuple[Switch, ...] = ()
    provisional: tuple[Switch, ...] = ()
    mutes: tuple[Mute, ...] = ()
    links: tuple[Link, ...] = ()


def fires(x: int, s: Switch, p: PredictionState) -> bool:
    return (s.scope.matches(x) and (s.link is None or s.link.pair.matches(x))
            and not any(g.target == s.id and g.scope.matches(x) for g in p.mutes))


def predict(x: int, state: PredictionState) -> int:
    """Pure integer score. Zero predicts -1; no training-state argument or reference."""
    if type(state) is not PredictionState:
        raise TypeError("predict requires PredictionState")
    muted = {g.target for g in state.mutes if g.scope.matches(x)}
    return sum(s.vote for s in state.frozen + state.provisional
               if s.id not in muted and s.scope.matches(x)
               and (s.link is None or s.link.pair.matches(x)))


def labels(scores):
    return np.where(scores > 0, 1, -1)


class BlindScorer:
    """Evaluator-local memoization of immutable switch contributions; never passed to learner."""
    def __init__(self, xs):
        self.x = np.asarray(xs, dtype=np.uint64)
        self.cache = {}
        self.last = None
        self.score = None

    def scores(self, p: PredictionState, kill_links=False):
        if not kill_links and p == self.last:
            return self.score.copy()
        gates = {}
        for g in p.mutes:
            gates.setdefault(g.target, []).append(g.scope)
        score = np.zeros(len(self.x), dtype=np.int32)
        active = {}
        for s in p.frozen + p.provisional:
            if kill_links and s.link:
                continue
            key = (s, tuple(gates.get(s.id, ())))
            contribution = self.cache.get(key)
            if contribution is None:
                match = (self.x & np.uint64(s.scope.mask)) == np.uint64(s.scope.value)
                if s.link:
                    match &= (self.x & np.uint64(s.link.pair.mask)) == np.uint64(s.link.pair.value)
                for g in key[1]:
                    match &= (self.x & np.uint64(g.mask)) != np.uint64(g.value)
                contribution = match.astype(np.int32) * s.vote
            active[key] = contribution
            score += contribution
        if not kill_links:
            self.cache = active
            self.last, self.score = p, score
        return score.copy()


class Ledger:
    """Packed uint64 inputs, int8 labels, int32 live margins, phase and reservoir priority.
    Per-wire row bitsets give intersection reach; no examples are replayed for synthesis.
    """
    def __init__(self, seed, capacity=20_000):
        self.capacity = capacity
        self.x = np.zeros(capacity + 1, np.uint64)
        self.y = np.zeros(capacity + 1, np.int8)
        self.margin = np.zeros(capacity + 1, np.int32)
        self.phase = np.zeros(capacity + 1, np.uint8)
        self.priority = np.zeros(capacity + 1)
        self.rng = np.random.default_rng(seed)
        self.ones = [0] * WIDTH
        self.n = 0

    @property
    def all(self):
        return (1 << self.n) - 1

    def reach(self, scope):
        reach = self.all
        remaining = scope.mask
        while remaining and reach:
            wire = remaining & -remaining
            rows = self.ones[wire.bit_length() - 1]
            reach &= rows if scope.value & wire else ~rows
            remaining ^= wire
        return reach

    def indices(self, rows):
        if not rows:
            return np.empty(0, dtype=np.intp)
        return np.flatnonzero(np.unpackbits(np.frombuffer(
            rows.to_bytes((self.n + 7) // 8, "little"), dtype=np.uint8),
            bitorder="little")[:self.n])

    def headroom(self, rows, vote, margins=None):
        idx = self.indices(rows)
        m = self.margin if margins is None else margins
        # Negative class wins ties; the stated margin-1 guard is deliberately conservative.
        opposite = self.y[idx] == -vote
        correct = (m[idx] > 0) | ((m[idx] == 0) & (self.y[idx] == -1))
        protected = m[idx[opposite & correct]]
        return int(protected.min()) - 1 if len(protected) else float("inf")

    def delta(self, rows, vote, margins=None):
        idx = self.indices(rows)
        m = self.margin if margins is None else margins
        m[idx] += vote * self.y[idx]

    def append(self, x, y, score, phase):
        i = self.n
        self.x[i], self.y[i], self.margin[i], self.phase[i] = x, y, y * score, phase
        self.priority[i] = self.rng.random()
        self.n += 1
        for j, wire in enumerate(WIRES):
            if x & wire:
                self.ones[j] |= 1 << i
        if self.n > self.capacity:
            self._retain()

    @staticmethod
    def _balanced(groups, quota):
        picked = []
        # Round-robin across nonempty strata; redistribute unused slots.
        cursors = [0] * len(groups)
        while len(picked) < quota:
            previous = len(picked)
            for i, group in enumerate(groups):
                if cursors[i] < len(group) and len(picked) < quota:
                    picked.append(group[cursors[i]])
                    cursors[i] += 1
            if len(picked) == previous:
                break
        return picked

    def _retain(self):
        ids = list(range(self.n))
        groups = []
        for phase in (0, 1):
            for label in (-1, 1):
                groups.append(sorted((i for i in ids if self.phase[i] == phase
                                      and self.y[i] == label and
                                      (self.margin[i] > 0 or label == -1 and self.margin[i] == 0)),
                                     key=lambda i: (self.margin[i], i)))
        tight = self._balanced(groups, self.capacity // 2)
        reserved = set(tight)
        groups = [sorted((i for i in ids if i not in reserved and self.phase[i] == phase),
                         key=lambda i: (self.priority[i], i)) for phase in (0, 1)]
        keep = sorted(tight + self._balanced(groups, self.capacity - len(tight)))
        for col in (self.x, self.y, self.margin, self.phase, self.priority):
            col[:len(keep)] = col[keep]
        self.n = len(keep)
        self.ones = [sum(1 << i for i in range(self.n) if int(self.x[i]) & w) for w in WIRES]


@dataclass(slots=True)
class Probation:
    switches: tuple[Switch, ...]
    minted: int
    event: int
    hits: dict[int, bool] = field(default_factory=dict)
    next_settlement: int | None = None


@dataclass(slots=True)
class TrainingState:
    ledger: Ledger
    event: int = 0
    phase: int = 0
    error: bool = False
    emotion: int = 0
    next_id: int = 0
    pool: list[Probation] = field(default_factory=list)
    quarantine: dict[int, tuple[int, int]] = field(default_factory=dict)
    history_x: list[int] = field(default_factory=list)
    history_y: list[int] = field(default_factory=list)
    fresh_hits: int = 0
    fresh_trials: int = 0
    frozen_fresh_hits: int = 0
    frozen_fresh_trials: int = 0
    frozen_live_hits: int = 0
    frozen_live_correct: int = 0
    frozen_live_trials: int = 0
    minted_inputs: dict[int, int] = field(default_factory=dict)
    frozen_count: int = 0
    expired_count: int = 0
    admitted_links: int = 0
    bystander_links: int = 0
    collapsed_links: int = 0


def active_reach(ledger, s, p):
    r = ledger.reach(s.scope)
    for g in p.mutes:
        if g.target == s.id:
            r &= ~ledger.reach(g.scope)
    return r


def history(t):
    return np.asarray(t.history_x, np.uint64), np.asarray(t.history_y, np.int8)


def rank_wires(t, x, y):
    """Rank by binary mutual information with class and target-class firing precision."""
    xs, ys = history(t)
    if not len(xs):
        return list(WIRES)
    raw = (xs[:, None] & np.asarray(WIRES, np.uint64)) != 0
    match = raw == np.array([bool(x & w) for w in WIRES])
    positive = ys == y
    a = match[positive].sum(axis=0)
    b = match[~positive].sum(axis=0)
    n = len(xs)
    c, d = positive.sum() - a, (~positive).sum() - b
    mi = np.zeros(WIDTH)
    for v, row, col in ((a, a+b, a+c), (b, a+b, b+d),
                        (c, c+d, a+c), (d, c+d, b+d)):
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(v > 0, v / n * np.log2(v*n / (row*col)), 0)
        mi += term
    precision = (a + 1) / (a + b + 2)
    return [WIRES[i] for i in sorted(range(WIDTH),
            key=lambda i: (-float(mi[i]), -float(precision[i]), i))]


def link_gate(t, pair, y):
    xs, ys = history(t)
    if len(xs) < MIN_SUPPORT:
        return False
    bits = [w for w in WIRES if pair.mask & w]
    masks = [(xs & np.uint64(w)) == np.uint64(pair.value & w) for w in bits]
    for m in masks:
        if m.mean() > .85 and (~m).sum() < MIN_SUPPORT:
            return False
    joint = masks[0] & masks[1]
    if joint.sum() < MIN_SUPPORT or any((m & ~joint).sum() < MIN_SUPPORT for m in masks):
        return False
    precision = (ys[joint] == y).mean()
    return bool(precision - max((ys[m] == y).mean() for m in masks) >= MIN_LIFT - 1e-12)


def candidates(t, x, y, links):
    wires = rank_wires(t, x, y)
    pairs = list(combinations(wires[:6], 2))
    # Prefer validated conditional interactions, then identical ordinary search.
    if links:
        for a, b in pairs:
            p = pattern(a | b, x)
            if link_gate(t, p, y):
                yield p, Link(p), wires
    for a, b in pairs:
        yield pattern(a | b, x), None, wires


def tighten(ledger, scope, x, vote, dose, wires, margins):
    """Bounded collision-only rewiring, greedily eliminating the worst protected collisions."""
    for _ in range(MAX_REWIRES + 1):
        reach = ledger.reach(scope)
        if ledger.headroom(reach, vote, margins) >= dose:
            return scope, reach
        if scope.threshold >= MAX_LITERALS:
            break
        idx = ledger.indices(reach)
        wrong = idx[(ledger.y[idx] == -vote) & ((margins[idx] > 0) | ((margins[idx] == 0) & (ledger.y[idx] == -1))) & (margins[idx] <= dose)]
        if not len(wrong):
            break
        blocked = ledger.x[wrong]
        choices = [w for w in wires if not scope.mask & w]
        if not choices:
            break
        w = max(choices, key=lambda w: int(((blocked & np.uint64(w)) != np.uint64(x & w)).sum()))
        if not np.any((blocked & np.uint64(w)) != np.uint64(x & w)):
            break
        scope = scope.extend(x, w)
    return None


def expire_or_freeze(p, t, x, y, policy=None):
    """Observe only future stream events, then settle whole provisional groups at TTL."""
    ledger = t.ledger
    changes = []
    # The emotional register schedules the order of due checks only.
    for item in sorted(t.pool, key=lambda a: (a.event, a.switches[0].id), reverse=t.emotion > 25):
        s = item.switches[0]
        if t.event > item.event and (x ^ item.minted).bit_count() >= MIN_DISTANCE and fires(x, s, p):
            item.hits.setdefault(x, y == s.vote)
        if t.event < (item.next_settlement if item.next_settlement is not None else item.event + TTL):
            continue
        ids = {s.id for s in item.switches}
        remain = tuple(s for s in p.provisional if s.id not in ids)
        # Check against counterfactual margins without the provisional group.
        r = active_reach(ledger, s, p)
        # Minted groups share an identical scope and vote; their net removal
        # is a single signed dose on the active reach, just like an addition.
        removal_safe = ledger.headroom(r, -s.vote) >= len(ids)
        correct_before = (ledger.margin[:ledger.n] > 0) | (
            (ledger.margin[:ledger.n] == 0) & (ledger.y[:ledger.n] == -1))
        trial = ledger.margin.copy()
        ledger.delta(r, -s.vote * len(ids), trial)
        if policy is not None and removal_safe:
            removal_safe = policy.guard(p, replace(p, provisional=remain), ledger, ledger.margin, trial)
        good = len(item.hits) >= 2 and sum(item.hits.values()) / len(item.hits) >= .80
        freeze = good and ledger.headroom(r, s.vote, trial) >= len(ids)
        new_switches = item.switches
        if freeze and s.link:
            # Ablate one component at a time on fresh phase-local events.
            # A wider pattern matches the link if it has at least the same
            # support and precision; widening still requires the live guard.
            age = t.event - item.event
            xs = np.asarray((t.history_x + [x])[-age:], np.uint64)
            ys = np.asarray((t.history_y + [y])[-age:], np.int8)
            eligible = np.asarray([(int(a) ^ item.minted).bit_count() >= MIN_DISTANCE for a in xs])
            pair = s.link.pair
            joint = eligible & ((xs & np.uint64(s.scope.mask)) == np.uint64(s.scope.value))
            if joint.sum() >= 2:
                for w in WIRES:
                    if not pair.mask & w:
                        continue
                    scope = pattern(s.scope.mask & ~(pair.mask ^ w), s.scope.value)
                    single = eligible & ((xs & np.uint64(scope.mask)) == np.uint64(scope.value))
                    if single.sum() < joint.sum() or (ys[single] == s.vote).mean() + 1e-12 < (ys[joint] == s.vote).mean():
                        continue
                    r2 = ledger.reach(scope)
                    if ledger.headroom(r2, s.vote, trial) >= len(ids):
                        new_switches = tuple(replace(a, scope=scope, link=None) for a in item.switches)
                        ledger.delta(r2, s.vote * len(ids), trial)
                        ledger.margin[:] = trial
                        t.collapsed_links += 1
                    else:
                        freeze = False
                    break
        if freeze or removal_safe:
            t.pool.remove(item)
            t.fresh_hits += sum(item.hits.values())
            t.fresh_trials += len(item.hits)
        if freeze:
            p = replace(p, provisional=remain, frozen=p.frozen + new_switches)
            t.frozen_fresh_hits += sum(item.hits.values()) * len(ids)
            t.frozen_fresh_trials += len(item.hits) * len(ids)
            t.frozen_count += len(ids)
            t.admitted_links += sum(a.link is not None for a in new_switches)
            t.bystander_links += sum(a.link is not None and bool(a.link.pair.mask >> 56) for a in new_switches)
            changes.append({"outcome": "frozen", "ids": sorted(ids), "switches": [asdict(a) for a in new_switches],
                            "expiry_outcome": None if removal_safe else "expiry_blocked_into_freeze"})
        elif removal_safe:
            ledger.margin[:] = trial
            p = replace(p, provisional=remain)
            t.expired_count += len(ids)
            changes.append({"outcome": "expired", "ids": sorted(ids), "switches": [],
                            "expiry_outcome": "expiry_committed"})
        else:
            # Do not force a permanent admission that failed existing freeze
            # criteria. Keep votes and hits intact, retry at the next TTL window.
            item.next_settlement = t.event + TTL
            changes.append({"outcome": "deferred", "ids": sorted(ids), "switches": [],
                            "expiry_outcome": "expiry_blocked_and_deferred",
                            "next_settlement": item.next_settlement})
        correct_after = (ledger.margin[:ledger.n] > 0) | (
            (ledger.margin[:ledger.n] == 0) & (ledger.y[:ledger.n] == -1))
        losses = int((correct_before & ~correct_after).sum())
        changes[-1]["ledger_correct_to_wrong"] = losses
        assert losses == 0, "guarded probation settlement damaged a correct ledger record"
    return p, changes


def update(p: PredictionState, t: TrainingState, x: int, y: int, phase: int,
           links=True, cap=CAP, policy=None):
    """Transactional repair. Probation settlement is a separately logged lifecycle event."""
    if phase != t.phase:
        t.phase = phase
        t.history_x.clear()
        t.history_y.clear()
    t.event += 1
    before = predict(x, p)
    for switch in p.frozen:
        if (x ^ t.minted_inputs.get(switch.id, x)).bit_count() >= MIN_DISTANCE:
            t.frozen_live_trials += 1
            if fires(x, switch, p):
                t.frozen_live_hits += 1
                t.frozen_live_correct += y == switch.vote
    live = t.ledger
    def correct(margins):
        return (margins[:live.n] > 0) | ((margins[:live.n] == 0) & (live.y[:live.n] == -1))

    correct_before = correct(live.margin)
    p, lifecycle = expire_or_freeze(p, t, x, y, policy)
    correct_after_lifecycle = correct(live.margin)
    lifecycle_losses = sum(change["ledger_correct_to_wrong"] for change in lifecycle)
    assert lifecycle_losses == 0 and not (correct_before & ~correct_after_lifecycle).any()
    score = predict(x, p)
    t.error = (score > 0) != (y == 1) if policy is None else policy.winner(x, p, score) != y
    t.emotion = min(100, t.emotion + 1) if t.error else max(0, t.emotion - 1)
    t.history_x.append(x)
    t.history_y.append(y)
    required = abs(score) + 1 if t.error else 0
    outcome = "threshold_noop"
    original = p
    link_commit = []
    if policy is not None and t.error:
        p, link_commit = policy.repair(p, t, x, y, score)
        score = predict(x, p)
        t.error = policy.winner(x, p, score) != y
        required = abs(score) + 1 if t.error else 0
        original = p
        correct_after_lifecycle = correct(live.margin)
    committed_switches = ()
    committed_mutes = ()
    if t.error:
        count, prior = t.quarantine.get(x, (0, abs(score)))
        if abs(score) < prior:
            count = 0
        if count >= 2:
            outcome = "quarantined"
        else:
            l = t.ledger
            margins = l.margin.copy()
            gates = []
            remaining = required
            # Mutes shrink only opposing frozen votes. Their reach and the
            # candidate's reach are guarded against the same working margins.
            for s in p.frozen:
                if remaining <= 1 or s.vote != -y or not fires(x, s, p):
                    continue
                scope = s.scope
                reach = active_reach(l, s, p)
                if l.headroom(reach, y, margins) < 1:
                    # Tighten mute scope without changing the target switch.
                    result = tighten(l, scope, x, y, 1, WIRES, margins)
                    if result is None:
                        continue
                    scope, reach = result
                    reach &= active_reach(l, s, p)
                if l.headroom(reach, y, margins) >= 1:
                    gates.append(Mute(s.id, scope))
                    l.delta(reach, y, margins)
                    remaining -= 1
            if remaining > cap or len(p.provisional) + remaining > POOL:
                outcome = "cap_exceeded"
            else:
                outcome = "headroom_rejected"
                # Generality-first across all candidates: choose smallest guarded
                # conjunction, tie-breaking by ranked/linked candidate order.
                best = None
                for scope, link, wires in candidates(t, x, y, links):
                    result = tighten(l, scope, x, y, remaining, wires, margins)
                    if result is None:
                        continue
                    scope, reach = result
                    if best is None or scope.threshold < best[0].threshold:
                        best = scope, reach, link
                    if scope.threshold == 2:
                        break
                if best is not None:
                    scope, reach, link = best
                    switches = tuple(Switch(t.next_id + i, scope, y, link) for i in range(remaining))
                    trial = replace(p, provisional=p.provisional + switches, mutes=p.mutes + tuple(gates),
                                    links=p.links + ((link,) if link and link not in p.links else ()))
                    realised = y * (predict(x, trial) - score)
                    if realised >= required and (predict(x, trial) > 0) == (y == 1):
                        l.delta(reach, y * remaining, margins)
                        if policy is not None and not policy.guard(p, trial, l, l.margin, margins):
                            trial = None
                        if trial is not None:
                            l.margin[:] = margins
                            p = trial
                            committed_switches, committed_mutes = switches, tuple(gates)
                            t.minted_inputs.update((s.id, x) for s in switches)
                            t.next_id += remaining
                            t.pool.append(Probation(switches, x, t.event))
                            outcome = "flipped"
                    else:
                        outcome = "threshold_noop"
            if outcome in ("cap_exceeded", "headroom_rejected"):
                t.quarantine[x] = (count + 1, abs(score))
            elif outcome == "flipped":
                t.quarantine.pop(x, None)
    else:
        t.quarantine.pop(x, None)
    final = predict(x, p)
    realised = y * (final - score)
    assert outcome == "flipped" or (p == original and realised == 0)
    assert outcome != "flipped" or realised >= required
    commit_losses = int((correct_after_lifecycle & ~correct(live.margin)).sum())
    assert commit_losses == 0, "guard allowed a formerly correct ledger record to become wrong"
    t.ledger.append(x, y, final, phase)
    return p, {"event": t.event, "phase": phase, "x": f"{x:016x}", "label": y,
               "before": before, "repair_before": score, "after": final,
               "requested_dose": required, "realised_net_votes": realised, "lifecycle_net_votes": y * (score-before), "outcome": outcome,
               "lifecycle": lifecycle,
               "expiry_outcomes": {k: sum(c["expiry_outcome"] == k for c in lifecycle) for k in EXPIRY_OUTCOMES},
               "committed_switches": [asdict(a) for a in committed_switches],
               "committed_mutes": [asdict(a) for a in committed_mutes],
               **({"redesigned_links": link_commit} if policy is not None else {}),
               "ledger_correct_to_wrong_lifecycle": lifecycle_losses,
               "ledger_correct_to_wrong_commit": commit_losses, "frozen": len(p.frozen), "provisional": len(p.provisional),
               "mutes": len(p.mutes), "links": len(p.links)}


def rule(x, phase):
    # A has a rare positive field (bits 0 and 1 both set). B reverses
    # its polarity on the fixed field bits 2 and 3 both set.
    positive = (x & 3) == 3
    if phase and (x & 12) == 12:
        positive = not positive
    return 1 if positive else -1


def make_stream(seed, events=1000, heldout=1000, probes=800):
    rng = np.random.default_rng(seed)
    seen = set()

    def draw(n):
        result = []
        while len(result) < n:
            x = int(rng.bit_generator.random_raw())
            if x not in seen:
                seen.add(x)
                result.append(x)
        return result

    return (draw(events), draw(events), draw(heldout), draw(heldout), draw(probes))


def inject_bystanders(bs, seed, forbidden):
    """Replace eight noise bits in B only, independently of the true label."""
    rng = np.random.default_rng(seed + 10_000)
    output = []
    used = set(forbidden)
    for x in bs:
        while True:
            value = x & ((1 << 56) - 1)
            for j in range(56, 64):
                if rng.random() < .90:
                    value |= 1 << j
            if value not in used:
                break
        used.add(value)
        output.append(value)
    return output


def joint_reference(a, b, ha, hb):
    """Joint empirical histogram on four features selected from joint labels by MI.
    Same 64 input wires and no phase identifier, no probes/held-outs in fitting.
    """
    t = TrainingState(Ledger(0))
    t.history_x = a + b
    t.history_y = [rule(x, 0) for x in a] + [rule(x, 1) for x in b]
    wires = rank_wires(t, MASK64, 1)[:4]
    mask = sum(wires)
    totals = Counter()
    for x, y in zip(t.history_x, t.history_y):
        totals[x & mask] += y

    def accuracy(xs, phase):
        return sum((1 if totals[x & mask] > 0 else -1) == rule(x, phase) for x in xs) / len(xs)
    return {"selected_wires": [w.bit_length()-1 for w in wires],
            "heldout_a": accuracy(ha, 0), "heldout_b": accuracy(hb, 1)}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def run_arm(seed, arm, events=1000, heldout=1000, probes=800):
    a, b, ha, hb, bank = make_stream(seed, events, heldout, probes)
    if arm == "bystander":
        b = inject_bystanders(b, seed, a + ha + hb + bank)
    q_x = ha + hb + bank + a + b
    q = sum(rule(x, 0) != rule(x, 1) for x in q_x) / len(q_x)
    if events == heldout == 1000 and probes == 800:
        assert abs(q - .25) < .04, (seed, q)
    assert len(set(q_x)) == len(q_x)
    y_a = np.asarray([rule(x, 0) for x in ha])
    y_b = np.asarray([rule(x, 1) for x in hb])
    y_p = np.asarray([rule(x, 0) for x in bank])
    rare = np.asarray([(x & 15) == 15 for x in bank])
    assert rare.any()
    if arm == "bystander" and events == 1000:
        assert all(.85 <= sum(bool(x & w) for x in b)/len(b) <= .95 for w in WIRES[56:])
    eval_a, eval_b, eval_p = map(BlindScorer, (ha, hb, bank))
    p = PredictionState()
    t = TrainingState(Ledger(seed))
    logs = []
    for x in a:
        p, log = update(p, t, x, rule(x, 0), 0, arm != "no_links")
        logs.append(log)
    pre_a = int((labels(eval_a.scores(p)) == y_a).sum())
    pre_p = eval_p.scores(p)
    old = labels(pre_p) == y_p
    b_curve = [int((labels(eval_b.scores(p)) == y_b).sum())]
    a_curve = [pre_a]
    p_curve = [int(old.sum())]
    c2w = [0]
    w2c = [0]
    trajectory = []

    def margins(scores):
        signed = scores[rare] * y_p[rare]
        return [float(np.percentile(signed, 5)), float(np.median(signed))]

    trajectory.append(margins(pre_p))
    for x in b:
        # Explicitly score immediately before and after each streamed update.
        before = eval_p.scores(p)
        old = labels(before) == y_p
        p, log = update(p, t, x, rule(x, 1), 1, arm != "no_links")
        after = eval_p.scores(p)
        now = labels(after) == y_p
        down, up = int((old & ~now).sum()), int((~old & now).sum())
        c2w.append(c2w[-1] + down)
        w2c.append(w2c[-1] + up)
        log["probe_c2w"], log["probe_w2c"] = down, up
        log["probe_correct_before"], log["probe_correct_after"] = int(old.sum()), int(now.sum())
        logs.append(log)
        p_curve.append(int(now.sum()))
        b_curve.append(int((labels(eval_b.scores(p)) == y_b).sum()))
        a_curve.append(int((labels(eval_a.scores(p)) == y_a).sum()))
        trajectory.append(margins(after))
    # Independent scalar prediction and live-ledger audit at the end.
    live = np.array([predict(int(x), p) * int(y) for x, y in zip(
        t.ledger.x[:t.ledger.n], t.ledger.y[:t.ledger.n])])
    assert np.array_equal(live, t.ledger.margin[:t.ledger.n])
    assert np.array_equal(eval_p.scores(p), np.array([predict(x, p) for x in bank]))
    assert p_curve[-1] == p_curve[0] - c2w[-1] + w2c[-1]
    kill_a = int((labels(eval_a.scores(p, True)) == y_a).sum())
    kill_b = int((labels(eval_b.scores(p, True)) == y_b).sum())
    kill_p = eval_p.scores(p, True)
    pre_kill = labels(eval_p.scores(p)) == y_p
    post_kill = labels(kill_p) == y_p
    final_b = b_curve[-1]
    first = next(i for i, v in enumerate(b_curve) if v >= final_b)
    sustained = 1 + max((i for i, v in enumerate(b_curve) if v < final_b), default=-1)
    bs = logs[events:]
    counts = {k: sum(row["outcome"] == k for row in bs) for k in OUTCOMES}
    frozen_links = [s for s in p.frozen if s.link]
    bystander_wires = sorted({w.bit_length()-1 for s in frozen_links
                              for w in WIRES[56:] if s.link.pair.mask & w})
    return {"seed": seed, "arm": arm, "q": q, "q_n": len(q_x),
            "q_disagreements": sum(rule(x, 0) != rule(x, 1) for x in q_x),
            "stream_sha256": hashlib.sha256(canonical([a, b, ha, hb, bank])).hexdigest(),
            "reference": joint_reference(a, b, ha, hb),
            "heldout_n": heldout, "probe_n": probes, "rare_n": int(rare.sum()),
            "probe_bank": [{"x": f"{x:016x}", "label": rule(x, 0), "rare_a_shared_b": bool(tag)} for x, tag in zip(bank, rare)],
            "heldout_a_x": [f"{x:016x}" for x in ha], "heldout_b_x": [f"{x:016x}" for x in hb],
            "probe_c2w": c2w[-1], "probe_w2c": w2c[-1],
            "heldout_a_pre": pre_a, "heldout_a_post": a_curve[-1],
            "heldout_b": final_b, "acquisition_first": first, "acquisition_sustained": sustained,
            "b_curve": b_curve, "a_curve": a_curve, "probe_correct_curve": p_curve,
            "probe_c2w_curve": c2w, "probe_w2c_curve": w2c,
            "rare_margin_trajectory": trajectory,
            "outcomes_b": counts, "outcomes_a": dict(Counter(row["outcome"] for row in logs[:events])),
            "expiry_outcomes_a": {k: sum(row["expiry_outcomes"][k] for row in logs[:events]) for k in EXPIRY_OUTCOMES},
            "expiry_outcomes_b": {k: sum(row["expiry_outcomes"][k] for row in bs) for k in EXPIRY_OUTCOMES},
            "fresh_hits": t.frozen_fresh_hits, "fresh_trials": t.frozen_fresh_trials,
            "frozen_live_hits": t.frozen_live_hits, "frozen_live_trials": t.frozen_live_trials,
            "frozen_live_correct": t.frozen_live_correct,
            "frozen": len(p.frozen), "provisional": len(p.provisional), "expired": t.expired_count,
            "mutes": len(p.mutes), "frozen_links": len(frozen_links),
            "collapsed_links": t.collapsed_links, "unique_frozen_links": len({s.link for s in frozen_links}),
            "bystander_links": len([s for s in frozen_links
                                   if s.link.pair.mask >> 56]),
            "bystander_wires": bystander_wires,
            "bystander_firing_rates_b": [sum(bool(x & w) for x in b) / len(b) for w in WIRES[56:]],
            "link_kill": {"heldout_a": kill_a, "heldout_b": kill_b,
                          "probe_c2w": int((pre_kill & ~post_kill).sum()),
                          "probe_w2c": int((~pre_kill & post_kill).sum()),
                          "rare_margin": margins(kill_p)},
            "event_log_sha256": hashlib.sha256(canonical(logs)).hexdigest(),
            "event_log": logs}


def wilcoxon(values):
    """Exact two-sided paired signed-rank test by sign permutation, average tie ranks.
    Zero differences are removed. Integer doubled ranks avoid rounding.
    """
    nonzero = sorted((abs(v), v > 0) for v in values if v)
    ranks = []
    i = 0
    while i < len(nonzero):
        j = i + 1
        while j < len(nonzero) and nonzero[j][0] == nonzero[i][0]:
            j += 1
        ranks.extend((i + 1 + j, positive) for _, positive in nonzero[i:j])
        i = j
    total = sum(r for r, _ in ranks)
    plus = sum(r for r, sign in ranks if sign)
    observed = min(plus, total - plus)
    dist = Counter({0: 1})
    for r, _ in ranks:
        new = dist.copy()
        for value, count in dist.items():
            new[value + r] += count
        dist = new
    p = sum(c for s, c in dist.items() if min(s, total-s) <= observed) / 2**len(ranks)
    return {"n_nonzero": len(ranks), "w": observed / 2, "p_two_sided": p}


def summarize(rows):
    groups = {a: [r for r in rows if r["arm"] == a] for a in ("full", "no_links", "bystander")}
    result = {}
    for arm, rs in groups.items():
        if not rs:
            continue
        n = sum(sum(r["outcomes_b"].values()) for r in rs)
        drops = [(r["heldout_a_pre"] - r["heldout_a_post"]) / r["heldout_n"] for r in rs]
        fresh = sum(r["fresh_trials"] for r in rs)
        frozen_links = sum(r["frozen_links"] for r in rs)
        minted_pairs = []
        for r in rs:
            pairs = {(sw["link"]["pair"]["mask"], sw["link"]["pair"]["value"])
                     for event in r["event_log"] if event["phase"] == 1
                     for sw in event["committed_switches"] if sw["link"]}
            minted_pairs.extend(pairs)
        result[arm] = {
            "seeds": len(rs), "probe_c2w_total": sum(r["probe_c2w"] for r in rs),
            "probe_w2c_total": sum(r["probe_w2c"] for r in rs),
            "heldout_a_pre_median": float(np.median([r["heldout_a_pre"]/r["heldout_n"] for r in rs])),
            "heldout_a_post_median": float(np.median([r["heldout_a_post"]/r["heldout_n"] for r in rs])),
            "retention_drop_median": float(np.median(drops)), "retention_drop_worst": max(drops),
            "worst_seed": rs[drops.index(max(drops))]["seed"],
            "cap_exceeded_fraction": sum(r["outcomes_b"]["cap_exceeded"] for r in rs) / n,
            "headroom_rejected": sum(r["outcomes_b"]["headroom_rejected"] for r in rs),
            "cap_exceeded_fraction_all": sum(r["outcomes_b"]["cap_exceeded"]+r["outcomes_a"].get("cap_exceeded", 0) for r in rs)/(2*n),
            "headroom_rejected_all": sum(r["outcomes_b"]["headroom_rejected"]+r["outcomes_a"].get("headroom_rejected", 0) for r in rs),
            "expiry_outcomes_a": {k: sum(r["expiry_outcomes_a"][k] for r in rs) for k in EXPIRY_OUTCOMES},
            "expiry_outcomes_b": {k: sum(r["expiry_outcomes_b"][k] for r in rs) for k in EXPIRY_OUTCOMES},
            "ledger_guarded_losses_all": sum(e["ledger_correct_to_wrong_commit"] + e["ledger_correct_to_wrong_lifecycle"]
                                             for r in rs for e in r["event_log"]),
            "ledger_lifecycle_losses_b": sum(e["ledger_correct_to_wrong_lifecycle"] for r in rs for e in r["event_log"] if e["phase"] == 1),
            "ledger_commit_losses_b": sum(e["ledger_correct_to_wrong_commit"] for r in rs for e in r["event_log"] if e["phase"] == 1),
            "heldout_b_median": float(np.median([r["heldout_b"]/r["heldout_n"] for r in rs])),
            "acquisition_first_median": float(np.median([r["acquisition_first"] for r in rs])),
            "acquisition_sustained_median": float(np.median([r["acquisition_sustained"] for r in rs])),
            "frozen_probation_precision": sum(r["fresh_hits"] for r in rs)/fresh if fresh else None,
            "frozen_fresh_hit_rate": sum(r["frozen_live_hits"] for r in rs)/sum(r["frozen_live_trials"] for r in rs) if sum(r["frozen_live_trials"] for r in rs) else None,
            "frozen_fresh_precision": sum(r["frozen_live_correct"] for r in rs)/sum(r["frozen_live_hits"] for r in rs) if sum(r["frozen_live_hits"] for r in rs) else None,
            "frozen_fresh_trials": fresh, "frozen_links": frozen_links,
            "bystander_link_admission_fraction": sum(r["bystander_links"] for r in rs)/frozen_links if frozen_links else None,
            "b_link_definitions_used": len(minted_pairs),
            "b_link_definitions_with_bystanders": sum(bool(mask >> 56) for mask, _ in minted_pairs),
            "b_link_definition_bystander_fraction": sum(bool(mask >> 56) for mask, _ in minted_pairs)/len(minted_pairs) if minted_pairs else None,
            "bystander_wire_admission_fraction": sum(len(r["bystander_wires"]) for r in rs)/(8*len(rs)),
            "rare_margin_pre_median_by_seed": np.median([r["rare_margin_trajectory"][0] for r in rs], axis=0).tolist(),
            "rare_margin_post_median_by_seed": np.median([r["rare_margin_trajectory"][-1] for r in rs], axis=0).tolist(),
            "link_kill_a_accuracy_delta_median": float(np.median([(r["link_kill"]["heldout_a"]-r["heldout_a_post"])/r["heldout_n"] for r in rs])),
            "link_kill_b_accuracy_delta_median": float(np.median([(r["link_kill"]["heldout_b"]-r["heldout_b"])/r["heldout_n"] for r in rs])),
            "link_kill_probe_c2w_total": sum(r["link_kill"]["probe_c2w"] for r in rs),
            "b_curve_median_counts": np.median([r["b_curve"] for r in rs], axis=0).tolist(),
        }
    paired = []
    for f, n in zip(groups["full"], groups["no_links"]):
        assert f["seed"] == n["seed"] and f["stream_sha256"] == n["stream_sha256"]
        common = set(f["b_curve"]) & set(n["b_curve"])
        common = {v for v in common if v <= min(f["heldout_b"], n["heldout_b"])}
        if common:
            target = max(common)
            fi, ni = f["b_curve"].index(target), n["b_curve"].index(target)
            paired.append({"seed": f["seed"], "b_correct": target, "full_event": fi, "no_links_event": ni,
                           "full_drop": f["heldout_a_pre"]-f["a_curve"][fi],
                           "no_links_drop": n["heldout_a_pre"]-n["a_curve"][ni],
                           "full_c2w": f["probe_c2w_curve"][fi], "no_links_c2w": n["probe_c2w_curve"][ni]})
    result["paired"] = {
        "at_exact_matched_b": paired,
        "matched_seed_count": len(paired),
        "matched_b_median": float(np.median([p["b_correct"] for p in paired])) if paired else None,
        "matched_full_c2w_total": sum(p["full_c2w"] for p in paired),
        "matched_no_links_c2w_total": sum(p["no_links_c2w"] for p in paired),
        "matched_full_drop_median_counts": float(np.median([p["full_drop"] for p in paired])) if paired else None,
        "matched_no_links_drop_median_counts": float(np.median([p["no_links_drop"] for p in paired])) if paired else None,
        "wilcoxon_final_probe_c2w": wilcoxon([f["probe_c2w"]-n["probe_c2w"] for f,n in zip(groups["full"],groups["no_links"])]),
        "wilcoxon_final_b": wilcoxon([f["heldout_b"]-n["heldout_b"] for f,n in zip(groups["full"],groups["no_links"])]),
        "wilcoxon_matched_probe_c2w": wilcoxon([p["full_c2w"]-p["no_links_c2w"] for p in paired]),
        "wilcoxon_matched_a_drop": wilcoxon([p["full_drop"]-p["no_links_drop"] for p in paired]),
    }
    full = groups["full"]
    result["q"] = sum(r["q_disagreements"] for r in full)/sum(r["q_n"] for r in full)
    result["q_assertion"] = all(abs(r["q"]-.25) < .04 for r in full)
    result["reference_a_median"] = float(np.median([r["reference"]["heldout_a"] for r in full]))
    result["reference_b_median"] = float(np.median([r["reference"]["heldout_b"] for r in full]))
    return result


def _job(args):
    seed, arm = args
    row = run_arm(seed, arm)
    print(f"completed {arm} seed {seed}: C2W={row['probe_c2w']}, B={row['heldout_b']}", flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--diagnostic-seeds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("training/reports/addition_memory.json"))
    args = parser.parse_args()
    jobs = [(seed, arm) for seed in range(args.seeds) for arm in ("full", "no_links")]
    jobs += [(seed, "bystander") for seed in range(args.diagnostic_seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_job, jobs))
    summary = summarize(rows)
    assert summary["q_assertion"]
    data = {"configuration": {"width": WIDTH, "cap": CAP, "ttl": TTL, "pool": POOL,
                             "max_literals": MAX_LITERALS, "max_rewires": MAX_REWIRES,
                             "min_distance": MIN_DISTANCE, "min_support": MIN_SUPPORT, "min_lift": MIN_LIFT,
                             "ledger_capacity": 20_000, "events_per_phase": 1000, "heldout_per_phase": 1000,
                             "probe_n": 800, "seeds": args.seeds, "diagnostic_seeds": args.diagnostic_seeds,
                             "numpy_version": np.__version__, "phase_visible_to_predictor": False,
                             "expiry_policy": "guard_removal_defer_until_next_ttl_unless_existing_freeze_passes",
                             "diagnostic_bystander_bits": list(range(56,64)), "diagnostic_bystander_probability": .90},
            "summary": summary, "runs": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(canonical(data) + b"\n")
    print(json.dumps({k: {a:b for a,b in v.items() if a not in ("b_curve_median_counts", "at_exact_matched_b")}
                      if isinstance(v, dict) else v for k,v in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
