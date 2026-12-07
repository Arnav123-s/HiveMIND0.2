"""Four-arm cycle-2 experiment; no production imports. See addition_memory_links.md."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from training.experiments import addition_memory as m

ARMS = ("no_links", "exact", "tie_locked", "muting")
OUT = Path("training/reports/addition_memory_links")


def joint(a, b):
    if (a.value ^ b.value) & a.mask & b.mask:
        return None
    return m.pattern(a.mask | b.mask, a.value | b.value)


def match(xs, p):
    return (xs & np.uint64(p.mask)) == np.uint64(p.value)


@dataclass(frozen=True)
class Pair:
    a: int
    b: int
    scope: m.Pattern
    vote: int


def options(p, t, x, y, target=None):
    """Phase-local support and lift, with the cycle-2 support/exclusive-support thresholds."""
    xs, ys = m.history(t)
    # Frozen parents cannot vanish during probation settlement.
    fired = [s for s in p.frozen if m.fires(x, s, p)]
    unique = {}
    for s in fired:
        unique.setdefault(s.scope, s)
    candidates = list(unique.values())
    target_mask = ys == y
    masks = {s.scope: match(xs, s.scope) for s in fired}
    pairs = ((a, b) for i, a in enumerate(candidates) for b in candidates[i+1:]) if target is None else (
        (target, b) for b in candidates if b.scope != target.scope)
    ranked = []
    for a, b in pairs:
        am, bm = masks[a.scope], masks[b.scope]
        both = am & bm
        n = int(both.sum())
        if n < m.MIN_SUPPORT or any(int((v & ~both).sum()) < m.MIN_SUPPORT for v in (am, bm)):
            continue
        if any(v.mean() > .85 and (~v).sum() < m.MIN_SUPPORT for v in (am, bm)):
            continue
        precision = target_mask[both].mean()
        comparator = max(target_mask[am].mean(), target_mask[bm].mean()) if target is None else target_mask[am].mean()
        lift = float(precision - comparator)
        if lift >= m.MIN_LIFT - 1e-12:
            ranked.append((-lift, -n, a.id, b.id, Pair(a.id, b.id, joint(a.scope, b.scope), y)))
    return [item[-1] for item in sorted(ranked, key=lambda v: v[:-1])]


class Policy:
    def __init__(self, arm):
        self.arm = arm
        self.links = []
        self.mutes = []
        self.rejections = Counter()

    def tie_votes(self, xs):
        scores = np.zeros(len(xs), np.int32)
        for link in self.links:
            scores += match(xs, link.scope) * link.vote
        return scores

    def winners(self, xs, base, off=False):
        if self.arm == "tie_locked" and not off and self.links:
            return m.labels(np.where(base == 0, self.tie_votes(xs), base))
        return m.labels(base)

    def winner(self, x, p, score):
        if self.arm == "tie_locked" and score == 0:
            score = sum(link.vote for link in self.links if link.scope.matches(x))
        return 1 if score > 0 else -1

    def guard(self, p, trial, ledger, before, after):
        if self.arm != "tie_locked" or not self.links:
            return True
        n = ledger.n
        ys = ledger.y[:n]
        # The ledger stores ordinary signed margins; tier 2 is consulted only at base ties.
        a, b = before[:n] * ys, after[:n] * ys
        tie = self.tie_votes(ledger.x[:n])
        old = m.labels(np.where(a == 0, tie, a))
        new = m.labels(np.where(b == 0, tie, b))
        safe = not np.any((old == ys) & (new != ys))
        if not safe:
            self.rejections["ordinary_or_expiry_tie_guard"] += 1
        return safe

    def repair(self, p, t, x, y, score):
        ledger = t.ledger
        n = ledger.n
        ys = ledger.y[:n]
        if self.arm == "tie_locked":
            if score != 0:
                return p, []
            base = ledger.margin[:n] * ys
            tied = base == 0
            old = self.tie_votes(ledger.x[:n])
            for link in options(p, t, x, y):
                if link in self.links:
                    continue
                trial = old + match(ledger.x[:n], link.scope) * y
                if (1 if sum(l.vote for l in self.links if l.scope.matches(x)) + y > 0 else -1) != y:
                    continue
                if np.any(tied & (m.labels(old) == ys) & (m.labels(trial) != ys)):
                    self.rejections["tied_ledger"] += 1
                    continue
                self.links.append(link)
                return p, [asdict(link)]
        elif self.arm == "muting" and score > 0 and y == -1:
            # The cycle-2 numeric +1 switch is a positive-class vote; only it is eligible.
            for a in p.frozen:
                if a.vote != 1 or not m.fires(x, a, p):
                    continue
                for link in options(p, t, x, y, a):
                    if link in self.links:
                        continue
                    reach = ledger.reach(link.scope)
                    if np.any(ys[ledger.indices(reach)] == a.vote):
                        self.rejections["zero_overlap"] += 1
                        continue
                    reach &= m.active_reach(ledger, a, p)
                    if ledger.headroom(reach, -1) < 1:
                        self.rejections["ledger_guard"] += 1
                        continue
                    gate = m.Mute(a.id, link.scope)
                    trial = replace(p, mutes=p.mutes + (gate,))
                    old = ledger.margin.copy()
                    ledger.delta(reach, -1)
                    assert not np.any(((old[:n] > 0) | ((old[:n] == 0) & (ys == -1))) &
                                      ~((ledger.margin[:n] > 0) | ((ledger.margin[:n] == 0) & (ys == -1))))
                    self.links.append(link)
                    self.mutes.append(gate)
                    return trial, [asdict(link)]
        return p, []

    def off_state(self, p):
        if self.arm != "muting":
            return p
        return replace(p, mutes=tuple(g for g in p.mutes if g not in self.mutes))


@dataclass(frozen=True)
class Shortcut:
    trigger: m.Pattern
    a: int
    b: int
    n0: int
    tally: tuple[int, int]
    skip: tuple[int, ...]
    # Frozen snapshot of scoped gates on masked switches, needed because the
    # cycle-2 baseline already includes ordinary mute gates.
    signatures: tuple[tuple[int, tuple[m.Pattern, ...]], ...]


def gate_map(p):
    gates = {}
    for g in p.mutes:
        gates.setdefault(g.target, []).append(g.scope)
    return {i: tuple(gs) for i, gs in gates.items()}


def implies(p, q):
    return p.mask & q.mask == q.mask and p.value & q.mask == q.value


def build_shortcut(p, a, b):
    trigger = joint(a.scope, b.scope)
    if trigger is None:
        raise ValueError("contradictory trigger")
    gates = gate_map(p)
    pool = p.frozen + p.provisional
    tally = [0, 0]
    skip = []
    for s in pool:
        gs = gates.get(s.id, ())
        if joint(s.scope, trigger) is None or any(implies(trigger, g) for g in gs):
            skip.append(s.id)
        elif implies(trigger, s.scope) and all(joint(trigger, g) is None for g in gs):
            tally[int(s.vote > 0)] += 1
            skip.append(s.id)
    return Shortcut(trigger, a.id, b.id, len(pool), tuple(tally), tuple(skip),
                    tuple((i, gates.get(i, ())) for i in skip))


def valid_shortcut(p, link, gates):
    ids = {s.id for s in p.frozen+p.provisional}
    return bool(link and link.a in ids and link.b in ids and
                all(i in ids and gates.get(i, ()) == gs for i, gs in link.signatures))


def trigger_rows(xs, link, gates):
    rows = match(xs, link.trigger)
    for i in (link.a, link.b):
        for g in gates.get(i, ()):
            rows &= ~match(xs, g)
    return rows


def discover(p, t):
    xs, _ = m.history(t)
    if len(xs) < m.MIN_SUPPORT:
        return None
    gates = gate_map(p)
    unique = {}
    for s in p.frozen:
        unique.setdefault((s.scope, gates.get(s.id, ())), s)
    ss = list(unique.values())
    masks = []
    for s in ss:
        firing = match(xs, s.scope)
        for g in gates.get(s.id, ()):
            firing &= ~match(xs, g)
        masks.append(firing)
    best = None
    for i, a in enumerate(ss):
        for j in range(i+1, len(ss)):
            b = ss[j]
            n = int((masks[i] & masks[j]).sum())
            if n >= m.MIN_SUPPORT:
                link = build_shortcut(p, a, b)
                merit = n * len(link.skip)
                if best is None or merit > best[0]:
                    best = merit, link
    return best[1] if best else None


class Tallies:
    """Two vote totals; evaluator-local immutable-pattern memoization."""
    def __init__(self, xs):
        self.x = np.asarray(xs, np.uint64)
        self.last = None
        self.value = None
        self.cache = {}

    def score(self, p, shortcut=None):
        key = (p, shortcut)
        if key == self.last:
            return self.value
        gates = gate_map(p)
        if not valid_shortcut(p, shortcut, gates):
            shortcut = None
        trigger = trigger_rows(self.x, shortcut, gates) if shortcut else None
        outside = ~trigger if shortcut else None
        skip = set(shortcut.skip) if shortcut else set()
        votes = np.zeros((2, len(self.x)), np.int32)
        if shortcut:
            votes[:, trigger] = np.asarray(shortcut.tally)[:, None]
        groups = Counter((s.scope, s.vote, gates.get(s.id, ()), s.id in skip)
                         for s in p.frozen + p.provisional)
        active = {}
        for (scope, v, gs, masked), count in groups.items():
            # Masked switches evaluate only exterior rows, not the trigger rows.
            ckey = (scope, gs, outside.tobytes() if masked else None)
            firing = self.cache.get(ckey)
            if firing is None:
                xx = self.x[outside] if masked else self.x
                firing = match(xx, scope)
                for g in gs:
                    firing &= ~match(xx, g)
            active[ckey] = firing
            if masked:
                votes[int(v > 0), outside] += firing * count
            else:
                votes[int(v > 0)] += firing * count
        self.cache = active
        self.last, self.value = key, votes
        return votes


def base_score(votes):
    return votes[1] - votes[0]


def buckets(base, flipped):
    margins = np.abs(base[flipped])
    return [int((margins == 0).sum()), int((margins == 1).sum()), int((margins >= 2).sum())]


def run(seed, arm, out, events=1000, heldout=1000, probes=800):
    a,b,ha,hb,bank = m.make_stream(seed, events, heldout, probes)
    xs = np.asarray(ha+hb+bank, np.uint64)
    ys = np.array([m.rule(x,0) for x in ha] + [m.rule(x,1) for x in hb] + [m.rule(x,0) for x in bank])
    rare = np.array([(x & 15)==15 for x in bank])
    policy = Policy(arm)
    p = m.PredictionState()
    t = m.TrainingState(m.Ledger(seed))
    ev, exact, off = Tallies(xs), Tallies(xs), Tallies(xs)
    logs = []
    shortlist = []
    shortcut = None
    equality = hashlib.sha256()
    mismatch = checks = hits = 0
    base_time = shortcut_time = 0.
    curves = {mode: {"a_curve": [], "b_curve": [], "probe_correct_curve": [],
                     "probe_c2w_curve": [0], "probe_w2c_curve": [0], "margin_split": [0,0,0],
                     "rare_margin_trajectory": []} for mode in ("on","off")}
    old = {}
    old_base = {}
    pre_state = None
    for phase, stream in enumerate((a,b)):
        for i,x in enumerate(stream):
            p, log = m.update(p, t, x, m.rule(x,phase), phase, False,
                              policy=policy if arm in ("tie_locked","muting") else None)
            logs.append(log)
            if arm == "exact" and (t.event % m.TTL == 0 or t.event == events):
                candidate = discover(p,t)
                if candidate is not None and candidate != shortcut:
                    shortcut = candidate
                    shortlist.append(candidate)
            # Cycle-2 evaluation stream: pre-B, then every B event boundary.
            if phase == 0 and i != events-1:
                continue
            start = perf_counter()
            votes = ev.score(p)
            base_time += perf_counter()-start
            if arm == "exact":
                start = perf_counter()
                got = exact.score(p,shortcut)
                shortcut_time += perf_counter()-start
                mismatch += int(np.any(votes != got,axis=0).sum())
                checks += len(xs)
                if valid_shortcut(p, shortcut, gate_map(p)):
                    hits += int(trigger_rows(xs,shortcut,gate_map(p)).sum())
            equality.update(votes.tobytes())
            base = base_score(votes)
            if phase == 0:
                pre_state = {"prediction":asdict(p),"links":[asdict(l) for l in policy.links],
                             "mute_links":[asdict(g) for g in policy.mutes]}
            for mode in ("on","off"):
                if mode == "off" and arm not in ("tie_locked","muting"):
                    continue
                s = base if mode == "on" else base_score(off.score(policy.off_state(p)))
                correct = policy.winners(xs,s,mode=="off") == ys
                c = curves[mode]
                c["a_curve"].append(int(correct[:heldout].sum()))
                c["b_curve"].append(int(correct[heldout:2*heldout].sum()))
                probe = correct[2*heldout:]
                c["probe_correct_curve"].append(int(probe.sum()))
                signed = s[2*heldout:][rare]*ys[2*heldout:][rare]
                c["rare_margin_trajectory"].append([float(np.percentile(signed,5)),float(np.median(signed))])
                if mode in old:
                    flipped = old[mode] & ~probe
                    c["probe_c2w_curve"].append(c["probe_c2w_curve"][-1]+int(flipped.sum()))
                    c["probe_w2c_curve"].append(c["probe_w2c_curve"][-1]+int((~old[mode]&probe).sum()))
                    # Base margin immediately before the event, with redesigned effects off.
                    c["margin_split"] = [a+b for a,b in zip(c["margin_split"],buckets(old_base[mode],flipped))]
                old[mode] = probe
                old_base[mode] = base_score(off.score(policy.off_state(p)))[2*heldout:] if arm == "muting" else base[2*heldout:]
    live = t.ledger
    assert np.array_equal(np.array([m.predict(int(x),p)*int(y) for x,y in zip(live.x[:live.n],live.y[:live.n])]),live.margin[:live.n])
    assert np.array_equal(base_score(ev.score(p)),np.array([m.predict(int(x),p) for x in xs]))
    def finish(c):
        c.update(probe_c2w=c["probe_c2w_curve"][-1],probe_w2c=c["probe_w2c_curve"][-1],
                 heldout_a_pre=c["a_curve"][0],heldout_a_post=c["a_curve"][-1],heldout_b=c["b_curve"][-1])
        assert sum(c["margin_split"]) == c["probe_c2w"]
        assert c["probe_correct_curve"][-1]==c["probe_correct_curve"][0]-c["probe_c2w"]+c["probe_w2c"]
        return c
    row = {"seed":seed,"arm":arm,"stream_sha256":hashlib.sha256(m.canonical([a,b,ha,hb,bank])).hexdigest(),
           **finish(curves["on"]), "diagnostic":finish(curves["off"]) if arm in ("tie_locked","muting") else None,
           "frozen":len(p.frozen),"provisional":len(p.provisional),"expired":t.expired_count,
           "mutes":len(p.mutes),"redesigned_links":len(policy.links),"shortcuts":len(shortlist),
           "pool":len(p.frozen)+len(p.provisional)+len(p.mutes)+(len(policy.links) if arm=="tie_locked" else 0)+len(shortlist),
           "ordinary_pool":len(p.frozen)+len(p.provisional),
           "ledger_losses":sum(l["ledger_correct_to_wrong_lifecycle"]+l["ledger_correct_to_wrong_commit"] for l in logs),
           "outcomes_b":dict(Counter(l["outcome"] for l in logs[events:])),
           "expiry_outcomes_b":{k:sum(l["expiry_outcomes"][k] for l in logs[events:]) for k in m.EXPIRY_OUTCOMES},
           "vote_sha256":equality.hexdigest(),"mismatches":mismatch,"equality_checks":checks,"shortcut_trigger_rows":hits,
           "base_seconds":base_time,"shortcut_seconds":shortcut_time,"rejections":dict(policy.rejections),
           "event_log_sha256":hashlib.sha256(m.canonical(logs)).hexdigest()}
    artifact = {"pre_b":pre_state,"prediction":asdict(p),"links":[asdict(l) for l in policy.links],
                "mute_links":[asdict(g) for g in policy.mutes],"shortcuts":[asdict(l) for l in shortlist],
                "trainer":{"event":t.event,"next_id":t.next_id,"pool":[asdict(g) for g in t.pool],
                           "history_x":t.history_x,"history_y":t.history_y,"minted_inputs":t.minted_inputs,
                           "ledger":{"x":live.x[:live.n].tolist(),"y":live.y[:live.n].tolist(),"margin":live.margin[:live.n].tolist(),
                                     "phase":live.phase[:live.n].tolist(),"priority":live.priority[:live.n].tolist()}},
                "event_log":logs, "metrics":row}
    path = out / f"{arm}-{seed:02}.json.gz"
    path.write_bytes(gzip.compress(m.canonical(artifact),mtime=0))
    print(f"{arm} {seed}: {row['probe_c2w']} C2W, B {row['heldout_b']}, {row['redesigned_links']} links, {mismatch} mismatches",flush=True)
    return row


def job(args):
    return run(*args)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("--seeds",type=int,default=20)
    ap.add_argument("--output",type=Path,default=OUT)
    ap.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(job,[(i,a,args.output) for i in range(args.seeds) for a in args.arms]))
    (args.output/"metrics.json").write_bytes(m.canonical(rows)+b"\n")


if __name__=="__main__":
    main()
