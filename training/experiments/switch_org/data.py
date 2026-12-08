"""Paired, stratified streams. Rule metadata is never passed to the learner."""
from dataclasses import dataclass
import hashlib

import numpy as np

PHASES = ("A", "B", "C")
COMPOSITION_TARGETS = ("C-compositional-same-bank", "C-compositional-cross-bank")


@dataclass(frozen=True)
class Split:
    x: np.ndarray  # packed signed int64, one bit per input wire
    y: np.ndarray
    kind: np.ndarray  # 0=A/stay/disjoint, 1=exception/compositional
    composition: np.ndarray  # -1=not compositional, 0=same-bank, 1=cross-bank


def pack(x):
    return np.packbits(x, axis=1, bitorder="little").copy().view("<i8").ravel()


def rule_layout(seed):
    """Original seeded motif locations and patterns; no domain metadata for learner."""
    rng = np.random.default_rng(seed)
    early = rng.permutation(40)
    late = rng.permutation(np.arange(40, 64))
    base, exception, disjoint = (early[:8].reshape(4, 2),
                                 early[8:16].reshape(4, 2), late[:8].reshape(4, 2))
    patterns = rng.integers(0, 2, (12, 2), dtype=np.uint8)
    motifs = np.concatenate((base, exception, disjoint))
    return rng, motifs, patterns


def selector_for(seed):
    """Keep the original two-wire draw unless it collides with a planted motif.

    Routing bits must be distractor wires so a motif can occupy its designated
    source domains without changing its exact-match rule.
    """
    _, motifs, _ = rule_layout(seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 333]))
    original = rng.choice(64, 2, replace=False).tolist()
    excluded = set(motifs.ravel())
    available = [w for w in range(64) if w not in excluded and w not in original]
    replacements = iter(rng.choice(available, sum(w in excluded for w in original),
                                   replace=False).tolist())
    return [next(replacements) if w in excluded else w for w in original]


def generate(seed, n_train=1000, n_holdout=300):
    """300 held-out rows = 100 guard + 200 independent evaluation by default."""
    rng, motifs, patterns = rule_layout(seed)
    selector = selector_for(seed)
    weights = np.array([1, 2], dtype=np.uint8)

    def sample(phase, n):
        # Balanced rules within each stratum; exact mixture up to integer rounding.
        m = 0 if phase == "A" else round(n * (0.3 if phase == "B" else 0.5))
        kind = np.concatenate((np.zeros(n-m, dtype=np.int64), np.ones(m, dtype=np.int64)))
        cls = np.concatenate((rng.permutation(np.arange(n-m) % 4), rng.permutation(np.arange(m) % 4)))
        x = rng.integers(0, 2, (n, 64), dtype=np.uint8)
        # Every inactive motif is uniformly drawn from its three nonmatching patterns.
        for j, wires in enumerate(motifs):
            code = int(patterns[j] @ weights)
            nonmatch = np.array([v for v in range(4) if v != code])
            values = rng.choice(nonmatch, n)
            x[:, wires] = (values[:, None] >> np.arange(2)) & 1
        y = cls.copy()
        # Motif c is observed in A/B only in domains c and (c+1)%4.
        # The pair (c,c+1) therefore shares bank c+1, but its exclusive
        # source domains are c and c+2. Balance both composition types
        # within each pair, with equal totals up to one row.
        composition = np.full(n, -1, dtype=np.int64)
        domain = np.full(n, -1, dtype=np.int64)
        if phase in ("A", "B"):
            for k in (0, 1):
                for c in range(4):
                    ix = np.flatnonzero((kind == k) & (cls == c))
                    domain[ix] = (c + np.arange(len(ix)) % 2) % 4
        else:
            offset = 0
            for c in range(4):
                ix = np.flatnonzero((kind == 1) & (cls == c))
                composition[ix] = (np.arange(len(ix)) + offset) % 2
                offset = (offset + len(ix)) % 2
                same = ix[composition[ix] == 0]
                cross = ix[composition[ix] == 1]
                domain[same] = (c + 1) % 4
                # Only one ingredient was ever positive in the active bank.
                # The other ingredient must transfer from a different bank.
                domain[cross] = (c + 2 * (np.arange(len(cross)) % 2)) % 4
        routed = domain >= 0
        x[np.ix_(routed, selector)] = ((domain[routed, None] >> np.arange(2)) & 1)
        for i, (c, k) in enumerate(zip(cls, kind)):
            if phase in ("A", "B"):
                active = [c]
                if k:
                    active.append(4 + c)
                    y[i] = (c + 1) % 4
            elif k:
                active = [c, (c + 1) % 4]
                y[i] = (c + 2) % 4
            else:
                active = [8 + c]
            for j in active:
                x[i, motifs[j]] = patterns[j]
        order = rng.permutation(n)
        return Split(pack(x[order]), y[order], kind[order], composition[order])

    guard_n = n_holdout // 3
    data = {phase: {name: sample(phase, size) for name, size in
                    (("train", n_train), ("guard", guard_n), ("test", n_holdout - guard_n))}
            for phase in PHASES}
    # Rule definitions and all samples are reproducible from seed, independent of arm.
    return data


def fingerprint(data):
    h = hashlib.sha256()
    for phase in PHASES:
        for name in ("train", "guard", "test"):
            split = data[phase][name]
            for a in (split.x, split.y, split.kind, split.composition):
                h.update(a.astype("<i8").tobytes())
    return h.hexdigest()
