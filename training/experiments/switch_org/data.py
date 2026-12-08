"""Paired, stratified streams. Rule metadata is never passed to the learner."""
from dataclasses import dataclass
import hashlib

import numpy as np

PHASES = ("A", "B", "C")


@dataclass(frozen=True)
class Split:
    x: np.ndarray  # packed signed int64, one bit per input wire
    y: np.ndarray
    kind: np.ndarray  # 0=A/stay/disjoint, 1=exception/compositional


def pack(x):
    return np.packbits(x, axis=1, bitorder="little").copy().view("<i8").ravel()


def generate(seed, n_train=1000, n_holdout=300):
    """300 held-out rows = 100 guard + 200 independent evaluation by default."""
    rng = np.random.default_rng(seed)
    early = rng.permutation(40)
    late = rng.permutation(np.arange(40, 64))
    base, exception, disjoint = (early[:8].reshape(4, 2),
                                 early[8:16].reshape(4, 2), late[:8].reshape(4, 2))
    patterns = rng.integers(0, 2, (12, 2), dtype=np.uint8)
    motifs = np.concatenate((base, exception, disjoint))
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
        return Split(pack(x[order]), y[order], kind[order])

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
            for a in (split.x, split.y, split.kind):
                h.update(a.astype("<i8").tobytes())
    return h.hexdigest()
