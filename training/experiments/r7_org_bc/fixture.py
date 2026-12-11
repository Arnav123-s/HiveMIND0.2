"""32-wire version of the pinned v3 switch_org.data fixture.

Thin only the B training exceptions before activating motifs. Keep the
original selector conditioning and every other R7 split for a given seed.
Split and fingerprint come from the unchanged pinned harness.
"""
import hashlib

import numpy as np

from training.experiments.switch_org.data import Split, fingerprint, pack
from .protocol import (ASSESS_ROWS, B_TRAIN_EXCEPTIONS, EARLY_WIRES, GUARD_ROWS,
                       INPUT_WIRES, PHASES, TRAIN_ROWS)


def rule_layout(seed):
    rng = np.random.default_rng(seed)
    early = rng.permutation(EARLY_WIRES)
    late = rng.permutation(np.arange(EARLY_WIRES, INPUT_WIRES))
    base, exception, disjoint = (early[:8].reshape(4, 2),
                                 early[8:16].reshape(4, 2), late[:8].reshape(4, 2))
    patterns = rng.integers(0, 2, (12, 2), dtype=np.uint8)
    motifs = np.concatenate((base, exception, disjoint))
    return rng, motifs, patterns


def selector_for(seed):
    """As in v3: replace only colliding draws with seeded distractor wires."""
    _, motifs, _ = rule_layout(seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 333]))
    original = rng.choice(INPUT_WIRES, 2, replace=False).tolist()
    excluded = set(motifs.ravel())
    available = [w for w in range(INPUT_WIRES) if w not in excluded and w not in original]
    replacements = iter(rng.choice(available, sum(w in excluded for w in original),
                                   replace=False).tolist())
    return [next(replacements) if w in excluded else w for w in original]


def pack32(x):
    """Use the original signed-int64 packing; upper 32 bits remain zero."""
    assert x.shape[1] == INPUT_WIRES
    return pack(np.pad(x, ((0, 0), (0, 64 - INPUT_WIRES)), constant_values=0))


def generate(seed):
    """Independent train, guard and assessment draws; never pass rule metadata to Machine."""
    rng, motifs, patterns = rule_layout(seed)
    selector = selector_for(seed)
    weights = np.array([1, 2], dtype=np.uint8)
    assert len(set(motifs.ravel())) == 24
    assert len(set(selector)) == 2 and not set(selector) & set(motifs.ravel())
    assert INPUT_WIRES - len(set(motifs.ravel()) | set(selector)) == 6

    def sample(phase, split_name, n):
        # This is the v3 stratified sampling/label logic, with 32 raw bits.
        m = 0 if phase == "A" else round(n * (0.3 if phase == "B" else 0.5))
        kind = np.concatenate((np.zeros(n-m, dtype=np.int64), np.ones(m, dtype=np.int64)))
        cls = np.concatenate((rng.permutation(np.arange(n-m) % 4), rng.permutation(np.arange(m) % 4)))
        if phase == "B" and split_name == "train":
            # Keep the original permutations and RNG position. Convert the
            # excess to ordinary stays before setting domains, bits or labels.
            # The final independent shuffle mixes both kinds across thirds.
            for c in range(4):
                ix = np.flatnonzero((kind == 1) & (cls == c))
                kind[ix[B_TRAIN_EXCEPTIONS // 4:]] = 0
        x = rng.integers(0, 2, (n, INPUT_WIRES), dtype=np.uint8)
        for j, wires in enumerate(motifs):
            code = int(patterns[j] @ weights)
            nonmatch = np.array([v for v in range(4) if v != code])
            values = rng.choice(nonmatch, n)
            x[:, wires] = (values[:, None] >> np.arange(2)) & 1
        y = cls.copy()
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
        return Split(pack32(x[order]), y[order], kind[order], composition[order])

    sizes = (("train", TRAIN_ROWS), ("guard", GUARD_ROWS), ("test", ASSESS_ROWS))
    data = {p: {s: sample(p, s, n) for s, n in sizes} for p in PHASES}
    for p in PHASES:
        for s, n in sizes:
            split = data[p][s]
            assert all(len(a) == n for a in (split.x, split.y, split.kind, split.composition))
            assert set(split.y) == set(range(4))
            if p == "B" and s == "train":
                assert np.all(np.bincount(split.y[split.kind == 1], minlength=4) == B_TRAIN_EXCEPTIONS // 4)
                assert split.kind.sum() == B_TRAIN_EXCEPTIONS
            else:
                assert split.kind.sum() == round(n * {"A": 0, "B": 0.3, "C": 0.5}[p])
            assert np.all((split.x >= 0) & (split.x < (1 << INPUT_WIRES)))
            if p == "C":
                assert (split.composition[split.kind == 0] == -1).all()
                assert (split.composition == 0).sum() == (split.composition == 1).sum() == n // 4
    return data


def split_hashes(data):
    """Order-sensitive hashes of raw inputs, labels and evaluation-only metadata."""
    hashes = {}
    for phase in PHASES:
        for name in ("train", "guard", "test"):
            h = hashlib.sha256()
            s = data[phase][name]
            for a in (s.x, s.y, s.kind, s.composition):
                h.update(a.astype("<i8").tobytes())
            hashes[f"{phase}/{name}"] = h.hexdigest()
    return {"data_sha256": fingerprint(data), "split_sha256": hashes}
