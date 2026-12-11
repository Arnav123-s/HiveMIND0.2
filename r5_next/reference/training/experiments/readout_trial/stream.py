"""Arm-independent seeded wire inputs, proposals, and calibration bank.

Inputs are stored as seeds plus sparse overrides; a wire's background value is
a deterministic pseudorandom Bernoulli(.05) draw, not redrawn by an arm.
"""
from dataclasses import dataclass
import random
import numpy as np
from .calibration import BANK_SIZE, P, bank_threshold

MASK = (1 << 64) - 1
LIMIT = int(P * (1 << 64))
CLASSES = 3
SUBTYPES = 2


def mix(x):
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9 & MASK
    x = (x ^ (x >> 27)) * 0x94d049bb133111eb & MASK
    return x ^ (x >> 31)


@dataclass(frozen=True)
class Input:
    seed: int
    on: frozenset = frozenset()
    off: frozenset = frozenset()

    def value(self, wire):
        if wire in self.on:
            return True
        if wire in self.off:
            return False
        return mix(self.seed ^ mix(wire + 1)) < LIMIT


@dataclass(frozen=True)
class Switch:
    wires: tuple
    pattern: tuple

    def __post_init__(self):
        if not self.wires or len(self.wires) != len(self.pattern) or len(set(self.wires)) != len(self.wires):
            raise ValueError("switch requires a nonempty exact pattern on distinct wires")

    @classmethod
    def single(cls, wire):
        return cls((wire,), (True,))

    def fires(self, x):
        return all(x.value(w) == b for w, b in zip(self.wires, self.pattern))


@dataclass(frozen=True)
class Event:
    label: int
    subtype: int
    x: Input
    switches: tuple
    inhibitory: bool = False


class Stream:
    def __init__(self, seed):
        self.seed = seed
        rng = self.rng("bank")
        self.bank = tuple(Input(rng.getrandbits(64)) for _ in range(BANK_SIZE))
        self._thresholds = {}

    def rng(self, phase):
        return random.Random(f"{self.seed}:{phase}")

    @staticmethod
    def pool(label, subtype):
        start = 128 * (label * SUBTYPES + subtype)
        return tuple(range(start, start + 64))

    @classmethod
    def core(cls, label, subtype):
        return cls.pool(label, subtype)[:20]

    def positive(self, rng, label, subtype):
        pool = self.pool(label, subtype)
        return Input(rng.getrandbits(64), frozenset(self.core(label, subtype) + tuple(rng.sample(pool[20:], 8))))

    def heldout(self, per_subtype, phase="heldout"):
        rng = self.rng(phase)
        return tuple((c, s, self.positive(rng, c, s)) for c in range(CLASSES)
                     for s in range(SUBTYPES) for _ in range(per_subtype))

    def calibration_positives(self, label, subtype):
        rng = self.rng(f"calibration-positive:{label}:{subtype}")
        return tuple(self.positive(rng, label, subtype) for _ in range(64))

    def events(self, updates):
        rng = self.rng("learning")
        learning = []
        for repeat in range(12):
            positions = [(c, s) for c in range(CLASSES) for s in range(SUBTYPES)]
            rng.shuffle(positions)
            for c, s in positions:
                x = self.positive(rng, c, s)
                wires = rng.sample(sorted(x.on), 8)
                learning.append(Event(c, s, x, tuple(map(Switch.single, wires))))
        rng = self.rng("correction")
        corrections = []
        for c in range(CLASSES):
            for s in range(SUBTYPES):
                pool = self.pool(c, s)
                x = Input(rng.getrandbits(64), frozenset(pool))
                corrections.append(Event(c, s, x, tuple(map(Switch.single, pool))))
                # Correct the rival by appending inhibition on the same pattern.
                corrections.append(Event((c+1) % CLASSES, s, x, tuple(map(Switch.single, pool)), True))
        rng = self.rng("unrelated")
        unrelated = []
        for i in range(updates):
            wires = tuple(range(10_000+64*i, 10_000+64*(i+1)))
            x = Input(rng.getrandbits(64), frozenset(wires))
            unrelated.append(Event(rng.randrange(CLASSES), -1, x, tuple(map(Switch.single, wires))))
        return tuple(learning), tuple(corrections), tuple(unrelated)

    def threshold_for(self, switches, bank):
        if bank is not self.bank:
            return bank_threshold(self.bank_counts(switches, bank))
        if switches not in self._thresholds:
            self._thresholds[switches] = int(bank_threshold(self.bank_counts(switches, bank)))
        return self._thresholds[switches]

    def bank_counts(self, switches, bank=None):
        bank = self.bank if bank is None else bank
        # Vectorized exact evaluation of the same stored inputs.
        seeds = np.array([x.seed for x in bank], dtype=np.uint64)
        if all(len(s.wires) == 1 and s.pattern == (True,) for s in switches):
            wires = [s.wires[0] for s in switches]
            a = seeds[:, None] ^ np.array([mix(w+1) for w in wires], dtype=np.uint64)[None, :]
            a = (a ^ (a >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
            a = (a ^ (a >> 27)) * np.uint64(0x94d049bb133111eb)
            values = (a ^ (a >> 31)) < np.uint64(LIMIT)
            if any(x.on or x.off for x in bank):
                columns = {}
                for j, wire in enumerate(wires):
                    columns.setdefault(wire, []).append(j)
                watched = set(columns)
                for i, x in enumerate(bank):
                    off_columns = [j for wire in watched & x.off for j in columns[wire]]
                    on_columns = [j for wire in watched & x.on for j in columns[wire]]
                    if off_columns:
                        values[i,off_columns] = False
                    if on_columns:
                        values[i,on_columns] = True
            return values.sum(axis=1)
        counts = np.zeros(len(bank), dtype=np.int16)
        for switch in switches:
            fires = np.ones(len(bank), dtype=bool)
            for wire, bit in zip(switch.wires, switch.pattern):
                key = np.uint64(mix(wire + 1))
                a = seeds ^ key
                a = (a ^ (a >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
                a = (a ^ (a >> 27)) * np.uint64(0x94d049bb133111eb)
                values = (a ^ (a >> 31)) < np.uint64(LIMIT)
                if any(x.on or x.off for x in bank):
                    for i, x in enumerate(bank):
                        if wire in x.on:
                            values[i] = True
                        elif wire in x.off:
                            values[i] = False
                fires &= values == bit
            counts += fires
        return counts

    def independent_counts(self, phase, n, probes=1):
        """Exact count-level projection for disjoint 64-single-wire words.

        Each row has independent wires: its bank and probe popcounts are iid
        Bin(64,.05). No approximation to the calibration maximum is made.
        """
        rng = np.random.default_rng(self.rng(phase).getrandbits(64))
        for start in range(0, n, 512):
            size = min(512, n-start)
            yield (rng.binomial(64, P, (size, BANK_SIZE)), rng.binomial(64, P, (size, probes)))
