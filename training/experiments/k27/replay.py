"""Bounded, training-only replay. The two policies differ only on admission."""
from array import array
from itertools import combinations
from random import Random

from . import ARMS, CAPACITY, REPLAY, WIDTH, fresh_count
from .fingerprint import fingerprint


def eviction(residents, arrival, rng):
    """Contest 16 distinct residents and one arrival. Slot CAPACITY rejects it."""
    indices = rng.sample(range(CAPACITY), 16) + [CAPACITY]
    values = [residents[i] for i in indices[:-1]] + [arrival]
    closest, ties = 65, []
    for i, j in combinations(range(17), 2):
        distance = (values[i] ^ values[j]).bit_count()
        if distance < closest:
            closest, ties = distance, []
        if distance == closest:
            ties.append((indices[i], indices[j]))
    return rng.choice(rng.choice(ties))


class Replay:
    """Uniform draws on a private stream, independent of admission and training."""

    def __init__(self, arm, seed, *, encoding="utf-8"):
        if arm not in ARMS:
            raise ValueError("unknown replay policy")
        self.arm = arm
        self.encoding = encoding
        self.draw = Random(seed + 2)
        self.admission = Random(seed + 3)
        self.seen = 0
        self.rows = []
        self.sketch = array("Q")

    def _admit(self, row):
        slot = self.seen
        if self.arm == "simhash":
            code = fingerprint(row[1:], encoding=self.encoding)  # exactly the fresh target bytes
            if slot >= CAPACITY:
                slot = eviction(self.sketch, code, self.admission)
            if slot < CAPACITY:
                self.sketch[slot:slot + 1] = array("Q", [code])
        elif slot >= CAPACITY:
            slot = self.admission.randrange(self.seen + 1)  # Algorithm R
        if slot < CAPACITY:
            self.rows[slot:slot + 1] = [row]
        self.seen += 1

    def session(self, raw, update):
        """Train on fresh windows then earlier draws. Admit only after all updates."""
        n = fresh_count(self.seen)
        if not isinstance(raw, bytes) or len(raw) != n * WIDTH + 1:
            raise ValueError("wrong fresh byte count")
        fresh = [raw[i:i+WIDTH+1] for i in range(0, n * WIDTH, WIDTH)]
        slots = self.draw.sample(range(len(self.rows)), REPLAY) if self.seen else []
        replayed = [self.rows[i] for i in slots]
        for row in fresh + replayed:
            update(row)
        for row in fresh:
            self._admit(row)
        return slots, replayed

    def state(self):
        return dict(arm=self.arm, encoding=self.encoding, seen=self.seen, rows=self.rows.copy(),
                    sketch=self.sketch.tobytes(), draw=self.draw.getstate(),
                    admission=self.admission.getstate())

    def restore(self, state, expected_seen):
        if (state["arm"] != self.arm or state["encoding"] != self.encoding
                or state["seen"] != expected_seen
                or len(state["rows"]) != min(expected_seen, CAPACITY)
                or any(len(row) != WIDTH + 1 for row in state["rows"])
                or len(state["sketch"]) != (8 * len(state["rows"]) if self.arm == "simhash" else 0)):
            raise ValueError("inconsistent replay snapshot")
        self.seen = expected_seen
        self.rows = state["rows"].copy()
        self.sketch = array("Q", state["sketch"])
        self.draw.setstate(state["draw"])
        self.admission.setstate(state["admission"])
