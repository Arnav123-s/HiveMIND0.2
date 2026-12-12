"""One fixed history of raw rows and their causal decisions. No inference index."""

import random

from .. import k14_contract as c
from ..k13.data import require

SLOTS = c.k.CAPACITY
DEPTH = c.k.CONTEXT
TRACE_BYTES = SLOTS * DEPTH


def hard(rows):
    require(len(rows) % c.k.WIDTH == 0, "partial row")
    return b"".join(rows[i + 1 : i + c.k.WIDTH] for i in range(0, len(rows), c.k.WIDTH))


def decisions(table, slot):
    return table[slot * DEPTH : (slot + 1) * DEPTH]


def shuffled(slots, eligible):
    """Rotate selected occurrences halfway in slot order, even with repeated draws."""
    order = sorted(eligible, key=slots.__getitem__)
    if not order:
        return {}
    half = len(order) // 2
    donors = dict(zip(order, order[half:] + order[:half], strict=True))
    require(all(slots[i] != slots[j] for i, j in donors.items()), "unmatched sham")
    return donors


class TraceReplay(c.Replay):
    """K14-F draws and rows. Only diagnostic workers reconstruct provenance."""

    def __init__(self, seed, control=None):
        super().__init__(seed, "F")
        require(
            control is None or control in ("LA", "LB", "LC", "HA", "HB", "HC"),
            "unknown control",
        )
        self.control = control
        self.origins = bytearray(SLOTS) if control else None
        self.table = None

    def prepare(self, steps):
        require(self.completed and len(self.table) == TRACE_BYTES, "missing decisions")
        self.position = 0
        if not self.control:
            return
        # Anticipate only the control's own replay tape. No future training
        # samples, model outputs, evaluation inputs or labels enter this plan.
        draws = random.Random(0)
        draws.setstate(self.draw.getstate())
        self.slots = [draws.randrange(SLOTS) for _ in range(steps * c.k.REPLAY_DRAW)]
        self.target = ord(self.control[1]) - ord("A")
        eligible = [i for i, j in enumerate(self.slots) if self.origins[j] == self.target]
        self.donors = shuffled(self.slots, eligible) if self.control[0] == "H" else {}

    def sample(self, fresh):
        self._check_history()
        require(len(fresh) == c.k.BATCH * c.k.WIDTH, "fresh batch")
        batch, labels = bytearray(fresh), bytearray()
        for _ in range(c.k.REPLAY_DRAW):
            j = self.draw.randrange(SLOTS)
            start = j * c.k.WIDTH
            raw = self.reservoirs[0][start : start + c.k.WIDTH]
            batch.extend(raw)
            label = decisions(self.table, j)
            if self.control:
                require(j == self.slots[self.position], "draw drift")
                if self.origins[j] == self.target:
                    if self.control[0] == "L":
                        label = raw[1:]
                    else:
                        label = decisions(self.table, self.slots[self.donors[self.position]])
            labels.extend(label)
            self.position += 1
        return bytes(batch), bytes(labels)

    def close_with_trace(self, buf, count, trace):
        """Replay the exact F merge coins for labels. No second decision on writes."""
        require(len(trace) == TRACE_BYTES and len(self.table) == TRACE_BYTES, "trace width")
        coins = random.Random(0)
        coins.setstate(self.mix.getstate())
        super().close(buf, count)
        for j in range(SLOTS):
            if coins.randrange(self.completed) == 0:
                self.table[j * DEPTH : (j + 1) * DEPTH] = decisions(trace, j)
                if self.control:
                    self.origins[j] = self.completed - 1
        require(coins.getstate() == self.mix.getstate(), "trace merge drift")
