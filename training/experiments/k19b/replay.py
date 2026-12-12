"""Capture just the slots that will be drawn before their next replacement."""

import random

from .. import k14_contract as c
from ..k13 import data
from ..k13.data import require
from . import distill

TASKS = "ABCD"
DIAGNOSTIC_SEED = 1901
DIAGNOSTIC_ARMS = ("W", "W2", "T")
TRACED = ("T", "L", "H")


class Plan:
    """Look ahead on independent slot tapes only. No text, model or panel access."""

    def __init__(self, seed, books):
        require(books in (2, 4), "book count")
        self.needed = {t: set() for t in TASKS[:books-1]}
        self.draws = {}
        self.a_in_d = []
        origin = ["A"] * c.k.CAPACITY
        draw, mix = data.tape(seed, "draw"), random.Random(seed + 60000)
        for i in range(1, books):
            task = TASKS[i]
            slots = [draw.randrange(c.k.CAPACITY) for _ in range(c.STEPS[i] * c.k.REPLAY_DRAW)]
            self.draws[task] = slots
            for pos, slot in enumerate(slots):
                self.needed[origin[slot]].add(slot)
                if task == "D" and origin[slot] == "A":
                    self.a_in_d.append(pos)
            if i < books - 1:
                for slot in range(len(origin)):
                    if mix.randrange(i + 1) == 0:
                        origin[slot] = task

    def donors(self, task, role):
        slots = self.draws[task].copy()
        omit = [False] * len(slots)
        if role in ("L", "H"):
            require(task == "D" and self.a_in_d, "missing intervention")
            order = sorted(self.a_in_d, key=slots.__getitem__)
            half = len(order) // 2
            for dst, src in zip(order, order[half:] + order[:half], strict=True):
                if role == "L":
                    omit[dst] = True
                else:
                    slots[dst] = self.draws[task][src]
                    require(slots[dst] != self.draws[task][dst], "self sham")
        return slots, omit


class Teachers:
    def __init__(self, plan, table=None):
        self.plan = plan
        size = c.k.CAPACITY * distill.ROW_BYTES
        self.table = bytearray(size) if table is None else bytearray(table)
        require(len(self.table) == size, "teacher table size")

    def install(self, model, task, staged):
        require(len(staged) == c.BYTES and task in self.plan.needed, "unexpected capture")
        slots = sorted(self.plan.needed[task])
        raw = b"".join(staged[j*9:j*9+9] for j in slots)
        trace = distill.capture(model, raw)
        width = distill.ROW_BYTES
        for i, slot in enumerate(slots):
            self.table[slot*width:(slot+1)*width] = trace[i*width:(i+1)*width]
        return raw, trace

    def prepare(self, task, role):
        self.donors, self.omit = self.plan.donors(task, role)

    def labels(self, step, role):
        width = distill.ROW_BYTES
        span = slice(step * c.k.REPLAY_DRAW, (step + 1) * c.k.REPLAY_DRAW)
        trace = b"".join(self.table[j*width:(j+1)*width] for j in self.donors[span])
        return trace, self.omit[span] if role == "L" else None
