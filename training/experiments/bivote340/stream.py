"""Deterministic raw-byte tumbler over immutable prepared JSONL shards.

Shards contain one JSON string (document) per line. All preprocessing happens
before the run; a manifest pins each file digest and every holdout.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from collections import Counter

import numpy as np

DOMAINS = ("language", "code", "math", "science", "crypto")
TARGET = (42, 22, 15, 14, 7)
BASE = (5, 2, 1, 1, 0)
# Integer hundredths of one slot: exact arithmetic, sum = 300.
RESIDUAL = tuple(12 * p - 100 * b for p, b in zip(TARGET, BASE))
CRYPTO = ("arxiv", "rfc", "applied")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def counts(rng):
    """Random permutation + systematic points U,U+1,U+2, in hundredths."""
    order = list(range(5))
    rng.shuffle(order)
    u = rng.randrange(100)
    points = [u, u + 100, u + 200]
    result = list(BASE)
    start = 0
    for i in order:
        end = start + RESIDUAL[i]
        result[i] += sum(start <= p < end for p in points)
        start = end
    assert sum(result) == 12
    return result


class Shards:
    """Four logical concurrent shards, randomly selected for each pack.
    A pass visits each shard once. State includes all byte offsets and pending
    bytes, including each pass's packing offset. No background nondeterminism.
    """
    def __init__(self, paths, ctx, seed, state=None, active_count=4):
        self.paths = list(paths)
        if len(paths) < 4:
            raise ValueError("each shard pool needs at least four shards")
        self.ctx = ctx
        self.active_count=active_count
        self.rng = random.Random(seed)
        self.order = []
        self.next_index = 0
        self.active = []
        self.passes = 0
        if state is None:
            self._pass()
        else:
            self.rng.setstate(state["rng"])
            self.order = state["order"][:]
            self.next_index = state["next_index"]
            self.active = [dict(x) for x in state["active"]]
            self.passes = state["passes"]

    def _pass(self):
        self.order = list(range(len(self.paths)))
        self.rng.shuffle(self.order)
        self.next_index = 0
        self.passes += 1
        self.active = []
        while self.next_index < min(self.active_count, len(self.paths)):
            self._add()

    def _add(self):
        self.active.append(dict(shard=self.order[self.next_index], pos=0,
                                pending=b"", skip=self.rng.randrange(self.ctx) if self.passes > 1 else 0))
        self.next_index += 1

    def state(self):
        return dict(rng=self.rng.getstate(), order=self.order[:], next_index=self.next_index,
                    active=[dict(x) for x in self.active], passes=self.passes)

    def draw(self):
        # A spare context byte serves as predecessor; retain final byte for next pack.
        while True:
            i = self.rng.randrange(len(self.active))
            a = self.active[i]
            with open(self.paths[a["shard"]], "rb") as f:
                f.seek(a["pos"])
                while len(a["pending"]) < self.ctx + 1 + a["skip"]:
                    line = f.readline()
                    if not line:
                        break
                    a["pending"] += json.loads(line).encode("utf-8") + b"\n"
                a["pos"] = f.tell()
            if len(a["pending"]) >= self.ctx + 1 + a["skip"]:
                start = a["skip"]
                buf = a["pending"][start:start + self.ctx + 1]
                a["pending"] = a["pending"][start + self.ctx:]
                a["skip"] = 0
                return buf
            self.active.pop(i)
            if self.next_index < len(self.order):
                self._add()
            if not self.active:
                self._pass()


class Tumbler:
    def __init__(self, manifest, ctx, seed=0, capacity=1024, state=None):
        self.manifest = Path(manifest)
        self.meta = json.loads(self.manifest.read_text())
        self.fingerprint = sha256(self.manifest)
        self.ctx, self.capacity = ctx, capacity
        self.rng = random.Random(seed)
        self.count = Counter()
        self.extra = Counter()
        self.crypto_draws = Counter()
        self.pools = {}
        self.reservoir = {}
        paths = self.meta["train"]
        if state:
            if (state["fingerprint"], state["ctx"], state["capacity"]) != (self.fingerprint, ctx, capacity):
                raise ValueError("stream mismatch on reload")
            self.rng.setstate(state["rng"])
            self.count.update(state["count"])
            self.extra.update(state["extra"])
            self.crypto_draws.update(state["crypto_draws"])
        for i, key in enumerate((*DOMAINS[:-1], *CRYPTO)):
            self.pools[key] = Shards([self.manifest.parent / x["path"] for x in paths[key]],
                                     ctx, seed + 101 + i, state["pools"][key] if state else None,
                                     active_count={"arxiv":2,"rfc":1,"applied":1}.get(key,4))
        for key in DOMAINS:
            self.reservoir[key] = list(state["reservoir"][key]) if state else [
                self._fill(key) for _ in range(capacity)]

    def _fill(self, key):
        src = self.rng.choices(CRYPTO, weights=(60,25,15))[0] if key == "crypto" else key
        return src, self.pools[src].draw()

    def state(self):
        return dict(fingerprint=self.fingerprint, ctx=self.ctx, capacity=self.capacity,
                    rng=self.rng.getstate(), count=dict(self.count), extra=dict(self.extra),
                    crypto_draws=dict(self.crypto_draws),
                    pools={k:v.state() for k,v in self.pools.items()},
                    reservoir={k:list(v) for k,v in self.reservoir.items()})

    def next(self):
        n = counts(self.rng)
        batch = []
        for key, total, base in zip(DOMAINS, n, BASE):
            self.count[key] += total
            self.extra[key] += total - base
            for _ in range(total):
                slot = self.rng.randrange(self.capacity)
                src, b = self.reservoir[key][slot]
                self.reservoir[key][slot] = self._fill(key)
                if key == "crypto":
                    self.crypto_draws[src] += 1
                batch.append((key, b))
        self.rng.shuffle(batch)
        return np.stack([np.frombuffer(b, dtype=np.uint8) for _,b in batch]), [k for k,_ in batch]

    def verify_files(self):
        for group in (self.meta["train"], self.meta["held"]):
            for files in group.values():
                for f in files:
                    if sha256(self.manifest.parent / f["path"]) != f["sha256"]:
                        raise RuntimeError("dataset digest mismatch: " + f["path"])
