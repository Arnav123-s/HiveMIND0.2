"""Executable K14 design constants and testable primitives. No screen launcher."""

from contextlib import contextmanager
import io
import math
from pathlib import Path
import random
import statistics
import zipfile

from .k13 import config as k, data
from .k13.data import require

ARMS = "NRLFXH"
TASKS = ("austen-emma", "austen-persuasion", "bible-kjv", "edgeworth-parents")
OFFSETS = (10000, 20000, 70000, 80000)
STEPS = (400, 112, 112, 112)
TOTAL = sum(STEPS)
PANEL = 4096
JOB_BYTES = 9_000_000_000
BYTES = k.CAPACITY * k.WIDTH
SEEDS = k.SEEDS


def source(archive, index):
    """Preflight data fixture. Certify the archive before exposing any prefix."""
    data.verify_reference()
    data.verified_data(archive=archive)
    raw = Path(archive).read_bytes()
    require(data.sha(raw) == k.ARCHIVE_SHA and 0 <= index < len(TASKS), "source")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        stream = z.read(f"gutenberg/{TASKS[index]}.txt")[: k.STREAM_END]
    require(len(stream) == k.STREAM_END, "short document")
    return stream


def windows(stream, starts, *, held=False):
    lo, hi = (k.TRAIN_END, k.STREAM_END) if held else (0, k.TRAIN_END)
    out = bytearray()
    for j in starts:
        require(type(j) is int and lo <= j <= hi - k.WIDTH, "split crossing")
        window = stream[j : j + k.WIDTH]
        require(len(window) == k.WIDTH, "missing bytes")
        out.extend(window)
    return bytes(out)


def panel(stream):
    return windows(stream, (408005 + j * 58279 // PANEL for j in range(PANEL)), held=True)


class Replay:
    """R keeps every completed reservoir. F, X and H update one in place."""

    def __init__(self, seed, arm):
        require(arm in tuple(ARMS), "arm")
        self.arm = arm
        self.reservoirs = []
        self.insert = data.tape(seed, "insert")
        self.draw = data.tape(seed, "draw")
        self.mix = random.Random(seed + 60000)
        self.completed = 0

    def stage(self):
        if self.arm in "NL":
            return None
        buf = data.Reservoir(0)
        buf.insert_rng = self.insert
        return buf

    def close(self, buf, count):
        require(self.completed < 2**64 - 1, "task counter overflow")
        if self.arm in "NL":
            require(buf is None, "unexpected staging")
        else:
            require(buf is not None and not buf.frozen, "invalid staging")
            buf.freeze(count)
            if not self.reservoirs or self.arm == "R":
                self.reservoirs.append(buf.raw)
            else:
                old = self.reservoirs[0]
                for j in range(0, BYTES, k.WIDTH):
                    if self.mix.randrange(self.completed + 1) == 0:
                        old[j : j + 9] = buf.raw[j : j + 9]
        self.completed += 1

    def batch(self, ordinary):
        require(len(ordinary) == 64 * 9, "fresh batch")
        out = bytearray(ordinary)
        for buf in self.reservoirs:
            for _ in range(k.REPLAY_DRAW):
                j = self.draw.randrange(k.CAPACITY) * k.WIDTH
                out.extend(buf[j : j + 9])
        return bytes(out)


def mask(bits, evidence, previous, arm, rng):
    """Select one matrix. L accumulates, X rotates, H randomizes the same quotas."""
    import numpy as np

    b, e = np.asarray(bits), np.asarray(evidence)
    old = np.asarray(previous, dtype=bool)
    require(b.shape == e.shape == old.shape and arm in ("L", "X", "H"), "mask")
    require(
        np.all((b == 0) | (b == 1))
        and np.issubdtype(e.dtype, np.integer)
        and np.all((e >= -127) & (e <= 127)),
        "support",
    )
    score = ((2 * b.astype(np.int16) - 1) * e.astype(np.int16)).ravel()
    old = old.ravel()
    chosen = old.copy() if arm == "L" else np.zeros_like(old)

    def take(ids, n):
        if not n:
            return
        if arm == "H":
            chosen[rng.sample(ids.tolist(), n)] = True
            return
        values = score[ids]
        cutoff = np.partition(values, len(ids) - n)[len(ids) - n]
        higher = ids[values > cutoff]
        ties = ids[values == cutoff]
        need = n - len(higher)
        chosen[higher] = True
        chosen[ties if need == len(ties) else rng.sample(ties.tolist(), need)] = True

    for bit in (0, 1):
        group = b.ravel() == bit
        held, free = np.flatnonzero(group & old), np.flatnonzero(group & ~old)
        quota = (len(held) + len(free)) // 8
        keep = 0 if arm == "L" else min(len(held), quota // 2)
        take(held, keep)
        take(free, min(len(free), quota - keep))
    return chosen.reshape(b.shape)


def new_engine(seed):
    from .k13 import engine

    model = engine.Engine(seed)
    # In pinned BiVote, total is only read on update, never at initialization.
    model.bi.total = model.config["total_steps"] = TOTAL
    return model


def update(model, payload, policy=None):
    """K13 update with the K14 horizon and the two larger R widths."""
    from .k13 import engine

    x = engine.as_windows(payload)
    t = model.bi
    tick = t.step_n + 1
    require(len(x) in (64, 68, 72, 76) and tick <= t.total == TOTAL, "batch or clock")
    model.model.train()
    t.begin()
    logits = model.model(x[:, :-1])
    loss = engine.F.cross_entropy(logits.reshape(-1, 256), x[:, 1:].reshape(-1))
    require(bool(engine.torch.isfinite(loss)), "nonfinite loss")
    loss.backward()
    before = t.total_flip_count
    t.finish(model.model, done=tick / TOTAL, commit_policy=policy)
    require(t.step_n == t.t == tick, "clock drift")
    if policy is not None:
        s = policy.stats
        require(
            s["proposed"] - s["vetoed"] == s["committed"] == t.total_flip_count - before,
            "crossing count",
        )
    return float(loss.detach())


@contextmanager
def supervised_job():
    """Enter once in a dedicated K14 coordinator. Launch workers in fresh processes."""
    from .k13.resources import Budget, ProcessTreeJob

    # K13's meter reads its byte limit dynamically from the config module.
    previous = k.JOB_BYTES
    k.JOB_BYTES = JOB_BYTES
    try:
        with ProcessTreeJob(Budget(hard_seconds=3600, reserve_seconds=60)) as job:
            yield job
    finally:
        k.JOB_BYTES = previous


def projected(incurred, update_s, panel_s, worker_s, boundary_s):
    costs = (update_s, panel_s, worker_s, boundary_s)
    require(all(math.isfinite(x) and x > 0 for x in (incurred, *costs)), "timings")
    counts = (
        len(SEEDS) * (STEPS[0] + len(ARMS) * sum(STEPS[1:])),
        len(SEEDS) * (4 + len(ARMS) * 14),
        len(SEEDS) * (1 + len(ARMS)),
        len(SEEDS) * len(ARMS) * len(TASKS),
    )
    return incurred + 1.10 * math.fsum(n * x for n, x in zip(counts, costs))


def may_launch(cpu, wall, peak, *, passed, swap):
    return (
        passed is True and swap == 0 and 0 < peak < JOB_BYTES and 0 < cpu <= 3240 and 0 < wall <= 3240
    )


# In each arm p["DA"] is full-panel A accuracy after D. b["B"] is B bpb after B.
LINES = {
    "old": 0.005,
    "vs_controls": -0.005,
    "worst": -0.015,
    "anchor": 0.03,
    "plasticity": -0.02,
    "current": -0.005,
    "placement": 0.0025,
}


def effects(row, arm):
    require(arm in ("F", "X"), "candidate")
    old = {}
    for a in ARMS:
        p, b, q = row[a]
        for j, task in enumerate("ABCD"):
            require(0 <= b[task] < math.inf and 0 <= q <= 1, "invalid bpb or anchor")
            require(all(0 <= p[task + i] <= 1 for i in "ABCD"[: j + 1]), "invalid accuracy")
        old[a] = statistics.mean(p["D" + i] for i in "ABC")
    p, b, q = row[arm]
    pn, bn, qn = row["N"]
    d = {
        "old": old[arm] - old["N"],
        "vs_controls": old[arm] - max(old["R"], old["L"]),
        "worst": min(p[key] - row["R"][0][key] for key in ("BA", "CA", "CB", "DA", "DB", "DC")),
        "anchor": q - qn,
        "plasticity": min(bn[i] - b[i] for i in "BCD"),
        "current": min(p[i + i] - pn[i + i] for i in "BCD"),
    }
    if arm == "X":
        d["placement"] = old[arm] - max(old["F"], old["H"])
    return d


def limits(values):
    require(len(values) == 8 and all(map(math.isfinite, values)), "eight finite pairs")
    mean = statistics.mean(values)
    half = 2.3646242516 * statistics.stdev(values) / math.sqrt(8)
    return mean - half, mean + half


def decide(arm, pairs, *, valid, over_budget=False):
    """Input rows are (seed, effects, acquired A count, N losses, N gains B:C:D,
    candidate ns, N ns, candidate peak bytes, N peak bytes). Reject partial rows.
    over_budget is reserved for an independently verified candidate cost breach.
    """
    if over_budget:
        return "KILL"
    inc = "INCONCLUSIVE"
    if valid is not True or arm not in ("F", "X") or not isinstance(pairs, (list, tuple)):
        return inc
    if any(not isinstance(r, (list, tuple)) or len(r) != 9 for r in pairs):
        return inc
    if [r[0] for r in pairs] != list(SEEDS):
        return inc
    names = set(LINES) - ({"placement"} if arm == "F" else set())
    charged = baseline = 0
    for _, values, acq, lost, gains, ns, ref, peak, base in pairs:
        if (
            not isinstance(values, dict)
            or set(values) != names
            or not isinstance(gains, (list, tuple))
            or not all(type(x) in (int, float) for x in (*values.values(), *gains))
            or not all(map(math.isfinite, values.values()))
            or len(gains) != 3
            or not all(map(math.isfinite, gains))
            or type(acq) is not int
            or type(lost) is not int
            or not 0 <= lost <= acq <= PANEL
            or not all(type(i) is int and i > 0 for i in (ns, ref, peak, base))
        ):
            return inc
        charged += ns
        baseline += ref
    if 5 * charged > 6 * baseline or any(r[7] >= 10**9 or r[7] - r[8] > 50_000_000 for r in pairs):
        return "KILL"
    if any(r[2] < 128 or r[3] < 32 for r in pairs):
        return inc
    if any(statistics.mean(r[4][i] for r in pairs) < 0.05 for i in range(3)):
        return inc
    bounds = {m: limits([r[1][m] for r in pairs]) for m in names}
    if any(hi < LINES[m] for m, (_, hi) in bounds.items()):
        return "KILL"
    return "PASS" if all(lo >= LINES[m] for m, (lo, _) in bounds.items()) else inc
