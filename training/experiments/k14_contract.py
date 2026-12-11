"""K14-F paired stream, replay, static locks and CPU training primitives."""

import io
import math
import random
import zipfile
from contextlib import contextmanager
from pathlib import Path

from .k13 import config as k
from .k13 import data
from .k13.data import require

ARMS = "NRLF"
TASKS = ("austen-emma", "melville-moby_dick", "bible-kjv", "edgeworth-parents")
OFFSETS = (10000, 20000, 70000, 80000)
STEPS = (400, 112, 112, 112)
TOTAL = sum(STEPS)
PANEL = 4096
TIME_LIMITS = {"cpu": 5400, "wall": 4200}
JOB_BYTES = 9_000_000_000
BYTES = k.CAPACITY * k.WIDTH
SEEDS = k.SEEDS
ADAM_LRS = (1e-3, 3e-4)
POST_A_ETA = 12.0 + (1.5 - 12.0) * (STEPS[0] / TOTAL)


def source(archive, index):
    """Certify the K11 reference, archive and every shard before exposing a prefix."""
    data.verify_reference()
    data.verified_data(archive=archive)
    raw = Path(archive).read_bytes()
    require(data.sha(raw) == k.ARCHIVE_SHA and 0 <= index < len(TASKS), "source")
    require(
        len({name.split("-")[0] for name in TASKS}) == 4, "distinct authors required"
    )
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        document = z.read(f"gutenberg/{TASKS[index]}.txt")
    document.decode("utf-8", errors="strict")
    require(len(document) >= k.STREAM_END, "short document")
    return document[: k.STREAM_END]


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
    return windows(
        stream, (408005 + j * 58279 // PANEL for j in range(PANEL)), held=True
    )


class Replay:
    """Stage fresh rows only. R grows one bank per task, F merges in place."""

    def __init__(self, seed, arm):
        require(arm in tuple(ARMS), "arm")
        self.arm = arm
        self.reservoirs = []
        self.insert = data.tape(seed, "insert")
        self.draw = data.tape(seed, "draw")
        self.mix = random.Random(seed + 60000)
        self.completed = 0
        self._staging = None

    def _check_history(self):
        banks = (
            self.completed
            if self.arm == "R"
            else int(self.arm == "F" and self.completed > 0)
        )
        require(
            len(self.reservoirs) == banks
            and all(len(b) == BYTES for b in self.reservoirs),
            "replay capacity",
        )

    def stage(self):
        self._check_history()
        if self.arm in "NL":
            return None
        require(self._staging is None, "duplicate staging")
        self._staging = data.Reservoir(0)
        self._staging.insert_rng = self.insert
        return self._staging

    def close(self, buf, count):
        self._check_history()
        require(self.completed < 2**64 - 1, "task counter overflow")
        require(buf is self._staging, "unexpected staging")
        if self.arm in "RF":
            require(
                buf is not None and not buf.frozen and len(buf.raw) == BYTES,
                "invalid staging",
            )
            buf.freeze(count)
            if not self.reservoirs or self.arm == "R":
                self.reservoirs.append(buf.raw)
            else:
                old = self.reservoirs[0]
                for j in range(0, BYTES, k.WIDTH):
                    if self.mix.randrange(self.completed + 1) == 0:
                        old[j : j + k.WIDTH] = buf.raw[j : j + k.WIDTH]
            self._staging = None
        self.completed += 1
        self._check_history()

    def batch(self, ordinary):
        """Draw four rows total, uniformly over the completed slots with replacement."""
        require(len(ordinary) == k.BATCH * k.WIDTH, "fresh batch")
        self._check_history()
        if not self.reservoirs:
            return ordinary
        out = bytearray(ordinary)
        for _ in range(k.REPLAY_DRAW):
            slot = self.draw.randrange(len(self.reservoirs) * k.CAPACITY)
            bank, row = divmod(slot, k.CAPACITY)
            j = row * k.WIDTH
            out.extend(self.reservoirs[bank][j : j + k.WIDTH])
        require(len(out) == (k.BATCH + 4) * k.WIDTH, "replay dose")
        return bytes(out)


def mask(bits, evidence, previous, arm, rng, *, groups=None):
    """L keeps every incumbent and takes one new top eighth per bit group."""
    import numpy as np

    b, e = np.asarray(bits), np.asarray(evidence)
    old = np.asarray(previous, dtype=bool)
    require(b.shape == e.shape == old.shape and arm == "L", "mask")
    require(
        np.all((b == 0) | (b == 1))
        and np.issubdtype(e.dtype, np.integer)
        and np.all((e >= -127) & (e <= 127)),
        "support",
    )
    score = ((2 * b.astype(np.int16) - 1) * e.astype(np.int16)).ravel()
    old = old.ravel()
    chosen = old.copy()
    for bit in (0, 1):
        group = b.ravel() == bit
        free = np.flatnonzero(group & ~old)
        size = int(group.sum())
        held = size - len(free)
        n = min(len(free), size // 8)
        cutoff, ties, need = None, (), 0
        if n:
            values = score[free]
            cutoff = int(np.partition(values, len(free) - n)[len(free) - n])
            higher = free[values > cutoff]
            ties = free[values == cutoff]
            need = n - len(higher)
            chosen[higher] = True
            chosen[ties if need == len(ties) else rng.sample(ties.tolist(), need)] = (
                True
            )
        if groups is not None:
            groups.append(
                {
                    "bit": bit,
                    "eligible": size,
                    "incumbents": held,
                    "free": len(free),
                    "added": n,
                    "locked": held + n,
                    "threshold": cutoff,
                    "threshold_candidates": len(ties),
                    "tied_locked": need if len(ties) > 1 else 0,
                    "randomized_locked": need if need < len(ties) else 0,
                }
            )
    return chosen.reshape(b.shape)


def new_engine(seed):
    from .k13 import engine

    model = engine.Engine(seed)
    # In pinned BiVote, total is only read on update, never at initialization.
    model.bi.total = model.config["total_steps"] = TOTAL
    return model


def eta_at(tick):
    """Preserve K1's linear A schedule, then hold its A400 base vote rate."""
    require(1 <= tick <= TOTAL, "invalid tick")
    return 12.0 + (1.5 - 12.0) * (tick / TOTAL) if tick <= STEPS[0] else POST_A_ETA


def update(model, payload, policy=None):
    """One optimizer tick on the mean CE across every causal label of every row."""
    from .k13 import engine

    x = engine.as_windows(payload)
    t = model.bi
    tick = t.step_n + 1
    require(len(x) in (64, 68) and tick <= t.total == TOTAL, "batch or clock")
    lrs = [g["lr"] for g in t.opt.param_groups]
    require(tuple(lrs) == ADAM_LRS, "AdamW rate drift")
    # finish() interpolates between these endpoints internally using step_n/total.
    # Re-derive both from the tick on every restore. Keep the per-layer governor.
    t.eta0, t.eta_min = (12.0, 1.5) if tick <= STEPS[0] else (POST_A_ETA, POST_A_ETA)
    model.model.train()
    t.begin()
    logits = model.model(x[:, :-1])
    require(logits.shape == (len(x), k.CONTEXT, k.VOCAB), "all-position logits")
    loss = engine.F.cross_entropy(logits.reshape(-1, k.VOCAB), x[:, 1:].reshape(-1))
    require(bool(engine.torch.isfinite(loss)), "nonfinite loss")
    loss.backward()
    before = t.total_flip_count
    t.finish(model.model, done=tick / TOTAL, commit_policy=policy)
    require(t.step_n == t.t == tick, "clock drift")
    committed = t.total_flip_count - before
    stats = (
        policy.stats
        if policy is not None
        else {
            "proposed": committed,
            "vetoed": 0,
            "committed": committed,
        }
    )
    require(
        stats["proposed"] - stats["vetoed"] == stats["committed"] == committed,
        "crossing count",
    )
    return {
        "step": tick,
        "loss": float(loss.detach()),
        "flips_total": t.total_flip_count,
        "proposed": stats["proposed"],
        "vetoed": stats["vetoed"],
        "committed": committed,
        "eta": eta_at(tick),
        "lrs": lrs,
    }


def evaluate(model, payload):
    """Occurrence order is window-major, then causal position 0 through 7."""
    from .k13 import engine

    x = engine.as_windows(payload)
    require(len(x) > 0, "empty panel")
    previous = model.model.training
    model.model.eval()
    preds, correct, nll = bytearray(), [], 0.0
    try:
        with engine.torch.no_grad():
            for batch in x.split(k.BATCH):
                logits = model.model(batch[:, :-1])
                require(
                    logits.shape == (len(batch), k.CONTEXT, k.VOCAB),
                    "causal panel shape",
                )
                pred, ok, subtotal = engine._score_logits(
                    logits.reshape(-1, k.VOCAB), batch[:, 1:].reshape(-1)
                )
                preds.extend(pred.tolist())
                correct.extend(ok.tolist())
                nll += subtotal
    finally:
        model.model.train(previous)
    n = len(x) * k.CONTEXT
    require(len(correct) == n and math.isfinite(nll), "invalid panel")
    return {
        "n": n,
        "correct_bits": engine.packed(correct).hex(),
        "top1": sum(correct) / n,
        "bpb": nll / (n * math.log(2)),
        "prediction_sha256": data.sha(preds),
    }


@contextmanager
def supervised_job(*, job_class=None):
    """Enter once in a dedicated coordinator before launching supervised workers."""
    from .k13.resources import Budget, ProcessTreeJob

    class TimingBudget(Budget):
        # K13 shares one deadline. Keep its CPU backstop and cap wall independently.
        def remaining(self, live_child_seconds=0.0):
            return min(
                super().remaining(live_child_seconds),
                TIME_LIMITS["wall"] - self.wall_seconds(),
            )

    # K13's meter reads its byte limit dynamically from the config module.
    previous = k.JOB_BYTES
    k.JOB_BYTES = JOB_BYTES
    try:
        with (job_class or ProcessTreeJob)(
            TimingBudget(hard_seconds=TIME_LIMITS["cpu"] + 60, reserve_seconds=60)
        ) as job:
            yield job
    finally:
        k.JOB_BYTES = previous
