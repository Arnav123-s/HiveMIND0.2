"""Bounded causal teacher and replay losses matched at the student logits."""

from .. import k14_contract as stream
from ..k13 import config as k
from ..k13.data import require

K = 4
TEMPERATURE = 2.0
ROW_BYTES = k.CONTEXT * 2 * K
SMOOTHING = 0.1


def validate(trace, rows):
    """Check the wire format without loading Torch in the audit process."""
    require(
        isinstance(trace, (bytes, bytearray)) and rows > 0 and len(trace) == rows * ROW_BYTES,
        "trace size",
    )
    for j in range(0, len(trace), 2 * K):
        require(len(set(trace[j : j + K])) == K, "duplicate byte ID")
        masses = trace[j + K : j + 2 * K]
        require(
            sum(masses) == 255 and masses[0] >= masses[1] >= masses[2] >= masses[3] > 0,
            "invalid top-four probabilities",
        )


def _encode(logits):
    """Prefer lower byte IDs on ties, including ties across the cutoff."""
    from ..k13.engine import torch

    values, ids = logits.topk(K + 1, dim=-1)
    if bool((values[..., 1:] == values[..., :-1]).any()):
        values, ids = logits.sort(dim=-1, descending=True, stable=True)
    ids = ids[..., :K]
    q = (values[..., :K].double() / TEMPERATURE).softmax(-1)
    # Reserve one count per ID. Apportion the remaining 251 by largest
    # remainder, resolving equal remainders by the original rank.
    quota = q * (255 - K)
    base = quota.floor()
    rank = (quota - base).argsort(dim=-1, descending=True, stable=True).argsort(-1)
    extra = rank < (255 - K - base.sum(-1, keepdim=True))
    masses = 1 + base + extra
    return torch.cat((ids.byte(), masses.byte()), dim=-1).numpy().tobytes()


def capture(model, raw):
    """Store four byte IDs then four counts at each causal position."""
    from ..k13 import engine

    require(isinstance(raw, (bytes, bytearray)) and raw, "empty or invalid staging")
    rows = engine.as_windows(raw)
    previous = model.model.training
    trace = bytearray()
    model.model.eval()
    try:
        with engine.torch.no_grad():
            for batch in rows.split(k.BATCH):
                logits = model.model(batch[:, :-1])
                require(logits.shape == (len(batch), k.CONTEXT, k.VOCAB), "trace shape")
                require(bool(engine.torch.isfinite(logits).all()), "nonfinite teacher")
                trace.extend(_encode(logits))
    finally:
        model.model.train(previous)
    validate(trace, len(rows))
    return bytes(trace)


def _targets(role, trace, mask):
    from ..k13.engine import torch

    if role == "L":
        require(
            isinstance(mask, (list, tuple))
            and len(mask) == k.REPLAY_DRAW
            and all(type(x) is bool for x in mask),
            "invalid omission mask",
        )
    else:
        require(mask is None, "unexpected omission mask")
    if role in ("W", "W2", "S"):
        require(trace is None, "unexpected teacher")
        return None
    require(role in ("T", "H", "L"), "unknown weighted arm")
    validate(trace, k.REPLAY_DRAW)
    packed = torch.frombuffer(bytearray(trace), dtype=torch.uint8).view(-1, 2 * K)
    return packed[:, :K].long(), packed[:, K:].float() / 255


def _matched(old, labels, hard, teacher, mask):
    """Rotate, but preserve the per-position L2 norm of, each W2 logit gradient."""
    from ..k13.engine import F, torch

    one_hot = F.one_hot(labels, k.VOCAB).to(old.dtype)
    baseline = old.detach().softmax(-1) - one_hot
    if teacher is None:  # generic label smoothing
        loss = F.cross_entropy(old, labels, reduction="none", label_smoothing=SMOOTHING)
        gradient = baseline + SMOOTHING * (one_hot - 1 / k.VOCAB)
    else:
        ids, q = teacher
        logp = (old.gather(-1, ids) / TEMPERATURE).log_softmax(-1)
        loss = hard + TEMPERATURE**2 * F.kl_div(logp, q, reduction="none").sum(-1)
        # d(T² KL)/dz = T(p-q) on the teacher support, zero elsewhere.
        gradient = baseline.scatter_add(-1, ids, TEMPERATURE * (logp.detach().exp() - q))
    # A stop-gradient scalar. Fall back to plain replay on exact cancellation
    # or when the leave-one-out intervention removes a row's teacher.
    size = gradient.norm(dim=-1)
    omit = size == 0
    if mask is not None:
        omit |= torch.tensor(mask).repeat_interleave(k.CONTEXT)
    scale = baseline.norm(dim=-1) / size.masked_fill(omit, 1)
    return torch.where(omit, hard, loss * scale)


def _loss(logits, labels, role, teacher, mask):
    from ..k13.engine import F

    fresh = F.cross_entropy(
        logits[: k.BATCH].reshape(-1, k.VOCAB), labels[: k.BATCH].reshape(-1), reduction="sum"
    )
    old = logits[k.BATCH :].reshape(-1, k.VOCAB)
    y = labels[k.BATCH :].reshape(-1)
    replay = F.cross_entropy(old, y, reduction="none")
    if role not in ("W", "W2"):
        replay = _matched(old, y, replay, teacher, mask)
    weight = 4 if role == "W" else 2
    return (fresh + weight * replay.sum()) / ((k.BATCH + weight * k.REPLAY_DRAW) * k.CONTEXT)


def update(model, payload, role, trace=None, mask=None):
    """One post-A tick, all switches writable, one backward pass."""
    from ..k13 import engine

    trainer = model.bi
    tick = trainer.step_n + 1
    require(
        trainer.t == trainer.step_n and stream.STEPS[0] < tick <= trainer.total == stream.TOTAL,
        "post-A clock",
    )
    require(
        isinstance(payload, (bytes, bytearray))
        and len(payload) == (k.BATCH + k.REPLAY_DRAW) * k.WIDTH,
        "weighted batch",
    )
    teacher = _targets(role, trace, mask)
    lrs = [g["lr"] for g in trainer.opt.param_groups]
    require(tuple(lrs) == stream.ADAM_LRS, "AdamW rate drift")
    rows = engine.as_windows(payload)
    trainer.eta0 = trainer.eta_min = stream.POST_A_ETA
    model.model.train()
    trainer.begin()
    logits = model.model(rows[:, :-1])
    require(logits.shape == (len(rows), k.CONTEXT, k.VOCAB), "all-position logits")
    loss = _loss(logits, rows[:, 1:], role, teacher, mask)
    require(bool(engine.torch.isfinite(loss)), "nonfinite loss")
    loss.backward()
    before = trainer.total_flip_count
    trainer.finish(model.model, done=tick / stream.TOTAL)
    require(trainer.step_n == trainer.t == tick, "clock drift")
    committed = trainer.total_flip_count - before
    return {
        "step": tick,
        "loss": float(loss.detach()),
        "flips_total": trainer.total_flip_count,
        "proposed": committed,
        "vetoed": 0,
        "committed": committed,
        "eta": stream.eta_at(tick),
        "lrs": lrs,
    }
