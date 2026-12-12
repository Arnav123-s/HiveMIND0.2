"""Distil each training window into eight next-byte decisions at task close."""

from .. import k14_contract as c
from ..k13 import config as k
from ..k13.data import require


def capture(model, raw):
    """Read the installed causal model, retaining one byte per prediction."""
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
                # Row-major, then left to right. Argmax breaks ties at the lowest ID.
                trace.extend(logits.argmax(-1).byte().numpy().tobytes())
    finally:
        model.model.train(previous)
    require(len(trace) == len(rows) * k.CONTEXT, "trace length")
    return bytes(trace)


def update(model, payload, trace):
    """K14 post-A optimizer step with mass 1 fresh, 2 hard replay, 2 trace."""
    from ..k13 import engine

    torch = engine.torch
    trainer = model.bi
    tick = trainer.step_n + 1
    require(
        trainer.t == trainer.step_n and c.STEPS[0] < tick <= trainer.total == c.TOTAL,
        "post-A clock",
    )
    require(
        isinstance(payload, (bytes, bytearray))
        and len(payload) == (k.BATCH + k.REPLAY_DRAW) * k.WIDTH,
        "weighted batch",
    )
    require(
        isinstance(trace, (bytes, bytearray)) and len(trace) == k.REPLAY_DRAW * k.CONTEXT,
        "replay trace",
    )
    lrs = [g["lr"] for g in trainer.opt.param_groups]
    require(tuple(lrs) == c.ADAM_LRS, "AdamW rate drift")
    rows = engine.as_windows(payload)
    teacher = torch.frombuffer(bytearray(trace), dtype=torch.uint8).long()
    teacher = teacher.reshape(k.REPLAY_DRAW, k.CONTEXT, 1)

    trainer.eta0 = trainer.eta_min = c.POST_A_ETA
    model.model.train()
    trainer.begin()
    logits = model.model(rows[:, :-1])
    require(logits.shape == (len(rows), k.CONTEXT, k.VOCAB), "all-position logits")
    logp = logits.log_softmax(-1)
    hard = logp.gather(-1, rows[:, 1:, None])
    remembered = logp[k.BATCH :].gather(-1, teacher)
    mass = (k.BATCH + 4 * k.REPLAY_DRAW) * k.CONTEXT
    loss = -(hard[: k.BATCH].sum() + 2 * hard[k.BATCH :].sum() + 2 * remembered.sum()) / mass
    require(bool(torch.isfinite(loss)), "nonfinite loss")
    loss.backward()

    before = trainer.total_flip_count
    trainer.finish(model.model, done=tick / c.TOTAL)
    require(trainer.step_n == trainer.t == tick, "clock drift")
    committed = trainer.total_flip_count - before
    return {
        "step": tick,
        "loss": float(loss.detach()),
        "flips_total": trainer.total_flip_count,
        "proposed": committed,
        "vetoed": 0,
        "committed": committed,
        "eta": c.eta_at(tick),
        "lrs": lrs,
    }
