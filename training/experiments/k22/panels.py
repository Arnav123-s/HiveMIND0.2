"""Same charged inference path for N, F and T. All interventions run offline."""

import hashlib
import math
from time import perf_counter_ns

from ..k13.data import require
from ..k13.engine import as_windows, np, torch
from ..k16.panels import _Score


@torch.no_grad()
def evaluate(model, payload, memory=None, spool=None):
    """Time the served prediction, including fitting and scoring. No diagnostics."""
    trace = hashlib.sha256()
    excluded = 0
    start = perf_counter_ns()
    previous = model.model.training
    model.model.eval()
    try:
        score = _Score()
        drift = memory.fit() if memory is not None else None
        for batch in as_windows(payload).split(64):
            x = batch[:, :-1]
            live = model.model(x)
            output = live if memory is None else memory.predict(x, live, drift)
            score.add(output.double().log_softmax(-1), batch[:, 1:])

            pause = perf_counter_ns()
            raw = live.contiguous().numpy().astype("<f4", copy=False)
            trace.update(raw)
            if spool is not None:
                spool.write(raw)
            excluded += perf_counter_ns() - pause
        served = score.finish()
    finally:
        model.model.train(previous)
    return dict(
        read_ns=perf_counter_ns() - start - excluded,
        live_sha256=trace.hexdigest(),
        score=served,
    )


def rotate(live, delta):
    """Within each live-rank quartet, move the next change to this rank."""
    order = live.argsort(dim=-1, descending=True, stable=True)
    donor = order.unflatten(-1, (64, 4)).roll(-1, -1).flatten(-2)
    return torch.empty_like(delta).scatter_(-1, order, delta.gather(-1, donor))


@torch.no_grad()
def controls(payload, path, memory, omission):
    """Only this offline reader can see a counterfactual memory."""
    scores = {a: _Score() for a in "NTLH"}
    digests = {a: hashlib.sha256() for a in ("live", "delta", "sham")}
    full, leave = memory.fit(), omission.fit()
    with path.open("rb") as tape:
        for batch in as_windows(payload).split(64):
            x, y = batch[:, :-1], batch[:, 1:]
            shape = (*x.shape, 256)
            raw = np.fromfile(tape, dtype="<f4", count=math.prod(shape))
            require(raw.size == math.prod(shape), "truncated live logit spool")
            digests["live"].update(raw)
            live = torch.from_numpy(raw.reshape(shape)).double()
            t = memory.predict(x, live, full)
            l = omission.predict(x, live, leave)
            delta = t - l
            sham = rotate(live, delta)
            for key, changes in (("delta", delta), ("sham", sham)):
                digests[key].update(changes.contiguous().numpy())
            for name, logits in zip("NTLH", (live, t, l, l + sham), strict=True):
                scores[name].add(logits.log_softmax(-1), y)
        require(not tape.read(1), "extra live logit data")
    hashes = {name: h.hexdigest() for name, h in digests.items()}
    require(hashes["delta"] != hashes["sham"], "degenerate sham")
    return dict(
        hashes=hashes,
        scores={a: score.finish() for a, score in scores.items()},
        full=memory.digest(),
        omission=omission.digest(),
        mass=omission.mass.tolist(),
    )
