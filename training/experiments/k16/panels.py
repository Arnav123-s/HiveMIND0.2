"""Stream genuine views first. A later worker computes controls from the spool."""

import hashlib
import math
from contextlib import ExitStack
from time import perf_counter_ns

from .. import k16_contract as k
from ..k13 import config, engine
from ..k13.data import require, sha

torch = engine.torch


class _Score:
    """K14's window-major prediction IDs and FP64 bpb, from log probabilities."""

    def __init__(self):
        self.pred = bytearray()
        self.correct = []
        self.nll = 0.0

    def add(self, lp, target):
        require(
            lp.shape == (*target.shape, config.VOCAB) and torch.isfinite(lp).all(),
            "invalid panel probabilities",
        )
        pred = lp.argmax(-1)
        self.pred.extend(pred.flatten().tolist())
        self.correct.extend((pred == target).flatten().tolist())
        self.nll -= float(lp.gather(-1, target[..., None]).sum())

    def finish(self):
        n = len(self.correct)
        require(n and math.isfinite(self.nll), "invalid panel")
        return {
            "n": n,
            "correct_bits": engine.packed(self.correct).hex(),
            "top1": sum(self.correct) / n,
            "bpb": self.nll / (n * math.log(2)),
            "prediction_sha256": sha(self.pred),
        }


def _override(model, view, x):
    return torch.func.functional_call(model.model, view, (x,)).double().log_softmax(-1)


def _bytes(tensor):
    raw = tensor.contiguous().numpy().astype("<f8", copy=False)
    return memoryview(raw).cast("B")


@torch.no_grad()
def evaluate(model, payload, pages=(), *, spool=None, posterior_path=None):
    """Charge the same serving path for N and S, including the final score.

    Only diagnostic work pauses the clock. No control forward or control
    weights exist in this process. The spool holds one batch at a time in RAM.
    """
    with ExitStack() as stack:
        tape = stack.enter_context(spool.open("wb")) if spool is not None else None
        trace = (
            stack.enter_context(posterior_path.open("wb"))
            if posterior_path is not None
            else None
        )
        digest = hashlib.sha256()
        live = _Score() if pages else None
        excluded = 0
        start = perf_counter_ns()
        previous = model.model.training
        model.model.eval()
        try:
            served = _Score()
            views = k.weights(model, pages) if pages else []
            for batch in engine.as_windows(payload).split(config.BATCH):
                x, y = batch[:, :-1], batch[:, 1:]
                logps = [model.model(x).double().log_softmax(-1)]
                logps.extend(_override(model, view, x) for view in views)
                weights = k.posterior(logps, x) if views else None
                served.add(k.blend(logps, weights) if views else logps[0], y)

                pause = perf_counter_ns()
                if live is not None:
                    live.add(logps[0], y)
                if tape is not None:
                    for lp in logps:
                        tape.write(_bytes(lp))
                    del lp
                if trace is not None:
                    raw = _bytes(
                        weights.exp() if views else logps[0].new_ones((*x.shape, 1))
                    )
                    trace.write(raw)
                    digest.update(raw)
                    del raw
                excluded += perf_counter_ns() - pause
                del logps, weights
            score = served.finish()
            del views
        finally:
            model.model.train(previous)
        read_ns = perf_counter_ns() - start - excluded
        return {
            "live": live.finish() if live is not None else score,
            "served": score,
            "read_ns": read_ns,
            "posterior_sha256": digest.hexdigest() if trace is not None else None,
        }


@torch.no_grad()
def reduce_controls(payload, spool, depth, age, *, model=None, pages=None):
    """The evaluator alone knows which view to omit. Only DA needs a model."""
    require(1 <= age <= depth <= k.DEPTH, "omitted view")
    require((model is None) == (pages is None), "incomplete sham")
    live, served = _Score(), _Score()
    scores = {a: _Score() for a in ("UL" if model is None else "ULH")}
    digest = hashlib.sha256()
    sham = None
    with spool.open("rb") as tape, ExitStack() as stack:
        if model is not None:
            require(age == depth == len(pages) == 3, "DA sham only")
            stack.callback(model.model.train, model.model.training)
            model.model.eval()
            override, sham = k.sham(model, pages, age)
        for batch in engine.as_windows(payload).split(config.BATCH):
            x, y = batch[:, :-1], batch[:, 1:]
            shape = (depth + 1, *x.shape, config.VOCAB)
            raw = engine.np.fromfile(tape, dtype="<f8", count=math.prod(shape))
            require(raw.size == math.prod(shape), "short view spool")
            logps = list(torch.from_numpy(raw.reshape(shape)).unbind())
            weights = k.posterior(logps, x)
            digest.update(_bytes(weights.exp()))
            live.add(logps[0], y)
            served.add(k.blend(logps, weights), y)
            sham_lp = _override(model, override, x) if model is not None else None
            out = k.controls(logps, x, age, sham_lp=sham_lp)
            for name, score in scores.items():
                score.add(out[name], y)
            del raw, logps, out, sham_lp
        require(not tape.read(1), "extra view spool data")
    return {
        "scores": {name: score.finish() for name, score in scores.items()},
        "sham": sham,
        "live": live.finish(),
        "served": served.finish(),
        "posterior_sha256": digest.hexdigest(),
    }
