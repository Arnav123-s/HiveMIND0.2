"""Read-only tests for a slow path that acts like a fixed unigram shift."""

import math
from collections import defaultdict

import torch
import torch.nn.functional as F


def _center(x):
    # The softmax is invariant to a per-token constant across classes.
    return x - x.mean(-1, keepdim=True)


def _residual_ms(zero, effect, offset):
    """Lower bound on MSE vs a scaled fast readout plus a scaled group bias.

    After subtracting the fixed tied-head LayerNorm offset and centering over
    classes, the null is z[t] = a[t] * zero[t] + c[t] * bias[group]. For each
    disjoint adjacent pair within a group, project both effects away from the
    span of the two baseline vectors. Under the null what remains has rank
    at most one. The smaller squared singular value is the best rank-one
    approximation error, even allowing a *different* bias for every pair.
    """
    base = _center(zero.double() - offset).reshape(-1, 2, zero.size(-1))
    q = torch.linalg.qr(base.transpose(1, 2), mode="reduced").Q
    d = effect.double().reshape_as(base)
    residual = d - (d @ q) @ q.transpose(1, 2)
    gram = residual @ residual.transpose(1, 2)
    error = torch.linalg.eigvalsh(gram)[:, 0].clamp_min(0)
    return error.reshape(len(zero), -1).mean(1) / (2 * zero.size(-1))


@torch.inference_mode()
def diagnose(model, panel):
    """RMS over receiving groups only. BPB costs include all targets.

    delta measures across-group variation within rows. effect measures the
    within-group variation of real minus zeroed logits. swap metrics measure
    changes when a preceding row supplies the same-index slow output. The
    first row stays intact, with no wrap or future donors. constant freezes
    each row's first completed slow output for all receiving groups.
    """
    s = model.stride
    if panel.ndim != 2 or len(panel) < 2 or len(panel) % 2 or (panel.size(1) - 1) % s:
        raise ValueError("expected pairs of full rows with complete groups")
    stats = defaultdict(list)
    nll = defaultdict(float)
    previous = None
    offset = F.linear(model.lnf.bias, model.tok.weight).double()

    def measure(name, diff):
        stats[name].extend(diff.flatten(1).square().mean(1).tolist())

    for rows in panel.split(2):
        h, delta, rope = model.components(rows[:, :-1])
        y = rows[:, 1:].reshape(-1)

        def score(name, update):
            logits = model.inject(h, update, rope)
            nll[name] += F.cross_entropy(logits.flatten(0, 1), y, reduction="sum").item()
            return logits[:, s:]

        donor = delta[:1] if previous is None else previous
        swapped = torch.cat((donor, delta[:1]))
        previous = delta[-1:].clone()
        real = score("real", delta)
        zero = score("zero", torch.zeros_like(delta))
        score("constant", delta[:, :1].expand_as(delta))
        swap = score("swap", swapped)

        measure("delta", delta - delta.mean(1, keepdim=True))
        measure("swap_delta", delta - swapped)
        measure("swap_effect", _center(real - swap))
        effect = _center(real - zero)
        groups = effect.unflatten(1, (-1, s))
        measure("effect", groups - groups.mean(2, keepdim=True))
        stats["residual"].extend(_residual_ms(zero, effect, offset).tolist())

    out = {k + "_rms": math.sqrt(sum(v) / len(v)) for k, v in stats.items()}
    for k in ("delta", "residual"):
        out[k + "_min_row_rms"] = math.sqrt(min(stats[k]))
    denom = len(panel) * (panel.size(1) - 1) * math.log(2)
    out["bpb"] = nll["real"] / denom
    for k in ("zero", "constant", "swap"):
        out[k + "_cost"] = (nll[k] - nll["real"]) / denom
    if not all(math.isfinite(v) for v in out.values()):
        raise ValueError("nonfinite slow-path diagnostic")
    return out
