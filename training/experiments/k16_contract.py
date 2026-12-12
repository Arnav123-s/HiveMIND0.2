"""Frozen K16 readouts, paired tests and resource gates."""

import math
import statistics

from . import k14_contract as stream
from .k13.data import require
from .k14 import stats, timing

PAGE = stream.k.MASK_BYTES
DEPTH = 3
TRAJECTORIES = "NRF"
ARMS = "NRFSHUL"
OLD = stats.OLD_CELLS
FINAL = ("DA", "DB", "DC")
STRICT = {"vs_L_" + cell for cell in FINAL}
RETENTION = {
    **{"old_" + a: 0.005 for a in "NRF"},
    "old_U": 0.001,
    "DA_H": 0.005,
    **{"vs_U_" + cell: 0.001 for cell in FINAL},
    **{"vs_L_" + cell: 0.0 for cell in FINAL},
    "anchor_N": 0.030,
    "anchor_F": 0.010,
    "rescue_H": 0.050,
    **{"vs_R_" + cell: -0.015 for cell in OLD},
}
LINES = {
    **RETENTION,
    **{"current_" + t: -0.005 for t in "BCD"},
    **{"plasticity_" + t: -0.020 for t in "BCD"},
    **{"tax_" + t: -0.100 for t in "BCD"},
}
UPPER_T = 4.9146334976266  # t7(1 - .025/29)
SHARED = ("entry_A", "early_A", "AA", "entry_B")
MATCHED = ("early_B", "BA", "BB", "entry_C")
COUNTS = {
    "u64": 5888,
    "u68": 5376,
    "plain": 256,
    "h1": 32,
    "h2": 40,
    "h3": 40,
    "close": 64,
    "merge": 24,
    "capture": 24,
    "workers": 40,
    "controls": 8,
    "audit": 8,
    "cross_seed": 1,
}


def _check(pages):
    require(
        isinstance(pages, tuple)
        and len(pages) <= DEPTH
        and all(type(p) is bytes and len(p) == PAGE for p in pages),
        "history",
    )


def _xor(a, b):
    return (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).to_bytes(
        PAGE, "little"
    )


def advance(pages, frame):
    """After the new task's entry probe, before its first update."""
    _check(pages)
    _check((frame,))
    if not pages:
        return (frame,)
    return (frame, _xor(frame, pages[0]), *pages[1 : DEPTH - 1])


def frames(pages):
    _check(pages)
    if not pages:
        return
    bits = pages[0]
    yield bits
    for delta in pages[1:]:
        bits = _xor(bits, delta)
        yield bits


def capture(model):
    from .k13 import engine

    raw = b"".join(engine.packed(a) for a in model.switch_arrays())
    _check((raw,))
    return raw


def unpack(model, frame):
    from .k13 import engine

    target, offset = [], 0
    for b in model.bi.state:
        end = offset + b.numel() // 8
        target.append(engine.unpack(frame[offset:end], tuple(b.shape)))
        offset = end
    require(offset == len(frame) == PAGE, "matrix layout")
    return target


def override(model, target):
    from .k13.engine import torch

    tr = model.bi
    with torch.no_grad():
        return {
            key: tr._alpha(i)[:, None] * torch.from_numpy(b) + tr.beta[i][:, None]
            for i, (key, b) in enumerate(zip(model.weight_keys, target, strict=True))
        }


def weights(model, pages):
    """Transient read-only overrides at one tick, sharing current floating state."""
    return [override(model, unpack(model, frame)) for frame in frames(pages)]


def sham(model, pages, age):
    """Only replace the target pattern. H keeps the genuine routing weights."""
    from .k13 import engine

    require(1 <= age <= len(pages), "sham age")
    live = model.switch_arrays()
    target = unpack(model, list(frames(pages))[age - 1])
    tag = 1_000_000 + 4 * model.bi.step_n + age
    fake = engine.diagnostic_sham(live, target, model.seed, tag)
    return override(model, fake), {
        "real_sha256": engine.installed_sha(target),
        "sham_sha256": engine.installed_sha(fake),
        "directions": [
            engine.directions(a, b) for a, b in zip(live, fake, strict=True)
        ],
    }


def posterior(logps, x, *, fixed=False):
    """Normalized log weights [window, position, live then newest to oldest]."""
    from .k13.engine import torch

    h = len(logps) - 1
    require(
        0 <= h <= DEPTH
        and x.ndim == 2
        and x.shape[1] == 8
        and all(p.shape == (*x.shape, 256) and p.dtype == torch.double for p in logps),
        "invalid experts",
    )
    logw = logps[0].new_zeros((*x.shape, h + 1))
    if h:
        logw[:, :, 1:] = -math.log(h)
        if not fixed:
            for j, lp in enumerate(logps):
                past = lp[:, :-1].gather(-1, x[:, 1:, None]).squeeze(-1)
                logw[:, 1:, j] += past.cumsum(1)
    return logw.log_softmax(-1)


def blend(logps, logw):
    """Sum probabilities in FP64 with a log-space fallback for underflow."""
    from .k13.engine import torch

    require(len(logps) == logw.shape[-1], "weight count")
    if len(logps) == 1:
        return logps[0]
    probs = logw.exp()
    result = logps[0].exp().mul_(probs[..., :1])
    for j, lp in enumerate(logps[1:], 1):
        result.addcmul_(lp.exp(), probs[..., j : j + 1])
    if result.min() < torch.finfo(result.dtype).tiny:
        result = logps[0] + logw[..., :1]
        for j, lp in enumerate(logps[1:], 1):
            result = torch.logaddexp(result, lp + logw[..., j : j + 1])
        return result
    return result.log_()


def mix(logps, x, *, fixed=False):
    from .k13.engine import torch

    result = blend(logps, posterior(logps, x, fixed=fixed))
    require(torch.isfinite(result).all(), "nonfinite mixture")
    return result


def controls(logps, x, age, sham_lp=None):
    """Evaluator only. Condition the original prior on excluding one view."""
    require(type(age) is int and 0 < age < len(logps), "target age")
    w = posterior(logps, x)
    keep = [j for j in range(len(logps)) if j != age]
    result = {
        "U": mix(logps, x, fixed=True),
        "L": blend([logps[j] for j in keep], w[..., keep].log_softmax(-1)),
    }
    if sham_lp is not None:
        changed = list(logps)
        changed[age] = sham_lp
        result["H"] = blend(changed, w)
    return result


def read(model, x, genuine):
    """Small-batch reference. The scorer alone handles labelled controls."""
    from .k13.engine import torch

    require(not model.model.training and 0 < len(x) <= 64, "eval batches only")
    with torch.no_grad():
        live = model.model(x).double().log_softmax(-1)
        true = [live] + [
            torch.func.functional_call(model.model, w, (x,)).double().log_softmax(-1)
            for w in genuine
        ]
        return {"F": live, "S": mix(true, x)}


def pair(probes):
    """Reduce one seed. U/L cover six old cells and H only the DA intervention."""
    from .k14 import audit

    require(set(probes) == set(ARMS), "readouts")
    keys = set(stats.CELLS) | {s + t for s in ("entry_", "early_") for t in "ABCD"}
    for arm, p in probes.items():
        expected = {"H": {"DA"}, "L": set(OLD), "U": set(OLD)}.get(arm, keys)
        require(set(p) == expected, "panels")
    for cells, arms, why in (
        (SHARED, "NRFS", "shared fork"),
        (MATCHED, "RF", "R != F"),
    ):
        for cell in cells:
            for field in ("correct_bits", "prediction_sha256", "bpb"):
                require(len({probes[a][cell][field] for a in arms}) == 1, why)
    m = {a: audit.metrics(probes[a]) for a in "NRFS"}
    for a in "HUL":
        for score in probes[a].values():
            audit.bits(score)
    ids = {k: audit.bits(probes["F"][k]) for k in SHARED[:3]}
    acquired = ~ids["entry_A"] & ids["early_A"] & ids["AA"]
    da = {a: audit.bits(p["DA"]) for a, p in probes.items()}
    losses = acquired & ~da["F"]
    common = {
        "acquired": acquired.bit_count(),
        "lost": m["N"]["cohorts"]["A"]["lost"],
        "f_lost": losses.bit_count(),
        "gains": m["N"]["gains"],
        "recovered": {a: (losses & b).bit_count() for a, b in da.items()},
        "broken": {a: (acquired & da["F"] & ~b).bit_count() for a, b in da.items()},
    }
    if not losses:
        return dict(common, effects={})

    s, f, n = m["S"], m["F"], m["N"]

    def gap(a, cell):
        return s["p"][cell] - probes[a][cell]["top1"]

    effects = {
        **{"old_" + a: s["old_mean"] - m[a]["old_mean"] for a in "NRF"},
        "old_U": statistics.mean(gap("U", cell) for cell in FINAL),
        "DA_H": gap("H", "DA"),
        **{f"vs_{a}_{cell}": gap(a, cell) for cell in FINAL for a in "UL"},
        **{
            "anchor_" + a: s["cohorts"]["A"]["Q"] - m[a]["cohorts"]["A"]["Q"]
            for a in "NF"
        },
        "rescue_H": (common["recovered"]["S"] - common["recovered"]["H"])
        / common["f_lost"],
        **{"vs_R_" + k: gap("R", k) for k in OLD},
        **{"current_" + t: gap("N", t + t) for t in "BCD"},
        **{"plasticity_" + t: n["bpb"][t] - f["bpb"][t] for t in "BCD"},
        **{"tax_" + t: f["bpb"][t] - s["bpb"][t] for t in "BCD"},
    }
    return dict(common, effects=effects)


def _positive_int(n):
    return type(n) is int and n > 0


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def verdict(bounds, floors):
    """L must be beaten strictly. Upper bounds follow the strict-below kill rule."""
    if any(bounds[k][2] < v for k, v in floors.items()):
        return "KILL"
    if all(
        bounds[k][1] > v if k in STRICT else bounds[k][1] >= v
        for k, v in floors.items()
    ):
        return "PASS"
    return "INCONCLUSIVE"


def decide(rows, *, valid=True, verified_breach=False):
    """Only an independently verified resource breach can override invalidity."""
    unknown = ("INCONCLUSIVE", {})
    if verified_breach is True:
        return "KILL", {}
    if valid is not True or not isinstance(rows, (list, tuple)):
        return unknown
    if not all(isinstance(r, dict) for r in rows):
        return unknown
    if [r.get("seed") for r in rows] != list(stream.SEEDS):
        return unknown
    for r in rows:
        if not (
            all(
                _positive_int(r.get(k))
                for k in (
                    "s_peak",
                    "n_peak",
                    "a_peak",
                    "s_ns",
                    "n_ns",
                    "s_read",
                    "n_read",
                    "acquired",
                    "lost",
                    "f_lost",
                )
            )
            and 128 <= r["acquired"] <= 32768
            and 100 * r["f_lost"] >= 3 * r["acquired"]
            and all(32 <= r[k] <= r["acquired"] for k in ("lost", "f_lost"))
            and isinstance(r.get("gains"), (tuple, list))
            and len(r["gains"]) == 3
            and all(map(_finite, r["gains"]))
            and isinstance(r.get("effects"), dict)
            and r["effects"].keys() == LINES.keys()
            and all(map(_finite, r["effects"].values()))
        ):
            return unknown
    if any(statistics.mean(r["gains"][i] for r in rows) < 0.05 for i in range(3)):
        return unknown
    if any(stats.cost_breaches(r["s_peak"], r["n_peak"], r["a_peak"]) for r in rows):
        return "KILL", {}
    for s, n, denom, num in (("s_ns", "n_ns", 5, 6), ("s_read", "n_read", 1, 5)):
        if denom * sum(r[s] for r in rows) > num * sum(r[n] for r in rows):
            return "KILL", {}
    bounds = {}
    for name in LINES:
        values = [r["effects"][name] for r in rows]
        mu, se = statistics.mean(values), statistics.stdev(values) / math.sqrt(8)
        bounds[name] = (mu, mu - stats.LOWER_T * se, mu + UPPER_T * se)
    return verdict(bounds, LINES), bounds


def panel_forwards():
    """One genuine pass per view plus a single DA sham per seed."""
    return (
        COUNTS["plain"]
        + sum((1 + h) * COUNTS[f"h{h}"] for h in range(1, DEPTH + 1))
        + len(stream.SEEDS)
    )


def may_launch(cpu, wall, peak, *, passed, swap):
    """Projections already include setup and pilot. Reserve a minute for shutdown."""
    if not all(_finite(v) and v > 0 for v in (cpu, wall)):
        return False
    return timing.may_launch(cpu + 60, wall + 60, peak, passed=passed, swap=swap)


def project(incurred, costs):
    require(
        costs.keys() == COUNTS.keys()
        and all(_finite(v) and v > 0 for v in (incurred, *costs.values())),
        "timing",
    )
    return incurred + 1.10 * math.fsum(costs[k] * n for k, n in COUNTS.items())
