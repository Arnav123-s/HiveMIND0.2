"""K16 design fixtures. No training driver or scored entry point."""

import math
import statistics

from . import k14_contract as stream
from .k13.data import require
from .k14 import stats, timing

PAGE = stream.k.MASK_BYTES
DEPTH = 3
ARMS = "NRFSHU"
OLD = stats.OLD_CELLS
LINES = {
    **{"old_" + a: 0.005 for a in "NRFH"},
    "old_U": 0.001,
    "anchor_N": 0.030,
    "anchor_F": 0.010,
    "rescue_H": 0.050,
    **{"vs_R_" + cell: -0.015 for cell in OLD},
    **{"current_" + t: -0.005 for t in "BCD"},
    **{"plasticity_" + t: -0.020 for t in "BCD"},
}
UPPER_T = 4.594638202685227  # t7(1 - .025/20)
COUNTS = {
    "u64": 5888,
    "u68": 5376,
    "plain": 256,
    "h1": 32,
    "h2": 40,
    "h3": 40,
    "boundary": 112,
    "worker": 8,
}


def _check(pages):
    require(
        isinstance(pages, tuple)
        and len(pages) <= DEPTH
        and all(type(p) is bytes and len(p) == PAGE for p in pages),
        "history",
    )


def _xor(a, b):
    return (int.from_bytes(a, "little") ^ int.from_bytes(b, "little")).to_bytes(PAGE, "little")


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


def weights(model, pages, *, sham=False):
    """Transient read-only overrides at ONE tick, sharing current floating state."""
    from .k13 import engine

    tr, torch = model.bi, engine.torch
    out = []
    with torch.no_grad():
        live = model.switch_arrays()
        for age, frame in enumerate(frames(pages), 1):
            target, offset = [], 0
            for b in live:
                end = offset + b.size // 8
                target.append(engine.unpack(frame[offset:end], b.shape))
                offset = end
            require(offset == PAGE, "matrix layout")
            if sham:
                tag = 1_000_000 + 4 * tr.step_n + age
                target = engine.diagnostic_sham(live, target, model.seed, tag)
            out.append(
                {
                    key: tr._alpha(i)[:, None] * torch.from_numpy(b) + tr.beta[i][:, None]
                    for i, (key, b) in enumerate(zip(model.weight_keys, target, strict=True))
                }
            )
    return out


def mix(logps, x, *, fixed=False):
    """Log probabilities for all eight next bytes. x contains inputs only."""
    from .k13.engine import torch

    h = len(logps) - 1
    require(
        0 <= h <= DEPTH
        and x.ndim == 2
        and x.shape[1] == 8
        and all(p.shape == (*x.shape, 256) and torch.isfinite(p).all() for p in logps),
        "invalid experts",
    )
    if not h:
        return logps[0]
    joint = norm = None
    for i, lp in enumerate(logps):
        # Byte t is observable for predicting t+1. Byte t+1 is not.
        weight = lp.new_full((*x.shape, 1), -math.log(2 * (h if i else 1)))
        if not fixed:
            past = lp[:, :-1].gather(-1, x[:, 1:, None])
            weight[:, 1:] += past.cumsum(1)
        joint = lp + weight if i == 0 else torch.logaddexp(joint, lp + weight)
        norm = weight if i == 0 else torch.logaddexp(norm, weight)
    return joint - norm


def read(model, x, genuine, scrambled=None):
    """One causal microbatch. Omit scrambled to time S without the controls."""
    from .k13.engine import torch

    require(not model.model.training and 0 < len(x) <= 64, "eval batches only")
    with torch.no_grad():
        live = model.model(x).double().log_softmax(-1)

        def experts(views):
            return [live] + [
                torch.func.functional_call(model.model, w, (x,)).double().log_softmax(-1)
                for w in views
            ]

        true = experts(genuine)
        out = {"F": live, "S": mix(true, x)}
        if scrambled is not None:
            require(len(scrambled) == len(genuine), "sham depth")
            out["U"] = mix(true, x, fixed=True)
            del true
            out["H"] = mix(experts(scrambled), x)
        return out


def pair(probes):
    """Reduce audited K14-format panels for one seed, including shared probes."""
    from .k14 import audit

    require(set(probes) == set(ARMS), "readouts")
    keys = set(stats.CELLS) | {s + t for s in ("entry_", "early_") for t in "ABCD"}
    require(all(set(p) == keys for p in probes.values()), "panels")
    shared = ("entry_A", "early_A", "AA", "entry_B")
    for k in shared:
        for field in ("correct_bits", "prediction_sha256", "bpb"):
            require(len({p[k][field] for p in probes.values()}) == 1, "shared fork")
    m = {a: audit.metrics(p) for a, p in probes.items()}
    ids = {k: audit.bits(probes["F"][k]) for k in (*shared[:3], "DA")}
    acquired = ~ids["entry_A"] & ids["early_A"] & ids["AA"]
    losses = acquired & ~ids["DA"]
    common = {
        "acquired": acquired.bit_count(),
        "lost": m["N"]["cohorts"]["A"]["lost"],
        "f_lost": losses.bit_count(),
        "gains": m["N"]["gains"],
    }
    if not losses:
        return dict(common, effects={})

    def rescue(a):
        return (losses & audit.bits(probes[a]["DA"])).bit_count() / losses.bit_count()

    s = m["S"]
    effects = {
        **{"old_" + a: s["old_mean"] - m[a]["old_mean"] for a in "NRFHU"},
        **{"anchor_" + a: s["cohorts"]["A"]["Q"] - m[a]["cohorts"]["A"]["Q"] for a in "NF"},
        "rescue_H": rescue("S") - rescue("H"),
        **{"vs_R_" + k: s["p"][k] - m["R"]["p"][k] for k in OLD},
        **{"current_" + t: s["p"][t + t] - m["N"]["p"][t + t] for t in "BCD"},
        **{"plasticity_" + t: m["N"]["bpb"][t] - s["bpb"][t] for t in "BCD"},
    }
    return dict(common, effects=effects)


def _positive_int(n):
    return type(n) is int and n > 0


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def decide(rows, *, valid=True, verified_breach=False):
    """Return verdict and per-line (mean, lower, upper) for audited seed records."""
    unknown = ("INCONCLUSIVE", {})
    if verified_breach is True:
        return "KILL", {}
    if not isinstance(rows, (list, tuple)) or not all(isinstance(r, dict) for r in rows):
        return unknown
    for r in rows:
        s_peak, n_peak, a_peak = (r.get(k) for k in ("s_peak", "n_peak", "a_peak"))
        if any(_positive_int(p) and p >= 10**9 for p in (s_peak, a_peak)):
            return "KILL", {}
        if all(map(_positive_int, (s_peak, n_peak))) and s_peak - n_peak > 50_000_000:
            return "KILL", {}
    if [r.get("seed") for r in rows] != list(stream.SEEDS):
        return unknown
    for s, n, denom, num in (("s_ns", "n_ns", 5, 6), ("s_read", "n_read", 1, 5)):
        measured = all(_positive_int(r.get(k)) for r in rows for k in (s, n))
        if measured and denom * sum(r[s] for r in rows) > num * sum(r[n] for r in rows):
            return "KILL", {}
    if valid is not True:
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
    bounds = {}
    for name in LINES:
        values = [r["effects"][name] for r in rows]
        mu, se = statistics.mean(values), statistics.stdev(values) / math.sqrt(8)
        bounds[name] = (mu, mu - stats.LOWER_T * se, mu + UPPER_T * se)
    if any(bounds[k][2] < v for k, v in LINES.items()):
        return "KILL", bounds
    if all(bounds[k][1] >= v for k, v in LINES.items()):
        return "PASS", bounds
    return "INCONCLUSIVE", bounds


def panel_forwards():
    """One live forward per panel plus two restorations per archived endpoint."""
    return COUNTS["plain"] + sum((1 + 2 * h) * COUNTS[f"h{h}"] for h in range(1, DEPTH + 1))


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


def planning_estimate(projection, clock):
    """Use the K14-F return for a rough host correction, never to authorize a run."""
    actual = {"cpu": 3673.59, "wall": 2923.42}[clock]
    ref = projection[clock]
    c = ref["costs_s"]
    costs = {
        "u64": c["updates_64"],
        "u68": c["updates_68"],
        "plain": c["panels"],
        "boundary": c["closes"],
        "worker": c["workers"],
    }
    for h in range(1, DEPTH + 1):
        costs[f"h{h}"] = (1 + 2 * h) * 1.4 * c["panels"]
    return 120 + project(ref["incurred_s"], costs) * actual / ref["projected_s"]
