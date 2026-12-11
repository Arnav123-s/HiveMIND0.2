"""K14-F paired screen. The unit of inference is one complete seed."""

import math
import statistics

from ..k13.config import CONTEXT, SEEDS
from ..k13.data import require

TASKS = "ABCD"
OLD_CELLS = ("BA", "CA", "CB", "DA", "DB", "DC")
CELLS = OLD_CELLS + ("AA", "BB", "CC", "DD")
LINES = {
    "old_vs_N": 0.005,
    "old_vs_R": -0.005,
    "old_vs_L": -0.005,
    "anchor": 0.030,
    **{"old_vs_R_" + cell: -0.015 for cell in OLD_CELLS},
    **{"plasticity_" + task: -0.020 for task in "BCD"},
    **{"current_" + task: -0.005 for task in "BCD"},
}

# Student t quantiles with 7 df, frozen to avoid a runtime SciPy dependency.
# PASS requires all lower bounds. KILL can follow from any one upper bound,
# so apply Bonferroni only to the upper tail across all 16 comparisons.
LOWER_T = 2.3646242516  # ppf(1 - .025, 7)
UPPER_T = 4.408365321180253  # ppf(1 - .025 / 16, 7)


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def effects(row):
    """Map N/R/L/F -> (ten accuracies, four exit bpb, A cohort Q) to contrasts."""
    require(set(row) == set("NRLF"), "missing or unexpected arm")
    old = {}
    for arm, (p, b, q) in row.items():
        require(
            set(p) == set(CELLS)
            and all(_finite(v) and 0 <= v <= 1 for v in p.values()),
            "missing or invalid accuracy",
        )
        require(
            set(b) == set(TASKS) and all(_finite(v) and v >= 0 for v in b.values()),
            "missing or invalid bpb",
        )
        require(q is None or (_finite(q) and 0 <= q <= 1), "invalid anchor")
        old[arm] = statistics.mean(p["D" + i] for i in "ABC")
    pf, bf, qf = row["F"]
    pn, bn, qn = row["N"]
    pr = row["R"][0]
    return {
        **{"old_vs_" + arm: old["F"] - old[arm] for arm in "NRL"},
        "anchor": qf - qn if qf is not None and qn is not None else None,
        **{"old_vs_R_" + cell: pf[cell] - pr[cell] for cell in OLD_CELLS},
        **{"plasticity_" + i: bn[i] - bf[i] for i in "BCD"},
        **{"current_" + i: pf[i + i] - pn[i + i] for i in "BCD"},
    }


def limits(values):
    require(
        len(values) == len(SEEDS) and all(map(_finite, values)), "eight finite pairs"
    )
    mean, sd = statistics.mean(values), statistics.stdev(values)
    se = sd / math.sqrt(len(SEEDS))
    return {
        "mean": mean,
        "sample_sd": sd,
        "lower": mean - LOWER_T * se,
        "upper": mean + UPPER_T * se,
    }


def _positive_int(value):
    return type(value) is int and value > 0


def cost_breaches(f_peak, n_peak, a_peak):
    """Compare arm-local peaks directly. Shared A only enters the absolute cap."""
    require(
        all(map(_positive_int, (f_peak, n_peak, a_peak))), "invalid peak measurement"
    )
    reasons = []
    if a_peak >= 1_000_000_000 or f_peak >= 1_000_000_000:
        reasons.append("F or shared A peak reached 1 GB")
    if f_peak - n_peak > 50_000_000:
        reasons.append("F child peak exceeded N child peak by more than 50 MB")
    return reasons


def decide(pairs, *, valid=True, over_budget=False):
    """Reduce paired evidence. A verified resource breach survives interruption.

    Each pair records charged B-D f_ns and n_ns, arm-specific f_peak and
    n_peak, shared a_peak, seed, effects, acquired A, N losses and N bpb gains.
    """
    bounds, reasons = {}, []
    report = {
        "verdict": "INCONCLUSIVE",
        "reasons": reasons,
        "bounds": bounds,
        "lower_t": LOWER_T,
        "upper_t": UPPER_T,
    }
    if over_budget is True:
        reasons.append("verified F resource breach")
        report["verdict"] = "KILL"
        return report
    rows = pairs if isinstance(pairs, (list, tuple)) else []
    rows = [r if isinstance(r, dict) else {} for r in rows]
    complete = [r.get("seed") for r in rows] == list(SEEDS)
    peaks_ok = True
    for r in rows:
        peaks = [r.get(k) for k in ("f_peak", "n_peak", "a_peak")]
        if all(map(_positive_int, peaks)):
            reasons.extend(
                f"seed {r.get('seed')} {reason}" for reason in cost_breaches(*peaks)
            )
        else:
            peaks_ok = False
    times_ok = complete and all(
        _positive_int(r.get(k)) for r in rows for k in ("f_ns", "n_ns")
    )
    if times_ok:
        f, n = (sum(r[k] for r in rows) for k in ("f_ns", "n_ns"))
        report.update(f_ns=f, n_ns=n, charged_ratio=f / n)
        if 5 * f > 6 * n:
            reasons.append("summed charged F time exceeded 1.20 times N")
    if reasons:
        report["verdict"] = "KILL"
    if valid is not True or not (complete and times_ok and peaks_ok):
        reasons.append(
            "invalid control, incomplete seed sequence or missing resource data"
        )
        return report

    for r in rows:
        acquired, lost, gains = r.get("acquired"), r.get("lost"), r.get("gains")
        if not (
            type(acquired) is type(lost) is int
            and 0 <= lost <= acquired <= 4096 * CONTEXT
            and isinstance(gains, (tuple, list))
            and len(gains) == 3
            and all(map(_finite, gains))
            and isinstance(r.get("effects"), dict)
            and r["effects"].keys() == LINES.keys()
        ):
            reasons.append(
                f"seed {r['seed']} invalid qualification data or missing contrasts"
            )
            return report
        if acquired < 128 or lost < 32:
            reasons.append(f"seed {r['seed']} insufficient A acquisitions or N losses")
    for j, task in enumerate("BCD"):
        if statistics.mean(r["gains"][j] for r in rows) < 0.05:
            reasons.append(f"N mean bpb reduction below 0.05 on {task}")

    for name, floor in LINES.items():
        values = [r["effects"][name] for r in rows]
        if not all(map(_finite, values)):
            reasons.append(f"unavailable or nonfinite effect for {name}")
            continue
        bounds[name] = {"floor": floor, **limits(values)}
    if reasons:
        return report
    failed = [name for name, b in bounds.items() if b["upper"] < b["floor"]]
    uncertain = [name for name, b in bounds.items() if b["lower"] < b["floor"]]
    if failed:
        report["verdict"] = "KILL"
        reasons.extend(f"{name} upper bound below floor" for name in failed)
    elif uncertain:
        reasons.extend(f"{name} lower bound below floor" for name in uncertain)
    else:
        report["verdict"] = "PASS"
        reasons.append("all lower bounds met their floors")
    return report
