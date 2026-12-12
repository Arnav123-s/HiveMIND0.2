"""K19 paired comparisons. Only an intact, qualified eight-seed panel can be judged."""

import math
import statistics

from ..k13.config import SEEDS
from ..k13.data import require
from ..k14.audit import LABELS, bits
from ..k14.stats import CELLS, OLD_CELLS

ARMS = ("N", "R", "F", "W", "T", "LA", "LB", "LC", "HA", "HB", "HC")
PANELS = set(CELLS) | {s + t for s in ("entry_", "early_") for t in "ABCD"}
SHARED = ("entry_A", "early_A", "AA", "entry_B")
FINAL = ("DA", "DB", "DC")
STRICT = {"vs_L_" + cell for cell in FINAL}
RETENTION = {
    **{"old_" + a: 0.005 for a in "NRF"},
    "old_W": 0.001,
    "anchor_N": 0.030,
    "anchor_F": 0.010,
    **{"vs_R_" + cell: -0.015 for cell in OLD_CELLS},
    **{"vs_L_" + cell: 0.0 for cell in FINAL},
    **{"vs_H_" + cell: 0.001 for cell in FINAL},
    **{"vs_W_" + cell: 0.0 for cell in FINAL},
}
PLASTICITY = {
    **{"current_" + t: -0.005 for t in "BCD"},
    **{"plasticity_" + t: -0.020 for t in "BCD"},
}
LINES = {**RETENTION, **PLASTICITY}
# scipy.stats.t.ppf(1 - .025 / 27, df=7). One frozen family, both tails.
CRITICAL = 4.852100589040425
COST_FIELDS = {"peak_bytes", "train_ns", "read_ns", "total_ns"}


def required_panels(arm):
    """Spend control forwards on the preregistered cells and prefix checks only."""
    if arm in ("N", "T"):
        return PANELS
    if arm in ("R", "F"):
        cells = OLD_CELLS if arm == "R" else FINAL
        return {*SHARED, "early_B", "BA", "BB", "entry_C", *cells}
    if arm == "W":
        return {*SHARED, *FINAL}
    require(arm in ARMS, "unknown arm")
    return {*SHARED, "D" + arm[1]}


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _measure(panels):
    """Reconstruct the frozen cohort before any method-specific DA outcome."""
    require(set(panels) == set(ARMS), "missing or unexpected trajectory")
    correct = {}
    for arm, probes in panels.items():
        expected = required_panels(arm)
        require(probes.keys() == expected, f"{arm} panel coverage")
        for cell, score in probes.items():
            require(
                type(score["n"]) is int and _finite(score["top1"]) and _finite(score["bpb"]),
                "invalid panel measurement",
            )
            correct[arm, cell] = bits(score)

    # Compare all shared A predictions, then the identical R/F period.
    # Target-specific workers probe only their own final book after A.
    for arms, cells in (
        (ARMS, SHARED),
        (("R", "F"), ("early_B", "BA", "BB", "entry_C")),
    ):
        for cell in cells:
            for key in ("correct_bits", "prediction_sha256", "bpb"):
                require(
                    len({panels[arm][cell][key] for arm in arms}) == 1,
                    f"paired prefix drift at {cell} {key}",
                )

    ids = ~correct["N", "entry_A"] & correct["N", "early_A"] & correct["N", "AA"]
    n = ids.bit_count()
    retained = {arm: ids & correct[arm, "DA"] for arm in ARMS if "DA" in panels[arm]}
    losses = ids & ~retained["F"]

    def gap(arm, cell):
        return panels["T"][cell]["top1"] - panels[arm][cell]["top1"]

    contrasts = {
        **{f"old_{a}": statistics.mean(gap(a, k) for k in FINAL) for a in "NRFW"},
        **{
            f"anchor_{a}": (retained["T"].bit_count() - retained[a].bit_count()) / n
            if n
            else None
            for a in "NF"
        },
        **{"vs_R_" + k: gap("R", k) for k in OLD_CELLS},
        **{f"vs_{a}_{k}": gap(a + k[-1], k) for a in "LH" for k in FINAL},
        **{"vs_W_" + k: gap("W", k) for k in FINAL},
        **{"current_" + t: gap("N", t + t) for t in "BCD"},
        **{
            "plasticity_" + t: panels["N"][t + t]["bpb"] - panels["T"][t + t]["bpb"]
            for t in "BCD"
        },
    }
    ordinary = panels["N"]
    return {
        "effects": contrasts,
        "acquired": n,
        "lost": n - retained["N"].bit_count(),
        "f_lost": losses.bit_count(),
        "gains": [ordinary["entry_" + t]["bpb"] - ordinary[t + t]["bpb"] for t in "BCD"],
        "recovered": {a: (losses & v).bit_count() for a, v in retained.items()},
        "broken": {a: (retained["F"] & ~v).bit_count() for a, v in retained.items()},
    }


def effects(panels):
    return _measure(panels)["effects"]


def summarize(seed, panels, costs):
    return {"seed": seed, "costs": costs, **_measure(panels)}


def _qualify(rows):
    require(isinstance(rows, (list, tuple)) and len(rows) == len(SEEDS), "incomplete pairs")
    for seed, row in zip(SEEDS, rows, strict=True):
        require(type(row["seed"]) is int and row["seed"] == seed, "seed order")
        n = row["acquired"]
        require(type(n) is int and 128 <= n <= LABELS, f"{seed} acquired")
        for field in ("lost", "f_lost"):
            lost = row[field]
            require(
                type(lost) is int and 32 <= lost <= n and 100 * lost >= 3 * n,
                f"{seed} {field} absolute or relative floor",
            )
        require(
            isinstance(row["gains"], (list, tuple))
            and len(row["gains"]) == 3
            and all(map(_finite, row["gains"])),
            f"{seed} gains",
        )
        require(
            row["effects"].keys() == LINES.keys()
            and all(
                _finite(v) and (key.startswith("plasticity_") or abs(v) <= 1)
                for key, v in row["effects"].items()
            ),
            f"{seed} incomplete or invalid contrasts",
        )
        require(row["costs"].keys() == set(ARMS), f"{seed} arm coverage")
        for arm, cost in row["costs"].items():
            require(
                cost.keys() == COST_FIELDS
                and all(type(v) is int and v > 0 for v in cost.values())
                and cost["total_ns"] > cost["train_ns"],
                f"{seed} {arm} invalid cost data",
            )
    for j, task in enumerate("BCD"):
        require(
            statistics.mean(r["gains"][j] for r in rows) >= 0.05,
            f"insufficient ordinary learning on {task}",
        )


def limits(rows):
    """Also available to time the reducer on a pilot fixture without a verdict."""
    require(len(rows) == len(SEEDS) and len(LINES) == 27, "paired family size")
    bounds = {}
    for name, floor in LINES.items():
        values = [row["effects"][name] for row in rows]
        require(all(map(_finite, values)), "missing or nonfinite contrast")
        mean = statistics.mean(values)
        se = statistics.stdev(values) / math.sqrt(len(values))
        width = CRITICAL * se
        require(math.isfinite(abs(mean) + width), "nonfinite limits")
        bounds[name] = {
            "mean": mean,
            "se": se,
            "lower": mean - width,
            "upper": mean + width,
            "floor": floor,
            "strict": name in STRICT,
        }
    return bounds


def _judge(bounds, floors, reasons):
    failed = [k for k in floors if bounds[k]["upper"] < floors[k]]
    if failed:
        reasons.extend(f"{k} upper below floor" for k in failed)
        return "KILL"
    uncertain = [
        k
        for k in floors
        if bounds[k]["lower"] < floors[k] or (k in STRICT and bounds[k]["lower"] == floors[k])
    ]
    if uncertain:
        reasons.extend(f"{k} lower misses floor" for k in uncertain)
        return "INCONCLUSIVE"
    return "PASS"


def _cost(rows):
    reasons = []
    for row in rows:
        peaks = row["costs"]
        t = peaks["T"]["peak_bytes"]
        if t >= 1_000_000_000 or t - peaks["N"]["peak_bytes"] > 50_000_000:
            reasons.append(f"{row['seed']} candidate peak")
    for key, num, den in (("train_ns", 5, 4), ("total_ns", 5, 4), ("read_ns", 6, 5)):
        t, n = (sum(r["costs"][a][key] for r in rows) for a in "TN")
        if t * den > n * num:
            reasons.append(f"candidate {key} exceeds {num}/{den} ordinary")
    return reasons


def decide(rows, *, valid=True):
    """Reject invalid evidence first. Keep each scientific verdict independent."""
    try:
        require(valid is True, "audit failed")
        _qualify(rows)
        bounds = limits(rows)
    except (ValueError, ArithmeticError, KeyError, AttributeError, TypeError) as exc:
        return {
            "retention": "INCONCLUSIVE",
            "plasticity": "INCONCLUSIVE",
            "cost": "INCONCLUSIVE",
            "overall": "INCONCLUSIVE",
            "bounds": {},
            "reasons": [str(exc)],
        }
    reasons = _cost(rows)
    cost = "KILL" if reasons else "PASS"
    retention = _judge(bounds, RETENTION, reasons)
    plasticity = _judge(bounds, PLASTICITY, reasons)
    results = {cost, retention, plasticity}
    overall = "PASS" if results == {"PASS"} else "INCONCLUSIVE"
    return {
        "retention": retention,
        "plasticity": plasticity,
        "cost": cost,
        "overall": "KILL" if "KILL" in results else overall,
        "bounds": bounds,
        "reasons": reasons,
    }
