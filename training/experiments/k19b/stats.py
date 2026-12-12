"""K19b paired decisions. A complete seed is one replicate."""

import math
import statistics
from fractions import Fraction

from ..k13.data import require
from ..k14.audit import LABELS, bits

SEEDS = tuple(range(101, 1213, 101))
ARMS = ("N", "R", "F", "W", "W2", "S", "T", "L", "H")
SHARED = ("entry_A", "early_A", "AA", "entry_B")
FINAL = ("DA", "DB", "DC")
EXITS = ("BB", "CC", "DD")
PANELS = {*SHARED, *EXITS, *FINAL, "early_B", "BA", "entry_C", "entry_D"}
CONTROLS = ("N", "R", "F", "W", "W2", "S")
RETENTION = {
    **{"old_" + a: 0.005 for a in ("N", "R", "F")},
    **{"old_" + a: 0.001 for a in ("W", "W2", "S")},
    "anchor_N": 0.030,
    "anchor_F": 0.010,
    "anchor_W": 0.001,
    "anchor_W2": 0.001,
}
PLASTICITY = {"worst_current": -0.005, "worst_bpb": -0.020}
LINES = {**RETENTION, **PLASTICITY}
# Student t with 11 df. All lower limits must clear, any upper can kill.
LOWER_T = 2.200985160091639   # ppf(1 - .025, 11)
UPPER_T = 3.6004467144133496  # ppf(1 - .025/12, 11)
COST_FIELDS = {"peak_bytes", "train_ns", "read_ns", "total_ns"}
INVALID = (ValueError, ArithmeticError, KeyError, AttributeError, TypeError)


def required_panels(arm):
    require(arm in ARMS, "unknown arm")
    # Keep only panels feeding a bound, validity, prefix parity or a
    # prespecified diagnostic. Serving is timed on the same DA-DD cells.
    if arm == "N":
        return {*SHARED, *FINAL, *EXITS, "entry_C", "entry_D"}
    if arm in ("R", "F"):
        return {*SHARED, "early_B", "BA", "BB", "entry_C", *FINAL}
    if arm in ("L", "H"):
        return {*SHARED, "DA"}
    return {*SHARED, *FINAL, *EXITS}


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _measure(panels):
    require(set(panels) == set(ARMS), "missing or unexpected trajectory")
    correct = {}
    for arm, probes in panels.items():
        require(probes.keys() == required_panels(arm), f"{arm} panel coverage")
        for cell, score in probes.items():
            require(
                type(score["n"]) is int and _finite(score["top1"]) and _finite(score["bpb"]),
                "invalid panel measurement",
            )
            correct[arm, cell] = bits(score)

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

    # Freeze A acquisition before opening any continuation arm's DA outcome.
    ids = ~correct["N", "entry_A"] & correct["N", "early_A"] & correct["N", "AA"]
    n = ids.bit_count()
    retained = {a: ids & correct[a, "DA"] for a in ARMS}
    losses = ids & ~retained["F"]

    def gap(a, cell):
        return panels["T"][cell]["top1"] - panels[a][cell]["top1"]

    # Keep the disaggregated comparisons visible, outside the decision family.
    accuracy = {a: {k: gap(a, k) for k in FINAL if k in panels[a]} for a in ARMS if a != "T"}
    current = {}
    for arm in ("N", "W", "W2", "S"):
        current[arm] = {
            k: {"top1": gap(arm, k), "bpb": panels[arm][k]["bpb"] - panels["T"][k]["bpb"]}
            for k in EXITS
        }
    contrasts = {
        **{"old_" + a: statistics.mean(accuracy[a].values()) for a in CONTROLS},
        **{
            "anchor_" + a: (retained["T"].bit_count() - retained[a].bit_count()) / n
            if n else None
            for a in ("N", "F", "W", "W2")
        },
        "worst_current": min(v["top1"] for v in current["N"].values()),
        "worst_bpb": min(v["bpb"] for v in current["N"].values()),
    }
    ordinary = panels["N"]
    return {
        "effects": contrasts,
        "diagnostics": {"old_top1": accuracy, "plasticity": current},
        "acquired": n,
        "lost": n - retained["N"].bit_count(),
        "f_lost": losses.bit_count(),
        "gains": [ordinary["entry_" + t]["bpb"] - ordinary[t + t]["bpb"] for t in "BCD"],
        "Q": {a: v.bit_count() / n if n else None for a, v in retained.items()},
        "recovered": {a: (losses & v).bit_count() for a, v in retained.items()},
        "broken": {a: (retained["F"] & ~v).bit_count() for a, v in retained.items()},
    }


def effects(panels):
    return _measure(panels)["effects"]


def summarize(seed, panels, costs):
    return {"seed": seed, "costs": costs, **_measure(panels)}


def _signal(rows):
    for row in rows:
        n = row["acquired"]
        require(type(n) is int and 128 <= n <= LABELS, "invalid acquisition count")
        for field in ("lost", "f_lost"):
            count = row[field]
            require(type(count) is int and 32 <= count <= n, f"{field} absolute floor")
        require(
            isinstance(row["gains"], (list, tuple))
            and len(row["gains"]) == 3 and all(map(_finite, row["gains"])),
            "invalid ordinary learning",
        )
    for field in ("lost", "f_lost"):
        # Equal seed weights and exact rational arithmetic at the 3% boundary.
        rates = [Fraction(r[field], r["acquired"]) for r in rows]
        require(statistics.mean(rates) >= Fraction(3, 100), f"{field} mean below 3%")
    for j, task in enumerate("BCD"):
        require(
            statistics.mean(r["gains"][j] for r in rows) >= 0.05,
            f"insufficient ordinary learning on {task}",
        )


def pilot_signal(row):
    """Use real N and F panels to test both floors on the pilot alone."""
    try:
        _signal([row])
    except INVALID:
        return False
    return True


def _qualify(rows):
    require(isinstance(rows, (list, tuple)) and len(rows) == len(SEEDS), "incomplete pairs")
    for seed, row in zip(SEEDS, rows, strict=True):
        require(type(row["seed"]) is int and row["seed"] == seed, "seed order")
        require(
            row["effects"].keys() == LINES.keys()
            and all(
                _finite(v) and (key == "worst_bpb" or abs(v) <= 1)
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
    _signal(rows)


def limits(rows):
    """Bound within-seed contrasts. Also used for unscored pilot sizing."""
    require(len(rows) == len(SEEDS) == len(LINES) == 12, "paired family size")
    bounds = {}
    for name, floor in LINES.items():
        values = [row["effects"][name] for row in rows]
        require(all(map(_finite, values)), "missing or nonfinite contrast")
        mean = statistics.mean(values)
        se = statistics.stdev(values) / math.sqrt(len(values))
        require(math.isfinite(abs(mean) + UPPER_T * se), "nonfinite limits")
        bounds[name] = {
            "mean": mean,
            "se": se,
            "lower": mean - LOWER_T * se,
            "upper": mean + UPPER_T * se,
            "floor": floor,
        }
    return bounds


def _judge(bounds, floors, reasons):
    failed = [k for k in floors if bounds[k]["upper"] < floors[k]]
    if failed:
        reasons.extend(f"{k} upper below floor" for k in failed)
        return "KILL"
    uncertain = [k for k in floors if bounds[k]["lower"] < floors[k]]
    if uncertain:
        reasons.extend(f"{k} lower misses floor" for k in uncertain)
        return "INCONCLUSIVE"
    return "PASS"


def _cost(rows):
    reasons = []
    for row in rows:
        costs = row["costs"]
        if any(v["peak_bytes"] >= 1_000_000_000 for v in costs.values()):
            reasons.append(f"{row['seed']} worker peak")
        if costs["T"]["peak_bytes"] - costs["N"]["peak_bytes"] > 50_000_000:
            reasons.append(f"{row['seed']} incremental peak")
    for key, num, den in (("train_ns", 5, 4), ("total_ns", 5, 4), ("read_ns", 6, 5)):
        t, n = (sum(r["costs"][a][key] for r in rows) for a in "TN")
        if t * den > n * num:
            reasons.append(f"candidate {key} exceeds {num}/{den} ordinary")
    return reasons


def decide(rows, *, valid=True):
    """Reject invalid evidence first. Preserve separate scientific and cost verdicts."""
    try:
        require(valid is True, "audit failed")
        _qualify(rows)
        bounds = limits(rows)
    except INVALID as exc:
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
