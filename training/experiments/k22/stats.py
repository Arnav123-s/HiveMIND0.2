"""K22 paired screen. One replicate is a complete, audited seed."""

import math
import statistics
import sys

from ..k13.data import require
from ..k14.audit import LABELS, bits
from ..k14.stats import CELLS, OLD_CELLS, SEEDS

FINAL = ("DA", "DB", "DC")
PANELS = set(CELLS) | {s + b for s in ("early_", "entry_") for b in "ABCD"}
STRICT = {"vs_L_" + cell for cell in FINAL}
RETENTION = {
    "old_N": 0.005,
    "old_F": 0.0,
    "anchor_N": 0.030,
    "anchor_F": -0.010,
    "anchor_L": 0.005,
    **{"vs_N_" + cell: -0.005 for cell in FINAL},
    **{"vs_L_" + cell: 0.0 for cell in FINAL},
    **{"vs_H_" + cell: 0.001 for cell in FINAL},
}
PLASTICITY = {
    **{"current_" + b: -0.005 for b in "BCD"},
    **{"plasticity_" + b: -0.020 for b in "BCD"},
}
LINES = {**RETENTION, **PLASTICITY}
# Student t(7). PASS is a conjunction. KILL can follow from any one line.
LOWER_T = 2.3646242516  # upper-tail probability .025
UPPER_T = 4.5946382026852  # upper-tail probability .025 / 20
METERS = ("n_peak", "t_peak", "n_ns", "t_ns", "n_total", "t_total", "n_read", "t_read")


def _finite(x):
    return type(x) in (float, int) and abs(x) <= sys.float_info.max


def pair(probes, *, pilot=False):
    """Freeze the *same* N-acquired IDs for every comparison, including L."""
    require(set(probes) == set("NFTLH"), "missing or unexpected arm")
    correct = {}
    for arm, panels in probes.items():
        expected = PANELS if arm in "NFT" else set(OLD_CELLS)
        require(set(panels) == expected, "missing or unexpected probe")
        correct[arm] = {}
        for key, p in panels.items():
            require(
                type(p["n"]) is int and _finite(p["top1"]) and _finite(p["bpb"]),
                "invalid score",
            )
            correct[arm][key] = bits(p)
    for key in ("entry_A", "early_A", "AA", "entry_B"):
        arms = "NFT" if key == "entry_A" and not pilot else "NF"
        for field in ("correct_bits", "prediction_sha256", "bpb"):
            require(
                len({probes[a][key][field] for a in arms}) == 1,
                f"shared {key} {field} mismatch",
            )

    n = correct["N"]
    cohort = ~n["entry_A"] & n["early_A"] & n["AA"]
    acquired = cohort.bit_count()
    losses = cohort & ~n["DA"]
    out = {
        "acquired": acquired,
        "lost": losses.bit_count(),
        "f_lost": (cohort & ~correct["F"]["DA"]).bit_count(),
        "gains": [
            probes["N"]["entry_" + b]["bpb"] - probes["N"][b + b]["bpb"]
            for b in "BCD"
        ],
        "effects": {},
    }
    if pilot or not acquired:
        return out
    da = {a: scores["DA"] & cohort for a, scores in correct.items()}

    def gap(a, cell):
        return probes["T"][cell]["top1"] - probes[a][cell]["top1"]

    out["recovered"] = {a: (losses & v).bit_count() for a, v in da.items()}
    out["broken"] = {a: (da["N"] & ~v).bit_count() for a, v in da.items()}
    out["effects"] = {
        **{"old_" + a: statistics.mean(gap(a, cell) for cell in FINAL) for a in "NF"},
        **{
            "anchor_" + a: (da["T"].bit_count() - da[a].bit_count()) / acquired
            for a in "NFL"
        },
        **{f"vs_{a}_{cell}": gap(a, cell) for a in "NLH" for cell in FINAL},
        **{"current_" + b: gap("N", b + b) for b in "BCD"},
        **{
            "plasticity_" + b: probes["N"][b + b]["bpb"] - probes["T"][b + b]["bpb"]
            for b in "BCD"
        },
    }
    return out


def _invalid(row):
    if not all(type(row.get(k)) is int and row[k] > 0 for k in METERS):
        return "bad meter"
    if any(row[a + "_total"] <= row[a + "_ns"] for a in "nt"):
        return "missing A charge"
    acquired = row.get("acquired")
    if type(acquired) is not int or not 128 <= acquired <= LABELS:
        return "invalid A cohort"
    for key in ("lost", "f_lost"):
        count = row.get(key)
        if not (
            type(count) is int and 32 <= count <= acquired and 100 * count >= 3 * acquired
        ):
            return f"invalid or insufficient {key}"
    gains = row.get("gains")
    if not (
        isinstance(gains, (tuple, list))
        and len(gains) == 3
        and all(map(_finite, gains))
    ):
        return "missing or nonfinite gains"
    fx = row.get("effects")
    if not isinstance(fx, dict) or fx.keys() != LINES.keys():
        return "missing or unexpected effects"
    for key, v in fx.items():
        if not _finite(v) or (not key.startswith("plasticity_") and abs(v) > 1):
            return f"invalid {key}"
    return None


def _family(bounds, lines):
    if any(bounds[k]["upper"] < floor for k, floor in lines.items()):
        return "KILL"
    if all(
        bounds[k]["lower"] > floor if k in STRICT else bounds[k]["lower"] >= floor
        for k, floor in lines.items()
    ):
        return "PASS"
    return "INCONCLUSIVE"


def decide(rows, *, valid=True):
    """No partial cost verdict. Validate the entire record before testing any line."""
    reasons = []
    report = {
        **dict.fromkeys(("overall", "retention", "plasticity", "cost"), "INCONCLUSIVE"),
        "bounds": {},
        "reasons": reasons,
    }
    if not (
        valid is True
        and isinstance(rows, (tuple, list))
        and len(rows) == len(SEEDS)
        and all(isinstance(r, dict) and type(r.get("seed")) is int for r in rows)
        and tuple(r["seed"] for r in rows) == SEEDS
    ):
        reasons.append("invalid controls or incomplete seed sequence")
        return report
    for r in rows:
        problem = _invalid(r)
        if problem:
            reasons.append(f"seed {r['seed']} {problem}")
    if reasons:
        return report
    for i, book in enumerate("BCD"):
        if statistics.mean(r["gains"][i] for r in rows) < 0.05:
            reasons.append(f"weak N gain on {book}")
    if reasons:
        return report

    bounds = {}
    for name, floor in LINES.items():
        values = [r["effects"][name] for r in rows]
        try:
            mean, sd = statistics.mean(values), statistics.stdev(values)
        except OverflowError:
            reasons.append(f"unrepresentable variance on {name}")
            return report
        se = sd / math.sqrt(len(rows))
        lower, upper = mean - LOWER_T * se, mean + UPPER_T * se
        if not all(map(_finite, (lower, upper))):
            reasons.append(f"nonfinite limits on {name}")
            return report
        bounds[name] = dict(
            floor=floor, mean=mean, sample_sd=sd, lower=lower, upper=upper
        )

    for r in rows:
        if max(r["t_peak"], r["n_peak"]) >= 1_000_000_000:
            reasons.append(f"seed {r['seed']} reached 1 GB")
        if r["t_peak"] - r["n_peak"] > 50_000_000:
            reasons.append(f"seed {r['seed']} exceeded 50 MB extra")
    for clock, num, den in (("ns", 5, 4), ("total", 5, 4), ("read", 2, 1)):
        t, n = (sum(r[a + "_" + clock] for r in rows) for a in "tn")
        if den * t > num * n:
            reasons.append(f"{clock} exceeded {num}/{den} of N")
    report.update(
        cost="KILL" if reasons else "PASS",
        retention=_family(bounds, RETENTION),
        plasticity=_family(bounds, PLASTICITY),
        bounds=bounds,
    )
    reasons.extend(
        f"{k} below floor" for k, b in bounds.items() if b["upper"] < b["floor"]
    )
    verdicts = {report[k] for k in ("cost", "retention", "plasticity")}
    if "KILL" in verdicts:
        report["overall"] = "KILL"
    elif verdicts == {"PASS"}:
        report["overall"] = "PASS"
    else:
        reasons.append("one or more lower limits did not qualify")
    return report
