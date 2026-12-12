"""Fixed one-sided paired t limits. All task statistics use percentage points."""
import math
from statistics import mean, stdev

from scipy.stats import nct, t

B_BAR = .030
COMPONENTS = ("copy", "reverse")
RETENTION = ("post_task_A_penalty", "post_task_B_penalty")
CAL_SEEDS = [101, 202, 303, 404, 505]
WORKER_TIMEOUT_S = 360
ALT_INIT = 50000
MIB = 1024**2
CAPS = {"text": 1.08, "task": 1.08, "forward": 1.05}
CPU_LIMIT_S = 5400
WALL_LIMIT_S = 4200


def check(ok, why):
    if not ok:
        raise ValueError(why)


def power(n, effect, sd):
    if sd == 0:
        return 1.0
    return float(nct.sf(t.ppf(.95, n-1), n-1, math.sqrt(n)*effect/sd))


def plan(spreads):
    """Minimum eligible paired n for one-sided detection of the B bar vs zero."""
    sd = spreads["B_gain"]
    check(math.isfinite(sd) and sd > 0, "invalid B SD")
    # Retain the portfolio minimum. Refuse an underpowered truncated design.
    for n in range(5, CPU_LIMIT_S // (2 * WORKER_TIMEOUT_S) + 1):
        probability = power(n, B_BAR, sd)
        if probability >= .80:
            break
    else:
        raise ValueError("B power target exceeds CPU budget")
    critical = float(t.ppf(.95, n-1))
    return dict(n=n, seeds=[101*i for i in range(1, n+1)], primary="B_gain",
                sizing_sd_bpb=sd, gain_bar_bpb=B_BAR, power_vs_zero=probability,
                power_at_previous_n=power(n-1, B_BAR, sd), t95=critical,
                retention_ceiling_bpb=.020, cost_caps=CAPS, ram_increment_bytes=16*MIB,
                cpu_limit_s=CPU_LIMIT_S, wall_limit_s=WALL_LIMIT_S,
                worker_cpu_reserve_s=2*n*WORKER_TIMEOUT_S,
                two_core_wall_reserve_s=2*math.ceil(n/2)*WORKER_TIMEOUT_S)


def differences(a, b):
    penalty = b["A_after_B"] - a["A_after_B"]
    return dict(B_gain=a["B_after_B"] - b["B_after_B"], A_penalty=penalty,
                excess_forgetting=penalty - (b["A_after_A"] - a["A_after_A"]),
                post_task_A_penalty=b["A_after_task"] - a["A_after_task"],
                post_task_B_penalty=b["B_after_task"] - a["B_after_task"],
                **{k: b[k]-a[k] for k in ("macro", *COMPONENTS)})


def paired(arms, seeds, calibrating, *, diagnostic=False):
    check(len(arms) == 2*len(seeds), "missing arms")
    rows = []
    for i, seed in enumerate(seeds):
        c, s = arms[2*i:2*i+2]
        for j, r in enumerate((c, s)):
            if diagnostic:
                init, order = seed + ALT_INIT, (1-i%2 if j == 0 else 2)
            else:
                init, order = seed + ALT_INIT*j*calibrating, (i+j) % 2
            check(r["seed"] == seed and r["init"] == init
                  and r["shifted"] == bool(j and not calibrating)
                  and r["order"] == order and r["steps"] == 1280, "bad pair")
            check(r["panels"] == arms[0]["panels"] and r["held"] == arms[0]["held"]
                  and r["core"] == c["core"] and r["batches"] == c["batches"], "unpaired data")
            check(0 < r["wall_s"] <= WORKER_TIMEOUT_S and r["swap_bytes"] == 0
                  and 0 < r["peak_bytes"] < 10**10, "arm resources")
            check(all(0 < r["seconds"][k] < WORKER_TIMEOUT_S for k in CAPS), "invalid timing")
            x = r["scores"]
            check(all(math.isfinite(v) and v >= 0 for v in x.values())
                  and all(x[k] <= 100 for k in COMPONENTS)
                  and x["macro"] == (x["copy"]+x["reverse"])/2, "invalid score")
        check((c["initial"] != s["initial"]) == calibrating, "bad initial states")
        rows.append(differences(c["scores"], s["scores"]))
    return {k: [r[k] for r in rows] for k in rows[0]}


def calibrate(arms, shifted=()):
    """Use the larger of the two observed B spreads for matched SCREEN pairs."""
    check(len(shifted) == len(CAL_SEEDS), "missing matched diagnostics")
    paired_values = paired(arms, CAL_SEEDS, True)
    sd = {k: stdev(v) for k, v in paired_values.items()}
    # Reuse the alternate controls. Their initializations are disjoint from
    # every SCREEN seed (multiples of 101), even though batch tapes coincide.
    matched = [r for pair in zip(arms[1::2], shifted, strict=True) for r in pair]
    deltas = paired(matched, CAL_SEEDS, False, diagnostic=True)
    paired_sd = {k: stdev(v) for k, v in deltas.items()}
    lock = plan({"B_gain": max(sd["B_gain"], paired_sd["B_gain"])})
    metrics = (*COMPONENTS, "macro")
    breakdown = []
    for i, seed in enumerate(CAL_SEEDS):
        row = {"seed": seed, "matched_init": seed + ALT_INIT}
        for label, arm in zip(("control", "alternate_control", "matched_shift"),
                              (arms[2*i], arms[2*i+1], shifted[i])):
            row[label] = {k: arm["scores"][k] for k in metrics}
        breakdown.append(row)
    # Descriptive split only. No mode threshold enters the power or verdict rules.
    scores = sorted(r["scores"]["macro"] for r in arms)
    split = max(range(1, len(scores)), key=lambda i: scores[i]-scores[i-1])
    return dict(baseline={k: mean(a["scores"][k] for a in arms) for k in arms[0]["scores"]},
                differences=paired_values, paired_sd=sd, lock=lock, per_seed=breakdown,
                control_macro_pct=scores, largest_control_gap_pp=scores[split]-scores[split-1],
                control_groups=[scores[:split], scores[split:]],
                matched=dict(differences=deltas, paired_sd=paired_sd,
                             paired_variance={k: v*v for k, v in paired_sd.items()}))


def limits(values, critical):
    center, sd = mean(values), stdev(values)
    radius = critical*sd/math.sqrt(len(values))
    return dict(mean=center, sd=sd, lower=center-radius, upper=center+radius)


def classify(bounds, lock, costs_ok):
    gain = bounds["B_gain"]
    bar, tolerance = lock["gain_bar_bpb"], lock["retention_ceiling_bpb"]
    if (not costs_ok or gain["upper"] < bar
            or any(bounds[k]["lower"] > tolerance for k in RETENTION)):
        return "KILL"
    if gain["lower"] >= bar and all(bounds[k]["upper"] <= tolerance for k in RETENTION):
        return "PASS"
    return "INCONCLUSIVE"


def task_diagnostics(arms):
    rows = []
    for c, s in zip(arms[::2], arms[1::2]):
        row = {"seed": c["seed"]}
        for name, arm in (("control", c), ("shift", s)):
            row[name] = {k: arm["scores"][k] for k in (*COMPONENTS, "macro")}
        row["delta_pp"] = row["shift"]["macro"] - row["control"]["macro"]
        rows.append(row)
    floors = {}
    for name in ("control", "shift"):
        worst = min(rows, key=lambda r: r[name]["macro"])
        floors[name] = dict(seed=worst["seed"], macro_pct=worst[name]["macro"])
    return dict(per_seed=rows, worst_seed_floor=floors,
                worst_delta_pp=min(r["delta_pp"] for r in rows))


def screen(arms, lock):
    values = paired(arms, lock["seeds"], False)
    bounds = {k: limits(v, lock["t95"]) for k, v in values.items()}
    ratios = {k: sum(r["seconds"][k] for r in arms[1::2]) /
                 sum(r["seconds"][k] for r in arms[::2]) for k in CAPS}
    increments = [s["peak_bytes"] - c["peak_bytes"] for c, s in zip(arms[::2], arms[1::2])]
    costs_ok = (max(increments) <= lock["ram_increment_bytes"] and
                all(ratios[k] <= cap for k, cap in lock["cost_caps"].items()))
    return dict(verdict=classify(bounds, lock, costs_ok), ratios=ratios,
                ram_increments=increments, bounds=bounds, differences=values,
                task_diagnostics=task_diagnostics(arms))
