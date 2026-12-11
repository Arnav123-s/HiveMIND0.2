"""Fixed one-sided paired t limits. All task statistics use percentage points."""
import math
from statistics import mean, stdev

from scipy.stats import nct, t

BARS = {"B_gain": .030, "macro": 3.0}
COMPONENTS = ("copy", "reverse")
RETENTION = ("A_penalty", "excess_forgetting")
CAL_SEEDS = [101, 202, 303, 404, 505]
WORKER_TIMEOUT_S = 360
ALT_INIT = 50000
MIB = 1024**2
CAPS = {"text": 1.08, "task": 1.08, "forward": 1.05}
SINGLE_SE = 100 * math.sqrt(.25 / 1000)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def power(n, effect, sd):
    if sd == 0:
        return 1.0
    return float(nct.sf(t.ppf(.95, n-1), n-1, math.sqrt(n)*effect/sd))


def plan(spreads):
    # Exact marginal noncentral-t powers. No independence assumption for joint power.
    check(all(math.isfinite(x) and x >= 0 for x in spreads.values()), "invalid SD")
    check(spreads["B_gain"] > 0, "degenerate control pairs")
    minimum = 6 if spreads["macro"] > 1.5 else 5
    marginal = {}
    for n in range(2, 10001):
        powers = {k: power(n, effect, spreads[k]) for k, effect in BARS.items()}
        for k, value in powers.items():
            if value >= .8:
                marginal.setdefault(k, n)
        joint = max(0., sum(powers.values()) - 1)
        if n >= minimum and joint >= .80:
            break
    else:
        raise ValueError("cannot bound required seed count within 10,000")
    critical = float(t.ppf(.95, n-1))
    radius = {k: critical*s/math.sqrt(n) for k, s in spreads.items()}
    # Negative gains mean harm. Require evidence beyond at least two worst-case
    # single-panel SEs even when the fixed panel has very little seed variance.
    component_floor = {k: -max(2*SINGLE_SE, radius[k]) for k in COMPONENTS}
    return {"n": n, "seeds": [101*i for i in range(1, n+1)], "minimum": minimum,
            "individual_n80": marginal, "power_vs_zero": powers,
            "joint_power_lower_bound": joint, "t95": critical, "gain_bars": BARS,
            "A_ceiling": .020, "single_panel_se_pp": SINGLE_SE,
            "component_floor_pp": component_floor, "projected_radii": radius,
            "projected_pass_means": {k: v+radius[k] for k, v in BARS.items()},
            "cost_caps": CAPS, "ram_increment_bytes": 16*MIB}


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
    """Keep the original A/A lock. Estimate matched variance without scoring SCREEN."""
    check(len(shifted) == len(CAL_SEEDS), "missing matched diagnostics")
    paired_values = paired(arms, CAL_SEEDS, True)
    sd = {k: stdev(v) for k, v in paired_values.items()}
    # Reuse the alternate controls. Their initializations are disjoint from
    # every SCREEN seed (multiples of 101), even though batch tapes coincide.
    matched = [r for pair in zip(arms[1::2], shifted, strict=True) for r in pair]
    deltas = paired(matched, CAL_SEEDS, False, diagnostic=True)
    paired_sd = {k: stdev(v) for k, v in deltas.items()}
    estimate = plan(paired_sd)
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
                differences=paired_values, paired_sd=sd, lock=plan(sd), per_seed=breakdown,
                control_macro_pct=scores, largest_control_gap_pp=scores[split]-scores[split-1],
                control_groups=[scores[:split], scores[split:]],
                matched=dict(differences=deltas, paired_sd=paired_sd,
                             paired_variance={k: v*v for k, v in paired_sd.items()},
                             **{k: estimate[k] for k in ("n", "individual_n80", "power_vs_zero",
                                                         "joint_power_lower_bound")}))


def limits(values, critical):
    center, sd = mean(values), stdev(values)
    radius = critical*sd/math.sqrt(len(values))
    return dict(mean=center, sd=sd, lower=center-radius, upper=center+radius)


def classify(bounds, lock, costs_ok):
    floors = {**lock["gain_bars"], **lock["component_floor_pp"]}
    ceiling = lock["A_ceiling"]
    if (not costs_ok or any(bounds[k]["upper"] < v for k, v in floors.items())
            or any(bounds[k]["lower"] > ceiling for k in RETENTION)):
        return "KILL"
    if (all(bounds[k]["lower"] >= v for k, v in floors.items())
            and all(bounds[k]["upper"] <= ceiling for k in RETENTION)):
        return "PASS"
    return "INCONCLUSIVE"


def screen(arms, lock):
    values = paired(arms, lock["seeds"], False)
    bounds = {k: limits(v, lock["t95"]) for k, v in values.items()}
    ratios = {k: sum(r["seconds"][k] for r in arms[1::2]) /
                 sum(r["seconds"][k] for r in arms[::2]) for k in CAPS}
    increments = [s["peak_bytes"] - c["peak_bytes"] for c, s in zip(arms[::2], arms[1::2])]
    costs_ok = (max(increments) <= lock["ram_increment_bytes"] and
                all(ratios[k] <= cap for k, cap in lock["cost_caps"].items()))
    return dict(verdict=classify(bounds, lock, costs_ok), ratios=ratios,
                ram_increments=increments, bounds=bounds, differences=values)
