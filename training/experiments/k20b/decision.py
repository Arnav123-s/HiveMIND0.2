"""Evidence checks, one paired endpoint, non-waivable safety and attribution checks."""
import math
from statistics import fmean, median, stdev

from .data import ROWS, PILOT_ROWS
from .lanes import RAM, ARMS
from .pilot import PILOT_SEED, SEEDS, UPDATES

LINE, GUARD, COST = .030, .020, 1.08
T95 = 1.695518782545865  # one-sided 95%, 31 df
BATCHES = "e3d6165dd0858b89c98f780e0f0181000e031ace174105d2b123795706ff8525"
PANELS = {True: "a237dc16bbd0f23d4adffa781b695de54a3638ed34c75cc4b702381d52759b8c",
          False: "72bb232debae40f2ec82e7e4924203b0b195320bfa9b4c7f2c472e75c90e8de4"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def positive(x):
    return type(x) in (int, float) and 0 < x < math.inf


def vector(xs, n):
    check(len(xs) == n and all(map(positive, xs)), "invalid or incomplete measurements")


def sha(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def validate(pair, cpus, index, *, pilot=False, scale=False, falsifier=False):
    if falsifier:
        check(pilot and not scale and index == 0, "frozen comparison is pilot-only")
    seed = 901 if scale else (PILOT_SEED if pilot else SEEDS[index])
    steps, forwards, waits = (8, 12, 33) if scale else (2 * UPDATES, 96, 387)
    r = pair["resources"]
    check(len(set(cpus)) == 2 and r["control"]["physical_core"] != r["treatment"]["physical_core"],
          "physical core collision")
    check(positive(r["parent_peak_bytes"]) and r["peak_bytes"] < RAM and
          r["peak_bytes"] == r["parent_peak_bytes"] + sum(r[k]["peak_bytes"] for k in ARMS)
          and r["swap_bytes"] == 0 and all(positive(r[x]) for x in ("wall_s", "cpu_s", "polls")),
          "resource accounting")
    check(sum(r[k]["cpu_s"] for k in ARMS) <= r["cpu_s"] + 1e-6, "worker CPU exceeds total")
    for side, key in enumerate(ARMS):
        a, meta = pair[key], r[key]
        lane = (side + index) % 2
        x, y = cpus[lane], cpus[1-lane]
        check(meta["lane"] == lane and meta["cpu"] == x and meta["waits"] == waits
              and positive(meta["peak_bytes"]) and positive(meta["cpu_s"]) and meta["swap_bytes"] == 0
              and a["placements"] == [x, y] * (3 if scale else 5) + [x], "placement or barriers")
        check(type(a["seed"]) is int and a["seed"] == seed and a["treated"] is bool(side)
              and sha(a["initial"]) and sha(a["rng"]), "wrong seed or arm")
        has_head = bool(side) or falsifier
        check(a["capacity"] == ((144+side)*768**2 if scale else (48+has_head)*128**2),
              "wrong switch capacity")
        c = a["clocks"]
        check(c["step_n"] == c["adam"] == steps and 0 < c["flips"] <= a["capacity"] * steps,
              "invalid update count")
        for name, n in (("step_ns", steps), ("forward_ns", forwards), ("losses", steps)):
            vector(a[name], n)
        check(sum(a["step_ns"] + a["forward_ns"]) <= r["wall_s"] * 1e9, "timing exceeds wall")
        if scale:
            if side:
                vector(a["head_changes"], 2)
                vector(a["grad_norms"], 2)
            continue
        n = PILOT_ROWS if pilot else ROWS
        check(a["pilot"] is pilot and a["batches"] == BATCHES and a["panels"] == PANELS[pilot]
              and a["targets"] == 2*n*256 and sha(a["final_bits"]), "wrong data")
        check(0 < a["eval_cpu_s"] <= meta["cpu_s"], "scoring CPU time")
        vector(a["a_after_a"], n)
        vector(a["a_after_b"], n)
        vector(a["b_c"], 2*n)
        if has_head:
            sizes = [128**2 * n for n in (3, 1, 4, 4, 1)]
            check([m["size"] for m in a["reach"]] == sizes and
                  all(0 < m["changed"] <= m["size"] and positive(m["delta_norm"])
                      for m in a["reach"]), "no far gradient")
            diag = a["ablation"]
            if side:
                vector(diag["changes"], 2)
            else:
                check(diag["changes"] == [0, 0] and all(
                    diag["trained" + s] == diag["reset" + s] for s in ("", "_near", "_far_shuffle")),
                    "frozen reset mismatch")
            check(diag["trained"] == a["b_c"], "wrong intact reference")
            for label in ("trained_near", "trained_far_shuffle", "reset_far_shuffle",
                          "reset", "reset_near", "rotated", "rotated_near", "off"):
                vector(diag[label], 2*n)
    for field in ("initial", "rng"):
        check(pair["control"][field] == pair["treatment"][field], "unmatched " + field)


def costs(pairs, key):
    c, t = ([x for p in pairs for x in p[arm][key]] for arm in ARMS)
    return dict(control_mean_ms=fmean(c)/1e6, treatment_mean_ms=fmean(t)/1e6,
                mean_ratio=sum(t)/sum(c), median_ratio=median(t)/median(c),
                control_median_ms=median(c)/1e6, treatment_median_ms=median(t)/1e6,
                mean_of_ratios=fmean(y/x for x, y in zip(c, t, strict=True)))


def contrasts(p):
    c, t = p["control"], p["treatment"]
    d = t["ablation"]
    gain = fmean(c["b_c"]) - fmean(t["b_c"])
    final = fmean(t["a_after_b"]) - fmean(c["a_after_b"])
    distance = fmean(d["trained_near"]) - fmean(d["trained"])
    out = dict(gain=gain, final=final,
               excess=final - (fmean(t["a_after_a"]) - fmean(c["a_after_a"])),
               distance=distance, head_off=fmean(d["off"]) - fmean(t["b_c"]))
    out["far_shuffle"] = fmean(d["trained_far_shuffle"]) - fmean(d["trained"])
    out["shuffle_interaction"] = out["far_shuffle"] - (fmean(d["reset_far_shuffle"]) - fmean(d["reset"]))
    for name in ("reset", "rotated"):
        out[name] = fmean(d[name]) - fmean(d["trained"])
        out[name + "_interaction"] = distance - (fmean(d[name + "_near"]) - fmean(d[name]))
    return out


def bounds(xs):
    check(len(xs) == 32 and all(map(math.isfinite, xs)), "32 finite contrasts required")
    center, sd = fmean(xs), stdev(xs)
    radius = T95 * sd / math.sqrt(len(xs))
    check(math.isfinite(radius + abs(center)), "nonfinite confidence bound")
    return dict(mean=center, sd=sd, lower=center-radius, upper=center+radius)


def rule(intervals, timing):
    """One threshold. A crossing interval cannot justify a statistical KILL or PASS."""
    gain = intervals["gain"]
    if gain["upper"] < LINE:
        return "KILL"
    if gain["lower"] < LINE:
        return "DROP_BOUND_CROSSES"
    if max(intervals[k]["upper"] for k in ("final", "excess")) > GUARD:
        return "DROP_GUARD"
    if timing["mean_ratio"] > COST or timing["mean_of_ratios"] > COST:
        return "DROP_COST"
    if any(v["lower"] <= 0 for k, v in intervals.items() if k not in ("gain", "final", "excess")):
        return "DROP_ATTRIBUTION"
    return "PASS"


def summarize(pairs, cpus, *, pilot=False):
    check(len(pairs) == (1 if pilot else 32), "incomplete measurement")
    for i, pair in enumerate(pairs):
        validate(pair, cpus, i, pilot=pilot)
    check(len({p["control"]["initial"] for p in pairs}) == len(pairs), "repeated initial state")
    rows = [contrasts(p) for p in pairs]
    times = costs(pairs, "step_ns")
    result = dict(step=times, forward=costs(pairs, "forward_ns"),
                  peak_bytes=max(p["resources"]["peak_bytes"] for p in pairs),
                  wall_s=sum(p["resources"]["wall_s"] for p in pairs),
                  cpu_s=sum(p["resources"]["cpu_s"] for p in pairs))
    if pilot:
        capable = (rows[0]["gain"] > 0 and times["mean_ratio"] <= COST
                   and times["mean_of_ratios"] <= COST)
        return dict(result, contrasts=rows[0], pilot_cost_and_loss=capable, verdict="PILOT_ONLY")
    intervals = {k: bounds([row[k] for row in rows]) for k in rows[0]}
    verdict = rule(intervals, times)
    return dict(result, intervals=intervals, verdict=verdict,
                action="ADVANCE" if verdict == "PASS" else "STOP")
