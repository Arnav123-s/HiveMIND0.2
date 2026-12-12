"""Fixed six paired seeds. No metric other than held-out B enters quality."""
import math
from statistics import mean, stdev

SEEDS = (101, 202, 303, 404, 505, 606)
T95 = 2.0150483733330233  # one-sided Student t, five df, K15 text-screen lock
PASS_BPB, KILL_BPB = .030, .015
RATIO_CAP = 1.08
MIB = 1024**2
EXTRA = 16*MIB
RAM_LIMIT = 10**10
CPU_LIMIT_S, WALL_LIMIT_S = 5400, 4200
WORKER_TIMEOUT_S = 360

# K15 calibration.json (876f661), independently rechecked from the verified ZIP.
BATCHES = {"A": "9c560f0934484fab785a989a87db44de161b7192df29f5ed6576aadf3b244e04",
           "B": "6ff7a158ff73b0edc0a88cda5a5dc4ac45cfa19d6db1b653bc72ba399c133c82"}
PANELS = "50a8fb6946fcc01432264142de092ff0c0ea092299a5e04d94bbf96bc04e5729"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def plan():
    return dict(primary="B_after_B control minus treatment", seeds=list(SEEDS),
                t95=T95, pass_lower_gte=PASS_BPB, kill_upper_lt=KILL_BPB,
                ratios_lte=RATIO_CAP, extra_bytes_lte=EXTRA, peak_bytes_lt=RAM_LIMIT,
                cpu_limit_s=CPU_LIMIT_S, wall_limit_s=WALL_LIMIT_S, gpu=0,
                timeout_s=WORKER_TIMEOUT_S, panels=PANELS, batches=BATCHES)


def limits(values):
    check(len(values) == len(SEEDS) and all(map(math.isfinite, values)), "bad paired gains")
    center, sd = mean(values), stdev(values)
    radius = T95 * sd / math.sqrt(len(values))
    check(math.isfinite(radius), "invalid sample spread")
    return dict(mean=center, sd=sd, lower=center-radius, upper=center+radius)


def classify(lower, upper):
    check(math.isfinite(lower) and math.isfinite(upper) and lower <= upper, "bad limits")
    if upper < KILL_BPB:
        return "KILL"
    if lower >= PASS_BPB:
        return "PASS"
    return "INCONCLUSIVE"


def memory_ok(row):
    check(0 < row["peak_bytes"] < RAM_LIMIT and row["swap_bytes"] == 0, "RAM/swap")


def check_pair(index, pair):
    c, t = pair
    for side, r in enumerate(pair):
        check(r["seed"] == r["init"] == SEEDS[index] and r["treatment"] is bool(side)
              and r["order"] == (index+side) % 2 and r["steps"] == 768, "bad arm")
        check(r["core"] == c["core"] and r["batches"] == BATCHES and r["panels"] == PANELS,
              "unpaired inputs")
        check(r["initial"] == c["initial"] and len(r["initial"]) == 64, "unpaired initial state")
        memory_ok(r)
        check(0 < r["wall_s"] <= WORKER_TIMEOUT_S, "arm timeout")
        check(all(0 < r["seconds"][k] < r["wall_s"] for k in ("text", "forward")), "timing")
        for k in ("A_after_A", "A_after_B", "B_after_B"):
            check(math.isfinite(r["scores"][k]) and r["scores"][k] > 0, "bad score")
    check(t["peak_bytes"] - c["peak_bytes"] <= EXTRA, "pair RAM increment")


def screen(arms):
    check(len(arms) == 2*len(SEEDS), "incomplete screen")
    gains = []
    for i in range(len(SEEDS)):
        c, t = arms[2*i:2*i+2]
        check_pair(i, (c, t))
        gains.append(c["scores"]["B_after_B"] - t["scores"]["B_after_B"])
    check(len({c["initial"] for c in arms[::2]}) == len(SEEDS), "duplicate initial state")
    ratios = {k: sum(r["seconds"][k] for r in arms[1::2]) /
                 sum(r["seconds"][k] for r in arms[::2]) for k in ("text", "forward")}
    check(all(0 < v <= RATIO_CAP for v in ratios.values()), "screen cost cap")
    bounds = limits(gains)
    return dict(verdict=classify(bounds["lower"], bounds["upper"]), B_gain=gains, bounds=bounds,
                ratios=ratios, ram_increments=[t["peak_bytes"] - c["peak_bytes"]
                                               for c, t in zip(arms[::2], arms[1::2])])


def projection(small, jobs):
    """Scale the measured 128-update workers. Keep setup, evaluation and teardown fixed."""
    check(jobs in (1, 2), "need one or two CPU lanes")
    estimates = []
    for row in small:
        memory_ok(row)
        loop, wall = row["loop_s"], row["wall_s"]
        check(row["steps"] == 128 and 0 < loop < wall <= WORKER_TIMEOUT_S, "pilot timing")
        estimates.append(wall - loop + 6*loop)
    check(len(estimates) == 2, "two pilot arms required")
    # A single-threaded arm's padded wall is also its CPU allowance.
    worst = math.ceil(1.5 * max(estimates))
    cpu = 30 + 2*len(SEEDS)*worst
    elapsed = 30 + 2*math.ceil(len(SEEDS)/jobs)*worst
    peak = 128*MIB + jobs*(max(r["peak_bytes"] for r in small) + 64*MIB)
    check(worst <= WORKER_TIMEOUT_S and cpu <= CPU_LIMIT_S and elapsed <= WALL_LIMIT_S
          and peak < RAM_LIMIT, "projected screen exceeds budget")
    return dict(jobs=jobs, per_arm_s=worst, cpu_s=cpu, cpu_h=cpu/3600,
                wall_s=elapsed, peak_bytes=peak, gpu=0)
