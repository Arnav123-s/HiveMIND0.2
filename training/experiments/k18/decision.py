"""Fixed 32-pair text screen. Emma can veto but never confer a pass."""
import math
import re
from statistics import mean, stdev

SEEDS = tuple(101*i for i in range(1, 33))
LANES = 2
T95 = 1.6955187825458649  # Student t, one-sided 95%, df = 31
PASS_BPB, KILL_BPB, A_CAP = .030, .015, .020
RATIO_CAP = 1.08
MIB = 1024**2
EXTRA = 16*MIB
RAM_LIMIT = 10**10
CPU_LIMIT_S, WALL_LIMIT_S = 5400, 4200
WORKER_TIMEOUT_S = 120

# K15 calibration.json (876f661), independently rechecked from the verified ZIP.
BATCHES = {"A": "9c560f0934484fab785a989a87db44de161b7192df29f5ed6576aadf3b244e04",
           "B": "6ff7a158ff73b0edc0a88cda5a5dc4ac45cfa19d6db1b653bc72ba399c133c82"}
PANELS = "50a8fb6946fcc01432264142de092ff0c0ea092299a5e04d94bbf96bc04e5729"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def first_side(i):
    """0 control, 1 treatment. Both orders in every round and on every lane."""
    block, lane = divmod(i, LANES)
    return (block + lane) % 2


def plan():
    schedule = [dict(seed=s, round=i//LANES, lane=i%LANES, first=first_side(i))
                for i, s in enumerate(SEEDS)]
    return dict(primary="B_after_B control minus treatment", seeds=list(SEEDS),
                schedule=schedule, t95=T95, pass_lower_gte=PASS_BPB, kill_upper_lt=KILL_BPB,
                guard="T-C Emma after B and T-C Emma change from A-end to B-end",
                guard_upper_lte=A_CAP, guard_kill_lower_gt=A_CAP,
                planning_sd=.019, planning_half_width=T95*.019/math.sqrt(len(SEEDS)),
                ratios_lte=RATIO_CAP, extra_bytes_lte=EXTRA, peak_bytes_lt=RAM_LIMIT,
                cpu_limit_s=CPU_LIMIT_S, wall_limit_s=WALL_LIMIT_S, gpu=0,
                timeout_s=WORKER_TIMEOUT_S, panels=PANELS, batches=BATCHES)


def limits(values):
    check(len(values) == len(SEEDS) and all(map(math.isfinite, values)), "bad paired gains")
    center, sd = mean(values), stdev(values)
    radius = T95 * sd / math.sqrt(len(values))
    check(math.isfinite(abs(center) + radius), "invalid sample spread")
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
              and r["order"] == (first_side(index) ^ side) and r["steps"] == 768, "bad arm")
        check(r["lane"] == index % LANES and r["round"] == index // LANES
              and r["core"] == c["core"] and r["affinity"] == [r["core"]], "bad lane")
        check(r["batches"] == BATCHES and r["panels"] == PANELS, "unpaired inputs")
        check(r["initial"] == c["initial"] and re.fullmatch("[a-f0-9]{64}", r["initial"]),
              "unpaired initial state")
        memory_ok(r)
        check(0 <= r["start_s"] < r["end_s"] <= WALL_LIMIT_S
              and 0 < r["wall_s"] == r["end_s"] - r["start_s"] <= WORKER_TIMEOUT_S,
              "arm timeout")
        times = [r["seconds"][k] for k in ("text", "forward")]
        check(all(v > 0 for v in times) and sum(times) <= r["wall_s"], "timing")
        for k in ("A_after_A", "A_after_B", "B_after_B"):
            check(math.isfinite(r["scores"][k]) and r["scores"][k] > 0, "bad score")
    check(t["peak_bytes"] - c["peak_bytes"] <= EXTRA, "pair RAM increment")


def screen(arms):
    """Rows in seed, side order. Audit actual launches before computing any limits."""
    check(len(arms) == 2*len(SEEDS), "incomplete screen")
    cores = [arms[2*j]["core"] for j in range(LANES)]
    check(len(set(cores)) == LANES, "shared core")
    check(len({c["initial"] for c in arms[::2]}) == len(SEEDS), "duplicate initial state")
    gains, final, forgetting = [], [], []
    last = 0
    for base in range(0, len(SEEDS), LANES):
        for i in range(base, base+LANES):
            c, t = arms[2*i:2*i+2]
            check_pair(i, (c, t))
            check(c["core"] == cores[i % LANES], "lane migration")
            a, b = c["scores"], t["scores"]
            gains.append(a["B_after_B"] - b["B_after_B"])
            final.append(b["A_after_B"] - a["A_after_B"])
            forgetting.append(final[-1] - (b["A_after_A"] - a["A_after_A"]))
        for order in (0, 1):
            phase = [r for r in arms[2*base:2*(base+LANES)] if r["order"] == order]
            check(min(r["start_s"] for r in phase) >= last, "phase barrier breached")
            last = max(r["end_s"] for r in phase)
    ratios = {k: math.fsum(r["seconds"][k] for r in arms[1::2]) /
                 math.fsum(r["seconds"][k] for r in arms[::2]) for k in ("text", "forward")}
    check(all(0 < v <= RATIO_CAP for v in ratios.values()), "screen cost cap")
    bounds = limits(gains)
    primary = classify(bounds["lower"], bounds["upper"])
    guards = [limits(final), limits(forgetting)]
    verdict = primary
    if any(g["lower"] > A_CAP for g in guards):
        verdict = "KILL"
    elif any(g["upper"] > A_CAP for g in guards) and primary == "PASS":
        verdict = "INCONCLUSIVE"
    return dict(verdict=verdict, primary=primary, B_gain=gains, bounds=bounds,
                A_final=dict(guards[0], penalties=final),
                A_forgetting=dict(guards[1], penalties=forgetting),
                ratios=ratios, ram_increments=[t["peak_bytes"] - c["peak_bytes"]
                                               for c, t in zip(arms[::2], arms[1::2])])


def projection(small, jobs):
    """Scale the measured 128-update workers. Keep setup, evaluation and teardown fixed."""
    check(jobs == LANES, "two CPU lanes required")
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
    elapsed = 30 + 2*(len(SEEDS)//jobs)*worst
    peak = 128*MIB + jobs*(max(r["peak_bytes"] for r in small) + 64*MIB)
    check(worst <= WORKER_TIMEOUT_S and cpu <= CPU_LIMIT_S and elapsed <= WALL_LIMIT_S
          and peak < RAM_LIMIT, "projected screen exceeds budget")
    return dict(jobs=jobs, per_arm_s=worst, cpu_s=cpu, cpu_h=cpu/3600,
                wall_s=elapsed, peak_bytes=peak, gpu=0)
