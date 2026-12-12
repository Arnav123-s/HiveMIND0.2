"""Frozen K20 inputs, validation and hard resource ceilings."""
import math

import decision as d

MIB = 2**20
EXTRA, RAM, RATIO = 16*MIB, 10**10, 1.08
CPU, WALL, TIMEOUT = 5400, 4200, 110
PANELS = "872d0ea157344144d4d3b2fce3e88b743e094ac7efb08a7b144603fab3fd57d5"
BATCHES = {"A": "d63588b3e19e8ada4438e3418a762c7ed6302105ec2257f7e303f89ae3009219",
           "B": "0cef5606d44b16cf463a91177deec36c509a541a9d4a75cadcd581082fbc4c5c"}
PILOT_BATCHES = {"A": "d21fe4ef04522864ca45ccec9f91945b198e5fe67a206287bbcfc0d0df6be401",
                 "B": "556b9379316ca6b36f09964d0e9bd1330cc75b09091c7fa44440b0674fdf53f4"}
PILOT = (((977, d.ARMS), (983, d.ARMS[::-1])),)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def plan():
    return dict(primary="B-after-B control minus K20 bpb", power=d.power(),
                schedule=[[[seed, list(order)] for seed, order in wave] for wave in d.schedule()],
                context=512, steps_per_book=384, batch=2, panel_start=408005, panel_rows=96,
                targets_per_row=256, panels=PANELS, batches=BATCHES, ratios_lte=RATIO,
                extra_bytes_lte=EXTRA, peak_bytes_lt=RAM, cpu_limit_s=CPU,
                wall_limit_s=WALL, gpu=0, arm_limit_s=TIMEOUT)


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def ceiling(row):
    check(positive(row["peak_bytes"]) and row["peak_bytes"] < RAM and
          row["swap_bytes"] == 0, "peak RSS or swap")


def memory(pair):
    a, b = pair
    ceiling(a)
    ceiling(b)
    check(b["peak_bytes"] - a["peak_bytes"] <= EXTRA, "extra RSS")


def ratio(n, base, label):
    check(positive(n) and positive(base) and n/base <= RATIO, f"{label} cost {n} / {base}")
    return n/base


def slots(waves, cores):
    check(len(cores) == len(set(cores)) == 2, "two separate CPU lanes required")
    for w, wave in enumerate(waves):
        for k in (0, 1):
            yield [dict(seed=s, arm=arms[k], order=k, core=cores[lane], lane=lane, wave=w)
                   for lane, (s, arms) in enumerate(wave)]


def validate_rows(rows, cores, pilot=False):
    expected = [x for slot in slots(PILOT if pilot else d.schedule(), cores) for x in slot]
    pairs = {}
    last_end = 0.
    for i in range(0, len(rows), 2):
        a, b = rows[i:i+2]
        check(last_end <= min(a["started_s"], b["started_s"]) and
              max(a["started_s"], b["started_s"]) < min(a["ended_s"], b["ended_s"]),
              "slot barrier or lane overlap")
        last_end = max(a["ended_s"], b["ended_s"])
    for row, meta in zip(rows, expected, strict=True):
        check(all(row[k] == value for k, value in meta.items()), "seed, lane or order")
        check(row["affinity"] == [meta["core"]] and
              math.isclose(row["ended_s"]-row["started_s"], row["wall_s"]), "affinity or wall time")
        check(row["pilot"] is pilot and row["steps"] == (192 if pilot else 768)
              and row["panels"] == PANELS and row["batches"] == (PILOT_BATCHES if pilot else BATCHES),
              "protocol mismatch")
        check(0 < row["seconds"]["text"] <= row["loop_s"] < row["wall_s"] <= TIMEOUT
              and 0 < row["seconds"]["forward"] < row["wall_s"], "invalid timings")
        pairs.setdefault(row["seed"], {})[row["arm"]] = row
    initials = set()
    for pair in pairs.values():
        a, b = pair["control"], pair["k20"]
        memory((a, b))
        check(a["initial"] == b["initial"] and len(a["initial"]) == 64 and
              a["initial"] not in initials, "unmatched or repeated initial state")
        initials.add(a["initial"])


def projection(pilots, cores):
    validate_rows(pilots, cores, True)
    # Four times the training loop, plus all measurements, scoring and startup.
    # With one compute thread per child, elapsed time bounds compute closely.
    seconds = math.ceil(1.35 * max(p["wall_s"] + 3*p["loop_s"] for p in pilots))
    count = len(d.SEEDS)
    cpu = 60 + 2*count*seconds
    wall = 60 + count*seconds
    peak = 128*MIB + 2*(max(p["peak_bytes"] for p in pilots) + 64*MIB)
    check(seconds <= TIMEOUT and cpu <= CPU and wall <= WALL and peak < RAM,
          f"screen too large: {seconds}s/arm, {cpu} CPU-s, {wall}s, {peak} bytes")
    return dict(arm_s=seconds, cpu_s=cpu, cpu_hours=cpu/3600, wall_s=wall, peak_bytes=peak, gpu=0)


def screen(rows, cores):
    validate_rows(rows, cores)
    costs = {}
    for key in ("text", "forward"):
        a, b = (sum(r["seconds"][key] for r in rows if r["arm"] == name) for name in d.ARMS)
        costs[key] = ratio(b, a, key)
    return dict(costs=costs, **d.decide(rows))
