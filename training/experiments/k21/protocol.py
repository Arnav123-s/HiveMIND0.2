"""Frozen costs, tape identities and serial execution checks. No Torch in the parent."""
import math
import re

import decision as d

MIB = 2**20
EXTRA, RAM, RATIO = 16*MIB, 10**10, 1.08
CPU, WALL, PAIR_TIMEOUT, ARM_CPU = 5400, 4200, 170, 100
PILOT = ((977, d.ARMS), (983, d.ARMS[::-1]))
PANELS = "50a8fb6946fcc01432264142de092ff0c0ea092299a5e04d94bbf96bc04e5729"
BATCHES = {"A": "9c560f0934484fab785a989a87db44de161b7192df29f5ed6576aadf3b244e04",
           "B": "6ff7a158ff73b0edc0a88cda5a5dc4ac45cfa19d6db1b653bc72ba399c133c82"}
PILOT_BATCHES = {"A": "1e5a2d0ee3f188b342e8cdfc31dbf49abc57ab0a204be4fb82ced9ca08ba0758",
                 "B": "99635642dd7bf7ca2ddda8e1de497c117b777531e21f1779a86a63ec533d9449"}
SCORES = {"a_after_a", "a_after_b", "b_after_b"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def plan():
    return dict(primary="B after B, control minus K21 bpb", power=d.power(),
                schedule=[[seed, list(order)] for seed, order in d.schedule()],
                context=64, steps_per_book=384, batch=16, panel_start=408005, panel_rows=256,
                targets_per_row=64, panels=PANELS, batches=BATCHES, ratios_lte=RATIO,
                extra_bytes_lte=EXTRA, peak_bytes_lt=RAM, cpu_limit_s=CPU, wall_limit_s=WALL,
                gpu=0, pair_wall_limit_s=PAIR_TIMEOUT, arm_cpu_limit_s=ARM_CPU,
                ordering="ABBA by pair and within pair for training and forward blocks")


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def memory(pair):
    for r in pair:
        check(positive(r["peak_bytes"]) and r["peak_bytes"] < RAM and r["swap_bytes"] == 0,
              "peak RSS or swap")
    check(pair[1]["peak_bytes"] - pair[0]["peak_bytes"] <= EXTRA, "extra RSS")


def ratio(n, base, label):
    check(positive(n) and positive(base) and n/base <= RATIO, f"{label} cost {n} / {base}")
    return n/base


def events(pilot):
    per_book = 3 if pilot else 12
    for role in "AB":
        for i in range(per_book):
            yield "train", role, i
        yield "score", role, 0
    yield "warm", "B", 0
    for i in range(20):
        yield "forward", "B", i


def timeline(order, pilot):
    for kind, book, i in events(pilot):
        # Pilot has three blocks per book. Continue the order across the seam.
        index = i + (3 if pilot and kind == "train" and book == "B" else 0)
        for name in d.block_order(order, index):
            yield [name, kind, book, i]


def validate_pair(pair, seed, order, core, pilot):
    a, b = pair["rows"]
    memory((a, b))
    check(a["initial"] == b["initial"] and re.fullmatch("[0-9a-f]{64}", a["initial"]), "initial state")
    check(a["bits"]["B"] != b["bits"]["B"], "inactive treatment")
    for name, row in zip(d.ARMS, (a, b)):
        check(row["arm"] == name and row["seed"] == seed and row["pilot"] is pilot and
              row["affinity"] == [core] and row["steps"] == (192 if pilot else 768), "identity")
        check(row["panels"] == PANELS and row["batches"] == (PILOT_BATCHES if pilot else BATCHES),
              "panel or batch mismatch")
        check((row.keys() & SCORES) == (set() if pilot else SCORES), "score fields")
        check(all(positive(row[k]) for k in SCORES if k in row), "invalid bpb")
        check(0 < row["flips"]["A"] <= row["flips"]["B"] and all(
            re.fullmatch("[0-9a-f]{64}", row["bits"][k]) for k in "AB"), "switch evidence")
    last = pair["start"]
    check(positive(last) and 0 < pair["end"]-last <= PAIR_TIMEOUT and
          0 < pair["cpu_s"] <= 2*ARM_CPU+1, "pair duration")
    for item, expected in zip(pair["blocks"], timeline(order, pilot), strict=True):
        check(item["event"] == expected and last <= item["start"] < item["end"] <= pair["end"],
              "block identity, order or overlap")
        check(positive(item["charged"]) and item["charged"] <= item["end"] - item["start"],
              "bad block timer")
        last = item["end"]


def validate(pairs, core, pilot):
    previous, initials = 0, set()
    for pair, (seed, order) in zip(pairs, PILOT if pilot else d.schedule(), strict=True):
        validate_pair(pair, seed, order, core, pilot)
        check(previous <= pair["start"], "pairs overlap")
        previous = pair["end"]
        key = pair["rows"][0]["initial"]
        check(key not in initials, "repeated initialization")
        initials.add(key)
    costs = {}
    for kind in ("train", "forward"):
        totals = [math.fsum(b["charged"] for p in pairs for b in p["blocks"]
                            if b["event"][:2] == [arm, kind]) for arm in d.ARMS]
        costs[kind] = ratio(totals[1], totals[0], kind)
    return costs


def projection(pairs, core):
    costs = validate(pairs, core, True)
    def padded(pair):
        train = math.fsum(b["end"] - b["start"] for b in pair["blocks"] if b["event"][1] == "train")
        return 1.35 * (max(pair["end"] - pair["start"], pair["cpu_s"]) + 3*train)
    seconds = math.ceil(max(map(padded, pairs)))
    total = 60 + len(d.SEEDS)*seconds
    peak = 128*MIB + 2*(max(r["peak_bytes"] for p in pairs for r in p["rows"]) + 64*MIB)
    check(seconds <= PAIR_TIMEOUT and total <= min(CPU, WALL) and peak < RAM,
          f"oversize projection {seconds} s/pair, {total} s, {peak} bytes")
    return dict(pair_s=seconds, cpu_s=total, cpu_hours=total/3600, wall_s=total,
                peak_bytes=peak, gpu=0, pilot_ratios=costs)


def reserve(cpu, wall):
    check(0 <= cpu <= CPU - 2*ARM_CPU - 5 and 0 <= wall <= WALL - PAIR_TIMEOUT - 5,
          "insufficient remaining budget")


def screen(pairs, core):
    costs = validate(pairs, core, False)
    return dict(costs=costs, **d.decide(r for p in pairs for r in p["rows"]))
