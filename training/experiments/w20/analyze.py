"""Validate the paired CPU receipts and compute the fixed S-W20 contrasts."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean, stdev

from . import data
from .screen import ARMS, BASE, SEAM, SEEDS, STEPS, STRIDES, last_step, order, require

# Student quantiles for 16 preassigned seeds, not 32 independent observations.
T95, T975 = 1.7530503556925547, 2.131449545559323
FLOOR = 1e-5


def interval(values):
    values = list(values)
    require(len(values) == 16 and all(map(math.isfinite, values)), "invalid paired sample")
    mean, sd = fmean(values), stdev(values)
    se = sd / 4
    return dict(mean=mean, sd=sd, lower95=mean - T95 * se, upper95=mean + T95 * se,
                ci95=[mean - T975 * se, mean + T975 * se])


def performance(speed_lower, step_lower, wall_lower):
    return (speed_lower > 1.5 and step_lower > -0.015) or wall_lower > 0.010


def validate(rows, config, pilot, resources):
    require(config["base"] == BASE and config["archive"] == data.ARCHIVE_SHA
            and config["books"] == list(data.PREFIXES.values())
            and config["deterministic"] and config["threads"] == 1
            and len(config["affinity"]) == 1, "wrong baseline, data or CPU settings")
    require([r["seed"] for r in rows] == list(SEEDS), "incomplete or reordered seeds")
    require(resources["cpu_s"] < 3540 and not resources["swap_bytes"]
            and resources["sum_peak_bound_bytes"] < 1_000_000_000, "resource cap")
    for name in ARMS:
        arm = pilot["arms"][name]
        c = arm["checks"]
        require(c["cuts"] == 511 and c["stream_rows"] == 2 and c["stream_max_abs"] <= 1e-4
                and c["prefix_max_abs"] <= 1e-5 and c["row_max_abs"] == c["reload_max_abs"] == 0
                and arm["replay_exact"] and arm["projection_s"] <= 65, "pilot")
    for i, r in enumerate(rows):
        require(r["order"] == order(i) and set(r["arms"]) == set(ARMS), "incomplete arms")
        stock = r["arms"]["S"]
        for name, a in r["arms"].items():
            require(a["arm"] == name and a["seed"] == r["seed"], "mispairing")
            times = a["update_ns"]
            require(len(times) == len(a["losses"]) == STEPS and len(a["forward_ns"]) == 32
                    and min(times + a["forward_ns"]) > 0 and sum(times) == a["train_ns"]
                    and all(map(math.isfinite, a["losses"])), "timings or losses")
            require(all(len(a[k]) == 2 and all(0 < b < math.inf for b in a[k])
                        for k in ("before", "seam", "after")), "panels")
            require(a["peak_bytes"] - stock["peak_bytes"] <= 32 * 2**20
                    and a["peak_bytes"] < 1_000_000_000 and a["swap_bytes"] == 0
                    and a["cpu_s"] <= 65, "arm resource check")
            require(a["initial"]["shared"] == stock["initial"]["shared"]
                    and all(a[k]["rng"] == stock[k]["rng"] for k in ("initial", "final")),
                    "shared state mismatch")
            if name != "S":
                require(len(a["signal"]) == 2 and
                        all(abs(d["bpb"] - b) < 1e-5 and all(map(math.isfinite, d.values()))
                            for d, b in zip(a["signal"], a["after"])), "diagnostic score mismatch")
            if name.startswith("H"):
                require(0 < a["head_norm"] < math.inf, "untrained hostile")
            if not name.startswith("T"):
                continue
            require(a["parameters"] == stock["parameters"] and a["initial"] == stock["initial"],
                    "parameter or starting-state mismatch")
            w = r["wall"][name]
            cap = min(stock["train_ns"], a["train_ns"])
            require(w["budget_ns"] == cap, "wrong wall budget")
            for key in ("S", name):
                t, cut = r["arms"][key], w[key]
                k = last_step(t["update_ns"], cap)
                require(cut["steps"] == k > 0 and cut["used_ns"] == sum(t["update_ns"][:k])
                        and len(cut["bpb"]) == 2 and all(0 < b < math.inf for b in cut["bpb"]),
                        "unmatched wall checkpoint")
                if k == STEPS:
                    require(cut["model_sha256"] == t["final"]["model"]
                            and cut["bpb"] == t["after"], "terminal checkpoint mismatch")
    acquisition = fmean(r["arms"]["S"]["before"][0] - r["arms"]["S"]["seam"][0] for r in rows)
    transfer = fmean(r["arms"]["S"]["seam"][1] - r["arms"]["S"]["after"][1] for r in rows)
    require(min(acquisition, transfer) >= 0.05, "weak fixture")
    return dict(emma_gain=acquisition, kjv_gain=transfer)


def pair(row, stride):
    name, hostile = "T" + str(stride), "H" + str(stride)
    s, t, h = [row["arms"][key] for key in ("S", name, hostile)]
    w = row["wall"][name]
    out = dict(seed=row["seed"], stride=stride, order=" ".join(row["order"]),
               budget_s=w["budget_ns"] / 1e9)
    for key, a in zip("STH", (s, t, h)):
        out[key + "_s"] = a["train_ns"] / 1e9
        out[key + "_forward32_ms"] = sum(a["forward_ns"]) / 1e6
        out[key + "_peak_bytes"] = a["peak_bytes"]
        for panel, values in (("initial", a["before"]), ("seam", a["seam"]), ("step", a["after"])):
            out[f"{key}_{panel}_A"], out[f"{key}_{panel}_B"] = values
            out[f"{key}_{panel}"] = fmean(values)
        if key == "H":
            continue
        cut = w[a["arm"]]
        out[key + "_steps"] = cut["steps"]
        out[key + "_used_s"] = cut["used_ns"] / 1e9
        out[key + "_wall_A"], out[key + "_wall_B"] = cut["bpb"]
        out[key + "_wall"] = fmean(cut["bpb"])
    out["speed"] = out["S_s"] / out["T_s"]
    out["speed_margin_s"] = out["S_s"] - 1.5 * out["T_s"]
    out["forward_speed"] = out["S_forward32_ms"] / out["T_forward32_ms"]
    for suffix in ("", "_A", "_B"):
        for point in ("step", "wall"):
            col = point + suffix
            out[col + "_gain"] = out["S_" + col] - out["T_" + col]
        out["vs_H" + suffix] = out["H_step" + suffix] - out["T_step" + suffix]
    for key in t["signal"][0]:
        out[key] = fmean(d[key] for d in t["signal"])
    return out


def summary(rows, stride):
    pairs = [pair(row, stride) for row in rows]
    intervals = {key: interval(p[key] for p in pairs)
                 for key in pairs[0] if key not in ("seed", "stride", "order")}
    speed = performance(*(intervals[k]["lower95"] for k in ("speed", "step_gain", "wall_gain")))
    signal = [d for r in rows for d in r["arms"][f"T{stride}"]["signal"]]
    control = [d for r in rows for d in r["arms"][f"H{stride}"]["signal"]]
    minima = {key: min(d[key] for d in signal) for key in
              ("delta_min_row_rms", "residual_min_row_rms", "swap_delta_rms",
               "swap_effect_rms", "effect_rms")}
    null_max = max(d["residual_rms"] for d in control)
    passed_signal = min(minima.values()) > FLOOR and null_max < FLOOR
    return dict(pairs=len(pairs), training_ratio_sums=intervals["S_s"]["mean"] / intervals["T_s"]["mean"],
                forward_ratio_sums=intervals["S_forward32_ms"]["mean"] / intervals["T_forward32_ms"]["mean"],
                intervals=intervals, min_signal=minima, max_bias_residual=null_max,
                performance_pass=speed, noncollapse_pass=passed_signal,
                audit_utility_pass=intervals["vs_H_B"]["lower95"] >= 0.020)


def analyze(folder):
    def read(name):
        return json.loads((folder / name).read_text())

    rows = [json.loads(line) for line in (folder / "pairs.jsonl").read_text().splitlines()]
    fixture = validate(rows, read("config.json"), read("pilot.json"), read("resources.json"))
    result = {f"T{s}": summary(rows, s) for s in STRIDES}
    result.update(fixture=fixture, seeds=len(rows))
    with (folder / "paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pair(rows[0], STRIDES[0])))
        writer.writeheader()
        writer.writerows(pair(row, stride) for row in rows for stride in STRIDES)
    (folder / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    results = analyze(parser.parse_args().folder)
    for stride in STRIDES:
        result = results[f"T{stride}"]
        print("Stride", stride)
        for key in ("speed", "step_gain", "wall_gain", "vs_H_B", "swap_cost"):
            c = result["intervals"][key]
            print(f'  {key:<16} mean {c["mean"]:+.6f}   lower 95% {c["lower95"]:+.6f}')
        print("  Performance", result["performance_pass"], "Noncollapse", result["noncollapse_pass"])
