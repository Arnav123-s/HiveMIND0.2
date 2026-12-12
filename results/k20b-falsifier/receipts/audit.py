"""Recalculate seed 977 from the raw rows and timings using only Python's standard library."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

here = Path(__file__).resolve().parent


def digest(v):
    return sha256(json.dumps(v, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def read(name):
    blob = json.loads((here / "pilot" / (name + ".json")).read_bytes())
    checksum = blob.pop("sha256")
    assert digest(blob) == checksum and blob["name"] == name
    return blob["body"], blob["plan"]


plan, key = read("plan")
p, k = read("falsifier")
s = json.loads((here / "summary.json").read_bytes())
assert key == k == digest(plan) == s["plan"]
f, t = p["control"], p["treatment"]
assert f["arm"] == "frozen" and t["arm"] == "trained"
assert f["seed"] == t["seed"] == plan["pilot_seed"] == 977
for field in ("initial", "initial_head", "initial_head_bits", "batches", "panels", "rng", "extra_rng"):
    assert f[field] == t[field]
assert f["losses"][0] == t["losses"][0]
assert f["head_changes_by_step"] == [0] * 256 and f["initial_head_bits"] == f["final_head_bits"]
assert t["initial_head_bits"] != t["final_head_bits"]
for a in (t, f):
    assert len(a["step_ns"]) == len(a["losses"]) == a["clocks"]["adam"] == a["clocks"]["step_n"] == 256
    assert a["alpha_changed"] and a["beta_changed"] and a["capacity"] == 802816
    assert a["targets"] == 8192 and len(a["b_c"]) == 32
    assert a["ablation"]["trained"] == a["b_c"]
    loss = mean(a["b_c"])
    print(a["arm"], "B+C", loss)
    assert loss == s["bpb"][a["arm"]]["loss"]
    for mode in ("near", "far_shuffle"):
        arr = a["ablation"]["trained_" + mode]
        assert len(arr) == 32
        if a is f:
            assert arr == a["ablation"]["reset_" + mode]
        cost = mean(arr) - loss
        print(mode, mean(arr), "cost", cost)
        assert cost == s["bpb"][a["arm"]]["near_cost" if mode == "near" else "shuffle_cost"]
gain = mean(f["b_c"]) - mean(t["b_c"])
assert gain == s["trained_gain"] == -s["trained_minus_frozen_loss"]
print("gain", gain, "signed loss delta", -gain)
for metric in ("step", "forward"):
    x, y = (a[metric + "_ns"] for a in (t, f))
    ratios = [sum(x)/sum(y), math.fsum(a/b for a, b in zip(x, y, strict=True)) / len(x), median(x)/median(y)]
    assert ratios == [s[metric][k] for k in ("mean_ratio", "mean_of_ratios", "median_ratio")]
    print(metric, "ratios", ratios)
r = p["resources"]
assert r["peak_bytes"] == r["parent_peak_bytes"] + r["treatment"]["peak_bytes"] + r["control"]["peak_bytes"]
assert r["peak_bytes"] < 10**10 and r["swap_bytes"] == 0
print("independent checks passed")
