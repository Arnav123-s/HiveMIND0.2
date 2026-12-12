"""Independent standard-library readback of the K20c pilot. Run beside the receipts."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
assert __debug__, "run with assertions enabled"


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def read(name, pin=None, folder=ROOT):
    payload = json.loads((folder / (name + ".json")).read_bytes())
    checksum = payload.pop("sha256")
    assert checksum == digest(payload) and payload["name"] == name
    assert payload["plan"] == (pin or digest(payload["body"]))
    return payload["body"]


plan = read("plan")
pin = digest(plan)
spec = plan["protocol"]
assert spec["pilot_seed"] == 977 and 977 not in spec["seeds"] and len(spec["seeds"]) == 32
assert spec["base"] == "3dfea6b250ddceae01127f0c8f2e57677fbadfcb"
assert spec["threshold"] == .03 and spec["emma_after_b_upper"] == .02
assert spec["forgetting"] == "diagnostic" and spec["mean_step_cap"] == 1.08
tests = read("preflight", pin)["tests"]
xml = (ROOT / "preflight.xml").read_bytes()
assert tests["sha256"] == hashlib.sha256(xml).hexdigest()
cases = ET.fromstring(xml).findall(".//testcase")
assert len(cases) == tests["passed"] and all(not any(
    case.find(tag) is not None for tag in ("error", "failure", "skipped")) for case in cases)
assert any(c.get("name") == "test_frozen_zero_updates_full_run" for c in cases)
print("Preflight", len(cases), "passed, no skips")
scale_root = ROOT / "scale"
scale_pin = digest(read("plan", folder=scale_root))
scale = read("scale", scale_pin, scale_root)
native = read("native", scale_pin, scale_root)
assert scale["treatment"]["files"] == native["hashes"] and native["bit_exact_rows"] == 512
assert native["max_abs_logit"] <= .05 and native["gap_bpb"] <= .0005
assert scale["resources"]["peak_bytes"] < 10**10
waves = read("pilot", pin)
summary = json.loads((ROOT / "summary.json").read_bytes())
assert summary["plan"] == pin and "screen" not in summary
s = summary["pilot"]
assert s["verdict"] == "PILOT_ONLY" and len(waves) == 2
arms = {a["arm"]: a for w in waves for a in w["arms"]}
assert arms.pop("idle") == {"arm": "idle"} and set(arms) == {"bare", "frozen", "trained"}
b, f, t = (arms[k] for k in ("bare", "frozen", "trained"))
for field in ("initial", "batches", "panels", "rng"):
    assert b[field] == f[field] == t[field]
for field in ("initial_head", "initial_head_bits", "extra_rng"):
    assert f[field] == t[field]
assert f["losses"][0] == t["losses"][0]
assert f["head_updates_by_step"] == [0]*256 and f["initial_head_bits"] == f["final_head_bits"]
assert f["head_updates"] == s["frozen_updates"] == 0
assert sum(t["head_updates_by_step"]) == t["head_updates"] > 0
assert b["capacity"] == 786432 and f["capacity"] == t["capacity"] == 802816
for a in (f, t):
    assert a["alpha_changed"] and a["beta_changed"]
    assert a["ablation"]["trained"] == a["b_c"]
    assert a["shuffled"] == a["ablation"]["trained_far_shuffle"]
assert f["ablation"]["reset_far_shuffle"] == f["shuffled"] and b["b_c"] == b["shuffled"]
losses, costs = {}, {}
for label, a in arms.items():
    assert a["seed"] == 977 and a["pilot"] and a["targets"] == 8192
    assert a["clocks"]["step_n"] == a["clocks"]["adam"] == len(a["losses"]) == 256
    assert len(a["step_ns"]) == 256 and len(a["forward_ns"]) == 96
    assert len(a["b_c"]) == len(a["shuffled"]) == 32
    score = s["bpb"][label]
    losses[label] = mean(a["b_c"])
    costs[label] = mean(a["shuffled"]) - losses[label]
    assert losses[label] == score["loss"] and costs[label] == score["shuffle_cost"]
    assert mean(a["a_after_b"]) == score["emma_after_b"]
    print(label, "loss", losses[label], "shuffle cost", costs[label])
for arm in ("bare", "frozen"):
    gain = losses[arm] - losses["trained"]
    assert gain == s["contrasts"]["gain_vs_" + arm]
    print("trained gain vs", arm, gain)
assert costs["trained"] - costs["frozen"] == s["contrasts"]["shuffle_advantage"]
assert mean(t["a_after_b"]) - mean(b["a_after_b"]) == s["contrasts"]["emma_penalty"]
for field in ("step", "forward"):
    for n, d in (("trained", "bare"), ("trained", "frozen"), ("frozen", "bare")):
        x, y = [arms[k][field+"_ns"] for k in (n, d)]
        values = s[field][n+"_vs_"+d]
        assert sum(x)/sum(y) == values["mean_ratio"]
        assert median(x)/median(y) == values["median_ratio"]
        assert math.fsum(a/b for a,b in zip(x,y,strict=True))/len(x) == values["mean_of_ratios"]
        print(field, n, "/", d, "ratio", values["mean_ratio"])
for w in waves:
    r = w["resources"]
    assert r["peak_bytes"] == r["parent_peak_bytes"] + sum(m["peak_bytes"] for m in r["workers"])
    assert r["peak_bytes"] < 10**10 and r["swap_bytes"] == 0
    assert all(m["waits"] == 387 for m in r["workers"])
assert max(w["resources"]["peak_bytes"] for w in waves) == s["peak_bytes"]
print("Peak bytes", s["peak_bytes"])
pair, frozen = [w["resources"] for w in waves]
extra = 5*(b["eval_cpu_s"]+t["eval_cpu_s"])
extra_f = 5*f["eval_cpu_s"]
pair_wall, frozen_wall = pair["wall_s"]+extra, frozen["wall_s"]+2*extra_f
wall = 60 + 2.5*(32*pair_wall + 16*frozen_wall)
cpu = 60 + 2.5*32*(pair["cpu_s"]+extra + frozen["cpu_s"]+extra_f)
assert math.isclose(wall, summary["projected_2x"]["wall_s"], rel_tol=1e-13)
assert math.isclose(cpu, summary["projected_2x"]["cpu_s"], rel_tol=1e-13)
assert spec["limits"] == summary["limits"] == dict(wall_s=15000, cpu_s=30000, arm_s=300)
assert all(summary["projected_2x"][k] <= v for k,v in spec["limits"].items())
print("2x host projection", summary["projected_2x"])
print("Independent pilot checks passed")
