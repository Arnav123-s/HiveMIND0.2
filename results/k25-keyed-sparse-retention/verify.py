"""Read-only receipt check. From repo root run python results/k25-keyed-sparse-retention/verify.py."""
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(name):
    return json.loads((HERE / name).read_text())


def check():
    if not __debug__:
        raise RuntimeError("receipt assertions require Python without -O")
    pre, pilot, arms = map(read, ("preflight.json", "report.json", "pilot-arms.json"))
    assert pre["mode"] == "PREFLIGHT" and pilot["mode"] == "PILOT" and "decision" not in pilot
    assert len(pre["source"]) == 16 and pre["source"] == pilot["source"]
    # The archived four-arm pilot predates the gated patch.
    for path, expected in pre["source"].items():
        original = subprocess.check_output(["git", "show", f"cce4b8fb9685aaed19dad84f08aefe07066e0d80:{path}"],
                                           cwd=ROOT)
        assert sha256(original).hexdigest() == expected, path
    for record, log in ((pre, "preflight.log"), (pilot, "pilot-preflight.log")):
        assert record["preflight"]["passed"] == 107 and not record["preflight"]["skipped"]
        assert (HERE / log).read_text().count(" PASSED") == 107
        assert record["job"]["peak_bytes"] < 10**10 and record["job"]["swap_bytes"] == 0
    assert set(arms) == set("STRH")
    for c, arm in arms.items():
        assert arm["seed"] == 4101 and arm["arm"] == c and arm["pilot"] is True
        assert arm["targets"] == 448 * 1024 and "scores" not in arm
        assert len(arm["probe_keys"]) == 11 and arm["meter"]["swap_bytes"] == 0
    for key in ("tape", "rng", "init", "panels"):
        assert len({a[key] for a in arms.values()}) == 1
    for key in ("seam", "trajectory", "common", "entries"):
        assert len({arms[c][key] for c in "TRH"}) == 1
    assert len({arms[c]["backbone_B"] for c in arms}) == 4
    assert arms["H"]["changed"] >= .95 and arms["R"]["remaining"] == 0
    for c in "TH":
        assert arms[c]["remaining"] == arms[c]["entries"]
        assert arms[c]["retained_hash"] == arms[c]["final_old_hash"]
        assert arms[c]["panel_hits"] == arms["T"]["panel_hits"]
        assert arms[c]["bins"][:16] == arms["R"]["bins"][:16]

    sizing = pilot["pilot"]
    assert sizing["caps"] == dict(cpu_s=10800, wall_s=12600, setup=1500,
                                  arm_S=240, arm_T=240, arm_R=240, arm_H=240)
    for k in ("cpu_s", "wall_s"):
        base = sizing["projected"]["setup"] if k == "cpu_s" else pilot["job"][k]
        assert math.isclose(sizing["projected"][k], base + 1.1 * 12 * sizing["measured"][k] + 1,
                            abs_tol=.1)
        assert sizing["measured"][k] >= sum(a["meter"][k] for a in arms.values())
    for c, x in arms.items():
        cpu = x["meter"]["cpu_s"]
        budget = 1.35 * max(cpu, cpu - x["update_cpu_s"] + 7 * x["first64_cpu_s"])
        assert math.isclose(sizing["projected"]["arm_" + c], budget)
    for key, cap in sizing["caps"].items():
        ratio = cap / sizing["projected"][key]
        assert ratio > 2.2 and math.isclose(ratio, sizing["headroom"][key]), key

    def times(x):
        a, b, probe = x["train_ns"]
        return dict(AB=a+b, total=a+b+probe, B=b, forward=sum(x["forward_ns"]))

    for key, t in times(arms["T"]).items():
        s = times(arms["S"])[key]
        assert 0 < 100 * t <= 115 * s, key
        assert all(math.isclose(t/s, r) for r in sizing["ratios"][key].values())
    assert sizing["eligible"] and sizing["local_margin_ok"] and not sizing["blocked"]
    print("Verified source, both preflights, paired pilot, cost ratios and all seven margins.")

    gated = read("gated/report.json")
    assert gated["mode"] == "PREFLIGHT" and "decision" not in gated
    assert pre["source"].keys() <= gated["source"].keys()
    for path, expected in gated["source"].items():
        assert sha256((ROOT / path).read_bytes()).hexdigest() == expected, path

    def passed(log):
        return {line.split()[0] for line in (HERE / log).read_text().splitlines()
                if line.startswith("tests/test_k25_") and " PASSED" in line}

    old, new = passed("preflight.log"), passed("gated/preflight.log")
    assert len(old) == 107 and old <= new
    assert len(new) == gated["preflight"]["passed"] == 116 and gated["preflight"]["skipped"] == 0
    timing = read("gated/timing.json")
    assert timing["eligible"] and timing["ratios"] == gated["preflight"]["high_load"]
    assert min(timing["rows"]) >= 9_700_000 and max(timing["rows"]) <= 10_000_000
    assert all(max(r["pooled"], r["paired"]) <= 1.15 for r in timing["ratios"].values())
    print("Verified gated source, all 107 original cases, 9 additions and high-load timing.")


if __name__ == "__main__":
    check()
