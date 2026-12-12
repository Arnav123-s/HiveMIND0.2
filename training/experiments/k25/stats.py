"""Reduce raw paired arms, checking evidence before any efficacy or cost verdict."""
from fractions import Fraction
import math
import re
from statistics import mean, stdev

from . import ARMS, CONTROLS, PROBE, SEEDS, TARGETS, require
from .meter import ARM_LIMIT, BYTE_LIMIT, CPU_LIMIT, SETUP_LIMIT, WALL_LIMIT


RETENTION = {**{f"BA_{c}": .030 if c == "S" else .010 for c in CONTROLS},
             **{f"forgetting_{c}": .010 for c in CONTROLS},
             **{f"relative_{c}": 0. for c in CONTROLS}}
RELEARNING = {**{f"return32_{c}": .010 for c in CONTROLS},
              **{f"recovery_{c}": .005 for c in CONTROLS}}
PLASTICITY = {f"{cell}_{metric}_{c}": floor for c in CONTROLS
              for cell in ("AA", "BB") for metric, floor in (("bpb", -.020), ("top1", -.005))}
LINES = {**RETENTION, **RELEARNING, **PLASTICITY}
# One-sided t(11). Keep the complete PASS intersection at .05 per line.
# For KILL, reserve .04 for the four BA comparisons and .01 for the
# remaining 26 distinct, nonconstant contrasts. No pilot-based selection.
LOWER_T = 1.795884818704044
PRIMARY = {f"BA_{c}" for c in CONTROLS}
# AA_R = AA_H = AA_T is audited in pair(). Their AA contrasts are constants,
# and their absolute forgetting contrasts are exactly the BA contrasts.
REDUNDANT = {f"{metric}_{c}" for c in "RH" for metric in ("AA_bpb", "AA_top1", "forgetting")}
SECONDARY = LINES.keys() - PRIMARY - REDUNDANT
PRIMARY_T, UPPER_T = 2.7180791838138627, 4.59656489954665
CELLS = {"A0", "B0", "A240", "AA", "AB", "BA", "BB"} | {f"return{i}" for i in PROBE}


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def sha(x):
    return isinstance(x, str) and bool(re.fullmatch("[0-9a-f]{64}", x))


def hits(panel):
    bits = panel["hits"]
    require(type(bits) is str and len(bits) == TARGETS // 4 and
            re.fullmatch("[0-9a-f]+", bits) and sha(panel["predictions"]), "bad predictions")
    correct = int(bits, 16)
    require(panel["n"] == TARGETS and finite(panel["top1"])
            and panel["top1"] == correct.bit_count() / TARGETS
            and finite(panel["bpb"]) and panel["bpb"] >= 0, "invalid panel")
    return correct


def recovery(p):
    return p["BA"]["bpb"] - mean(p[f"return{i}"]["bpb"] for i in PROBE)


def check_meter(m, *, arm):
    require(m["swap_bytes"] == 0 and type(m["peak_bytes"]) is int and m["peak_bytes"] > 0
            and finite(m["cpu_s"]) and 0 < m["cpu_s"] < (ARM_LIMIT if arm else CPU_LIMIT)
            and finite(m["wall_s"]) and 0 < m["wall_s"] < WALL_LIMIT, "invalid meter")


def pair(seed, arms, *, pilot):
    require(set(arms) == set(ARMS), "missing or unexpected arm")
    require(len({x["pid"] for x in arms.values()}) == len(ARMS), "reused worker")
    for key in ("init", "panels", "tape", "rng", "torch"):
        require(len({x[key] for x in arms.values()}) == 1, f"mismatched {key}")
    require(finite(arms["H"]["changed"]) and .95 <= arms["H"]["changed"] <= 1, "weak shuffle")
    scores, timing, peak = {}, {}, {}
    for c, x in arms.items():
        require(x["seed"] == seed and x["pilot"] is pilot and x["arm"] == c
                and x["targets"] == 458752, "mixed inputs")
        require(all(sha(x[k]) for k in ("init", "panels", "tape", "rng", "seam", "common",
                                         "trajectory", "after", "backbone_B", "final")), "bad digest")
        p = scores[c] = x["scores"]
        require(p.keys() == CELLS, "incomplete probes")
        for panel in p.values():
            hits(panel)
        require(all(p[k] == arms["S"]["scores"][k] for k in ("A0", "B0")), "initial scores")
        require([b["tick"] for b in x["bins"]] == list(range(16, 449, 16)) and
                all(finite(b["loss"]) and b["loss"] >= 0 and type(b["flips"]) is int
                    and b["flips"] >= 0 for b in x["bins"]) and
                sum(b["flips"] for b in x["bins"]) == x["flips"] > 0, "invalid trajectory")
        require((x["after"] == x["seam"]) == (c in "STF"), "missing or unexpected intervention")
        if c != "S":
            require(sha(x["retained_hash"]) and x["retained_hash"] == x["final_old_hash"]
                    and len(x["panel_hits"]) == 2 and all(type(n) is int and 0 < n <= 64 * 505
                                                         for n in x["panel_hits"]), "invalid retrieval")
            require(x["bank_bytes"] == 234881032 and 0 < x["entries"] <= 256 * 1010
                    and x["remaining"] == (0 if c == "R" else x["entries"])
                    and x["remaining"] < x["final_entries"] <= x["remaining"] + 192 * 1010,
                    "bad bank occupancy")
        check_meter(x["meter"], arm=True)
        peak[c] = x["meter"]["peak_bytes"]
        a, b, probe = x["train_ns"]
        f1, f2 = x["forward_ns"]
        require(all(type(v) is int and v > 0 for v in (a, b, probe, f1, f2, x["setup_ns"])),
                "invalid timer")
        timing[c] = dict(AB=a+b, B=b, total=a+b+probe, forward=f1+f2)
    for c in "RH":
        require(all(arms[c][key] == arms["T"][key] for key in
                    ("seam", "common", "entries", "trajectory")) and
                arms[c]["bins"][:16] == arms["T"]["bins"][:16] and
                all(scores[c][k] == scores["T"][k] for k in ("A240", "AA", "AB")),
                f"pre-seam divergence in {c}")
    for key in ("seam_keys", "final_keys"):
        require(sha(arms["T"][key]) and all(arms[c][key] == arms["T"][key] for c in "HF"),
                "mismatched keys")
    for c in "HF":
        require(all(arms["T"][k] == arms[c][k] for k in ("panel_hits", "entries", "final_entries")),
                "control changed access")
    require(len({arms[c]["common"] for c in "STF"}) == 3 and
            len({arms[c]["backbone_B"] for c in ARMS}) == len(ARMS), "inert training path")
    row = dict(seed=seed, timing=timing, peak=peak)
    if pilot:
        return row  # no pilot score participates in efficacy
    s, t = scores["S"], scores["T"]
    cohort = ~hits(s["A0"]) & hits(s["A240"]) & hits(s["AA"])
    acquired, lost = cohort.bit_count(), (cohort & ~hits(s["BA"])).bit_count()
    require(acquired >= 128 and lost >= 32 and 100 * lost >= 3 * acquired, "weak loss cohort")
    f = {c: p["BA"]["bpb"] - p["AA"]["bpb"] for c, p in scores.items()}
    require(f["S"] >= .03 * s["AA"]["bpb"], "weak relative stock forgetting")
    effects = {}
    for c in CONTROLS:
        p = scores[c]
        effects[f"BA_{c}"] = p["BA"]["bpb"] - t["BA"]["bpb"]
        effects[f"forgetting_{c}"] = effects[f"BA_{c}"] if c in "RH" else f[c] - f["T"]
        # 3% relative reduction without dividing by tiny or negative forgetting.
        effects[f"relative_{c}"] = .97 * f[c] - f["T"]
        effects[f"return32_{c}"] = p["return32"]["bpb"] - t["return32"]["bpb"]
        effects[f"recovery_{c}"] = recovery(t) - recovery(p)
        for k in ("AA", "BB"):
            effects[f"{k}_bpb_{c}"] = p[k]["bpb"] - t[k]["bpb"]
            effects[f"{k}_top1_{c}"] = t[k]["top1"] - p[k]["top1"]
    require(effects.keys() == LINES.keys() and all(map(finite, effects.values())), "bad effects")
    row.update(acquired=acquired, lost=lost, gain_a=s["A0"]["bpb"] - s["AA"]["bpb"],
               gain_b=s["AB"]["bpb"] - s["BB"]["bpb"], forgetting=f["S"], effects=effects)
    return row


def costs(rows):
    ratios, reasons = {}, []
    for clock in ("AB", "B", "total", "forward"):
        times = [(r["timing"]["T"][clock], r["timing"]["S"][clock]) for r in rows]
        pooled = Fraction(sum(t for t, _ in times), sum(s for _, s in times))
        paired = mean(Fraction(t, s) for t, s in times)
        ratios[clock] = dict(pooled=float(pooled), paired=float(paired))
        if max(pooled, paired) > Fraction(115, 100):
            reasons.append(f"{clock} exceeds 1.15x")
    for row in rows:
        if max(row["peak"].values()) >= BYTE_LIMIT:
            reasons.append(f"seed {row['seed']} memory")
    return ratios, reasons


def bounds(values, *, upper_t=UPPER_T):
    m, se = mean(values), stdev(values) / math.sqrt(len(values))
    lo, hi = m - LOWER_T * se, m + upper_t * se
    require(finite(lo) and finite(hi), "nonfinite bound")
    return dict(mean=m, se=se, lower=lo, upper=hi)


def decide(pairs, *, job, valid):
    """Recompute all contrasts from audited raw records. No pilot or subset verdict."""
    try:
        require(valid is True and len(pairs) == len(SEEDS) == 12 and len(LINES) == 36
                and len(PRIMARY) == 4 and len(SECONDARY) == 26,
                "invalid evidence or seed count")
        check_meter(job, arm=False)
        require(finite(job["setup_s"]) and 0 < job["setup_s"] < SETUP_LIMIT, "invalid setup")
        rows = [pair(seed, arms, pilot=False) for seed, arms in zip(SEEDS, pairs)]
        for key in ("gain_a", "gain_b"):
            require(mean(r[key] for r in rows) >= .05, f"weak stock {key}")
        require(bounds([r["forgetting"] for r in rows])["lower"] >= .030,
                "weak stock bpb forgetting")
        limits = {}
        for k, floor in LINES.items():
            primary = k in PRIMARY or k in ("forgetting_R", "forgetting_H")
            interval = bounds([r["effects"][k] for r in rows],
                              upper_t=PRIMARY_T if primary else UPPER_T)
            alpha = .01 if k in PRIMARY else .01 / 26 if k in SECONDARY else 0.
            limits[k] = dict(floor=floor, kill_alpha=alpha, **interval)
        ratios, reasons = costs(rows)
    except (KeyError, ValueError, TypeError, ArithmeticError, AttributeError, IndexError) as exc:
        return dict(overall="INCONCLUSIVE", valid=False, reasons=[str(exc)], bounds={})
    if job["peak_bytes"] >= BYTE_LIMIT:
        reasons.append("job peak reached 10 GB")
    result = dict(cost="KILL" if reasons else "PASS")
    for name, lines in (("retention", RETENTION), ("relearning", RELEARNING),
                        ("plasticity", PLASTICITY)):
        failed = [k for k in lines if k not in REDUNDANT and limits[k]["upper"] < lines[k]]
        reasons.extend(failed)
        passed = all(limits[k]["lower"] >= lines[k] for k in lines)
        result[name] = "KILL" if failed else "PASS" if passed else "INCONCLUSIVE"
    verdicts = set(result.values())
    overall = "KILL" if "KILL" in verdicts else "PASS" if verdicts == {"PASS"} else "INCONCLUSIVE"
    return dict(overall=overall, valid=True, reasons=reasons, bounds=limits, ratios=ratios, **result)
