"""Paired seed reduction. Validity precedes every effect and product decision."""
import math
from statistics import mean, stdev

from . import ARMS, CONTROLS, PROBE, SEEDS, TARGETS, require
from .meter import BYTE_LIMIT, CPU_LIMIT

RELEARNING = "RHS"
RETENTION = {**{f"BA_{c}": .030 if c == "S" else .010 for c in CONTROLS},
             "forgetting_S": .010, "forgetting_R": .010,
             **{f"return32_{c}": .010 for c in RELEARNING},
             **{f"recovery_{c}": .005 for c in RELEARNING}}
PLASTICITY = {f"{cell}_{metric}_{c}": floor for c in CONTROLS
              for cell in ("AA", "BB") for metric, floor in (("bpb", -.020), ("top1", -.005))}
LINES = {**RETENTION, **PLASTICITY}
# Student t(11) inverse survival probabilities .05 and .05/28. Only KILL is a union.
LOWER_T, UPPER_T = 1.795884818704044, 3.6886695713736377
CELLS = {"A0", "B0", "A240", "AA", "AB", "BA", "BB"} | {f"return{i}" for i in PROBE}


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def hits(panel):
    bits = panel["hits"]
    require(type(bits) is str and len(bits) == TARGETS // 4 and
            all(c in "0123456789abcdef" for c in bits), "bad hit vector")
    correct = int(bits, 16)
    require(panel["n"] == TARGETS and panel["top1"] == correct.bit_count() / TARGETS
            and finite(panel["bpb"]) and panel["bpb"] >= 0, "invalid panel")
    return correct


def recovery(panels):
    """Early progress relative to *this arm's own* post-B starting point."""
    return panels["BA"]["bpb"] - mean(panels[f"return{i}"]["bpb"] for i in PROBE)


def pair(seed, arms, *, pilot):
    require(set(arms) == set(ARMS), "missing or unexpected arm")
    require(len({x["pid"] for x in arms.values()}) == len(ARMS), "reused worker")
    for key in ("init", "panels", "tape", "fast_rng", "torch"):
        require(len({x[key] for x in arms.values()}) == 1, f"mismatched {key}")
    require(len({arms[c]["slow_rng"] for c in "TMRH"}) == 1, "slow RNG drift")
    require(.25 <= arms["H"]["changed"] <= 1, "invalid shuffle")
    scores, timing, peak = {}, {}, {}
    for c, x in arms.items():
        require(x["seed"] == seed and x["pilot"] is pilot and x["arm"] == c, "mixed inputs")
        p = scores[c] = x["scores"]
        require(p.keys() == CELLS, "incomplete probes")
        for panel in p.values():
            hits(panel)
        require(all(p[k] == arms["S"]["scores"][k] for k in ("A0", "B0")), "initial scores")
        require([b["tick"] for b in x["bins"]] == list(range(16, 449, 16)) and
                all(finite(b["loss"]) and b["loss"] >= 0 and type(b["flips"]) is int
                    and b["flips"] >= 0 for b in x["bins"]) and
                sum(b["flips"] for b in x["bins"]) == x["flips"] > 0, "invalid trajectory")
        require(x["state_bytes"] == arms["S"]["state_bytes"] + (0 if c == "S" else 294912),
                "unexpected state")
        metrics = x["meter"]
        require(metrics["swap_bytes"] == 0 and all(finite(metrics[k]) and metrics[k] > 0
                for k in ("cpu_s", "wall_s", "peak_bytes")), "invalid meter")
        peak[c] = metrics["peak_bytes"]
        a, b, probe = x["train_ns"]
        require(all(type(v) is int and v > 0 for v in (a, b, probe, x["forward_ns"], x["setup_ns"])),
                "invalid timer")
        timing[c] = dict(AB=a+b, B=b, total=a+b+probe, forward=x["forward_ns"])
    for c in "RH":
        require(arms[c]["seam"] == arms["T"]["seam"] and
                arms[c]["bins"][:16] == arms["T"]["bins"][:16] and
                all(scores[c][k] == scores["T"][k] for k in ("A240", "AA", "AB")),
                f"pre-seam divergence in {c}")
    row = dict(seed=seed, pilot=pilot, timing=timing, peak=peak)
    if pilot:
        return row  # Never reduce pilot panels into efficacy evidence.

    s, t = scores["S"], scores["T"]
    cohort = ~hits(s["A0"]) & hits(s["A240"]) & hits(s["AA"])
    f = {c: p["BA"]["bpb"] - p["AA"]["bpb"] for c, p in scores.items()}
    effects = {f"BA_{c}": scores[c]["BA"]["bpb"] - t["BA"]["bpb"] for c in CONTROLS}
    effects.update(forgetting_S=f["S"] - f["T"], forgetting_R=f["R"] - f["T"])
    progress = recovery(t)
    for c in RELEARNING:
        effects[f"return32_{c}"] = scores[c]["return32"]["bpb"] - t["return32"]["bpb"]
        effects[f"recovery_{c}"] = progress - recovery(scores[c])
    for c in CONTROLS:
        for k in ("AA", "BB"):
            effects[f"{k}_bpb_{c}"] = scores[c][k]["bpb"] - t[k]["bpb"]
            effects[f"{k}_top1_{c}"] = t[k]["top1"] - scores[c][k]["top1"]
    row.update(acquired=cohort.bit_count(), lost=(cohort & ~hits(s["BA"])).bit_count(),
               gain_a=s["A0"]["bpb"] - s["AA"]["bpb"], gain_b=s["AB"]["bpb"] - s["BB"]["bpb"],
               forgetting=f["S"], tenfold=.1 * f["S"] - f["T"], effects=effects)
    return row


def costs(rows):
    ratios, reasons = {}, []
    for clock in ("AB", "B", "total", "forward"):
        t, s = (sum(row["timing"][c][clock] for row in rows) for c in "TS")
        ratios[clock] = t / s
        if clock != "forward" and 100 * t > 115 * s:
            reasons.append(f"training {clock} exceeds 1.15x")
    for row in rows:
        for c, peak in row["peak"].items():
            if peak >= BYTE_LIMIT or peak - row["peak"]["S"] > 32 * 2**20:
                reasons.append(f"seed {row['seed']} {c} memory")
    return ratios, reasons


def bounds(values):
    m, se = mean(values), stdev(values) / math.sqrt(len(SEEDS))
    lo, hi = m - LOWER_T * se, m + UPPER_T * se
    require(finite(lo) and finite(hi), "nonfinite bound")
    return dict(mean=m, se=se, lower=lo, upper=hi)


def validate(rows, job):
    require(tuple(row["seed"] for row in rows) == SEEDS and len(LINES) == 28, "incomplete seed sequence")
    require(job["swap_bytes"] == 0 and type(job["peak_bytes"]) is int and job["peak_bytes"] > 0
            and finite(job["cpu_s"]) and 0 < job["cpu_s"] < CPU_LIMIT, "invalid job meter")
    for row in rows:
        require(row["pilot"] is False, "pilot in screen")
        a, lost = row["acquired"], row["lost"]
        require(type(a) is int and type(lost) is int and 128 <= a <= TARGETS and
                32 <= lost <= a and 100 * lost >= 3 * a, "weak stock forgetting cohort")
        require(row["effects"].keys() == LINES.keys() and
                all(finite(v) for v in row["effects"].values()) and
                all(finite(row[k]) for k in ("gain_a", "gain_b", "forgetting", "tenfold")),
                "missing or invalid effects")
        require(set(row["peak"]) == set(row["timing"]) == set(ARMS), "missing costs")
        for c in ARMS:
            times = row["timing"][c]
            require(set(times) == {"AB", "B", "total", "forward"} and
                    all(type(t) is int and t > 0 for t in (*times.values(), row["peak"][c]))
                    and times["total"] > times["AB"] > times["B"], "bad timer or peak")
    for key in ("gain_a", "gain_b"):
        require(mean(r[key] for r in rows) >= .05, f"weak stock {key}")
    require(bounds([r["forgetting"] for r in rows])["lower"] >= .030, "weak stock bpb forgetting")


def decide(rows, *, job, valid):
    """No effect or cost verdict until the entire audited experiment qualifies."""
    try:
        require(valid is True, "failed integrity check")
        validate(rows, job)
        limits = {k: dict(floor=v, **bounds([r["effects"][k] for r in rows]))
                  for k, v in LINES.items()}
        tenfold = bounds([r["tenfold"] for r in rows])["lower"]
        ratios, reasons = costs(rows)
    except (KeyError, ValueError, TypeError, ArithmeticError, AttributeError) as exc:
        return dict(overall="INCONCLUSIVE", valid=False, reasons=[str(exc)], bounds={})

    if job["peak_bytes"] >= BYTE_LIMIT:
        reasons.append("job peak reached 10 GB")
    cost = "KILL" if reasons else "PASS"

    def family(lines):
        failed = [k for k in lines if limits[k]["upper"] < lines[k]]
        if failed:
            reasons.extend(failed)
            return "KILL"
        return "PASS" if all(limits[k]["lower"] >= lines[k] for k in lines) else "INCONCLUSIVE"

    retention, plasticity = family(RETENTION), family(PLASTICITY)
    verdicts = {retention, plasticity, cost}
    overall = "KILL" if "KILL" in verdicts else "PASS" if verdicts == {"PASS"} else "INCONCLUSIVE"
    return dict(overall=overall, valid=True, retention=retention, plasticity=plasticity,
                cost=cost, reasons=reasons, bounds=limits, ratios=ratios, tenfold_lower=tenfold)
