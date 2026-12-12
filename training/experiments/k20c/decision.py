"""Validate every wave, then make one paired observation per registered seed."""
from statistics import fmean

from ..k20b import data, lanes, pilot
from ..k20b.decision import (BATCHES, COST, GUARD, LINE, bounds, check,
                             costs, positive, sha, vector)
from .panels import PANEL_HASHES, SEEDS
from .worker import ARMS, FIXED_BITS, STEPS, WAITS, schedule

PRIMARY = ("gain_vs_bare", "gain_vs_fixed")
DISTANT_MIN = .015
ARM_SECONDS = 300


def validate_head(a):
    for k in ("initial_draw", "initial_head_bits", "final_head_bits", "extra_rng",
              "initial_scales", "final_scales", "snapshot"):
        check(sha(a[k]), "missing head digest")
    updates, scales = a["head_updates_by_step"], a["scale_updates_by_step"]
    check(len(updates) == STEPS and all(type(x) is int and 0 <= x <= 128**2 for x in updates)
          and type(a["head_updates"]) is int and sum(updates) == a["head_updates"] < a["clocks"]["flips"],
          "invalid switch history or no backbone learning")
    check(len(scales) == STEPS and all(len(pair) == 2 for pair in scales)
          and all(type(v) is int and 0 <= v <= 128 for pair in scales for v in pair)
          and type(a["scale_updates"]) is int and sum(map(sum, scales)) == a["scale_updates"],
          "invalid scale history")
    net = a["changes"]
    rows = a["alpha_changed"], a["beta_changed"]
    check(len(net) == 2 and all(type(x) is int and 0 <= x <= 8192 for x in net)
          and all(type(x) is int and 0 <= x <= 128 for x in rows), "invalid final head counts")
    if a["arm"] == "fixed":
        check(sum(updates) == 0 and a["initial_head_bits"] == a["final_head_bits"] == FIXED_BITS
              and net == [0, 0], "fixed switches moved or wrong match table")
        check(a["scale_updates"] == 0 and rows == (0, 0) and a["initial_scales"] == a["final_scales"],
              "fixed scales moved")
    else:
        check(a["initial_head_bits"] != a["final_head_bits"] and min(net) > 0
              and sum(updates) >= sum(net) and (sum(updates) - sum(net)) % 2 == 0,
              "invalid trained switch count")
        check(a["initial_scales"] != a["final_scales"]
              and all(0 < n <= sum(col) for n, col in zip(rows, zip(*scales), strict=True)),
              "untrained head rows")
        vector(a["distant_off"], len(a["b_c"]))
    if a["pilot"]:
        vector(a["shuffled"], len(a["b_c"]))


def validate_wave(wave, index, jobs, cpus, local):
    r = wave["resources"]
    workers = r["workers"]
    check(len(cpus) == len(set(cpus)) == len(workers) == len(wave["arms"]) == 2
          and workers[0]["physical_core"] != workers[1]["physical_core"], "physical core collision")
    check(positive(r["parent_peak_bytes"]) and r["peak_bytes"] < lanes.RAM
          and r["peak_bytes"] == r["parent_peak_bytes"] + sum(m["peak_bytes"] for m in workers)
          and r["swap_bytes"] == 0 and all(positive(r[k]) for k in ("wall_s", "cpu_s", "polls"))
          and sum(m["cpu_s"] for m in workers) <= r["cpu_s"] + 1e-6, "resource accounting")
    check(r["wall_s"] <= ARM_SECONDS, "per-arm wall budget exceeded")
    for j, (a, m) in enumerate(zip(wave["arms"], workers, strict=True)):
        lane = (index + j) % 2
        x, y = cpus[lane], cpus[1-lane]
        check(m["lane"] == lane and m["cpu"] == x and m["waits"] == WAITS
              and positive(m["peak_bytes"]) and m["swap_bytes"] == 0
              and positive(m["cpu_s"]) and m["cpu_s"] <= ARM_SECONDS, "invalid lane or CPU budget")
        if j == len(jobs):
            check(local and a == {"arm": "idle"}, "invalid pilot peer")
            continue
        seed, arm = jobs[j]
        check(type(a["seed"]) is int and a["seed"] == seed and a["arm"] == arm
              and a["pilot"] is local, "incorrect seed, arm or panel")
        check(a["placements"] == [x, y]*5+[x], "wrong crossover")
        check(a["capacity"] == (48 + (arm != "bare")) * 128**2, "wrong capacity")
        clocks = a["clocks"]
        check(all(type(clocks[k]) is int for k in ("step_n", "adam", "flips"))
              and clocks["step_n"] == clocks["adam"] == STEPS
              and 0 < clocks["flips"] <= STEPS * a["capacity"], "invalid update count")
        n = data.PILOT_ROWS if local else data.ROWS
        check(a["batches"] == BATCHES and a["panels"] == PANEL_HASHES[seed] and a["targets"] == 2*n*256
              and all(sha(a[k]) for k in ("initial", "rng", "final_bits")), "wrong data or digest")
        for k, size in (("step_ns", STEPS), ("losses", STEPS), ("forward_ns", 96),
                        ("a_after_a", n), ("a_after_b", n), ("a_after_b_off", n), ("b_c", 2*n)):
            vector(a[k], size)
        check(sum(a["step_ns"] + a["forward_ns"]) <= r["wall_s"] * 1e9
              and 0 < a["eval_cpu_s"] <= m["cpu_s"], "invalid timing")
        if arm == "bare":
            check(a["a_after_b_off"] == a["a_after_b"] and "initial_draw" not in a,
                  "bare head-off must be identity")
        else:
            validate_head(a)


def matched(waves, cpus, local):
    jobs = list(schedule(local))
    check(len(jobs) == len(waves), "incomplete run")
    seeds = (pilot.PILOT_SEED,) if local else SEEDS
    groups = {s: {} for s in seeds}
    for w, (index, assignments) in zip(waves, jobs, strict=True):
        validate_wave(w, index, assignments, cpus, local)
        for a in w["arms"][:len(assignments)]:
            groups[a["seed"]][a["arm"]] = a
    for group in groups.values():
        check(set(group) == set(ARMS), "incomplete triple")
        for field in ("initial", "rng"):
            check(len({a[field] for a in group.values()}) == 1, "unmatched " + field)
        f, t = group["fixed"], group["trained"]
        for field in ("initial_draw", "initial_scales", "extra_rng"):
            check(f[field] == t[field], "unmatched " + field)
        # The fixed table replaces the original draw before the first forward.
        check(f["initial_head_bits"] != t["initial_head_bits"], "expected distinct head tables")
    check(len({g["bare"]["initial"] for g in groups.values()}) == len(seeds), "repeated initial state")
    return list(groups.values())


def scores(a):
    n = len(a["a_after_a"])
    loss = fmean(a["b_c"])
    after_a, after_b = fmean(a["a_after_a"]), fmean(a["a_after_b"])
    result = dict(loss=loss, persuasion=fmean(a["b_c"][:n]), alice=fmean(a["b_c"][n:]),
                  emma_after_a=after_a, emma_after_b=after_b, forgetting=after_b-after_a,
                  emma_after_b_off=fmean(a["a_after_b_off"]))
    if a["arm"] == "trained":
        result["distant_off"] = fmean(a["distant_off"])
    if a["pilot"]:
        shuffled = loss if a["arm"] == "bare" else fmean(a["shuffled"])
        result.update(shuffled=shuffled, shuffle_cost=shuffled-loss)
    return result


def contrasts(bpb):
    bare, fixed, trained = (bpb[a] for a in ARMS)
    return dict(gain_vs_bare=bare["loss"]-trained["loss"],
                gain_vs_fixed=fixed["loss"]-trained["loss"],
                distant_off_cost=trained["distant_off"]-trained["loss"],
                emma_penalty_off=trained["emma_after_b_off"]-bare["emma_after_b_off"],
                emma_penalty_on=trained["emma_after_b"]-bare["emma_after_b"],
                excess_forgetting=trained["forgetting"]-bare["forgetting"])


def within_cost(step, forward):
    return all(positive(x) and x <= COST for x in
               (step["mean_ratio"], step["mean_of_ratios"], forward["mean_ratio"]))


def rule(intervals, step, forward):
    for k in (*PRIMARY, "distant_off_cost", "emma_penalty_off"):
        lo, hi = intervals[k]["lower"], intervals[k]["upper"]
        check(-float("inf") < lo <= hi < float("inf"), "invalid confidence bounds")
    # KILL takes precedence even if the other interval straddles the line.
    if any(intervals[k]["upper"] < LINE for k in PRIMARY):
        return "KILL"
    if any(intervals[k]["lower"] < LINE for k in PRIMARY):
        return "DROP_BOUND_CROSSES"
    if intervals["distant_off_cost"]["lower"] < DISTANT_MIN:
        return "DROP_ATTRIBUTION"
    if intervals["emma_penalty_off"]["upper"] > GUARD:
        return "DROP_GUARD"
    if not within_cost(step, forward):
        return "DROP_COST"
    return "PASS"


def summarize(waves, cpus, *, local):
    groups = matched(waves, cpus, local)
    rows = [{arm: scores(g[arm]) for arm in ARMS} for g in groups]
    deltas = [contrasts(bpb) for bpb in rows]
    # Reuse the checked K20b pooling over all 256 steps and 96 forwards per seed.
    def timing(base, treatment, field):
        return costs([dict(control=g[base], treatment=g[treatment]) for g in groups], field)
    result = {key: {f"{b}_vs_{a}": timing(a, b, field) for a, b in
                    (("bare", "trained"), ("bare", "fixed"), ("fixed", "trained"))}
              for key, field in (("step", "step_ns"), ("forward", "forward_ns"))}
    result.update(peak_bytes=max(w["resources"]["peak_bytes"] for w in waves),
                  cpu_s=sum(w["resources"]["cpu_s"] for w in waves),
                  wall_s=sum(w["resources"]["wall_s"] for w in waves),
                  fixed_updates=sum(g["fixed"]["head_updates"] for g in groups),
                  fixed_scale_updates=sum(g["fixed"]["scale_updates"] for g in groups))
    step, forward = (result[k]["trained_vs_bare"] for k in ("step", "forward"))
    if local:
        return dict(result, bpb=rows[0], contrasts=deltas[0], verdict="PILOT_ONLY",
                    pilot_cost_and_loss=within_cost(step, forward) and all(deltas[0][k] > 0 for k in PRIMARY))
    intervals = {k: bounds([d[k] for d in deltas]) for k in deltas[0]}
    means = {arm: {k: fmean(row[arm][k] for row in rows) for k in rows[0][arm]} for arm in ARMS}
    verdict = rule(intervals, step, forward)
    return dict(result, bpb=means, intervals=intervals, verdict=verdict,
                action="ADVANCE" if verdict == "PASS" else "STOP")
