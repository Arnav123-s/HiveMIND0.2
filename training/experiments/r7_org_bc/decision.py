"""Frozen calibration and single-look decision logic; no trainer imports."""
from fractions import Fraction
from math import isfinite, sqrt
from statistics import mean, median, stdev

from .protocol import (A_MIN_PP, ANALYSIS_RESERVE_SECONDS, ARMS, ARM_WALL_SECONDS,
                       ASSESS_ROWS, CHECKPOINTS, LEARN_GAIN_PP, LEARN_MAX_PP,
                       LEARN_MIN_PP, LEARNABILITY_REQUIRED, PHASES,
                       PILOT_EIGHT_ARM_SECONDS, PILOT_SECONDS, PILOT_SEED,
                       PRIMARY_GAIN_PP, RETENTION_ENDPOINTS, RETENTION_MARGIN_PP,
                       RSS_LIMIT_BYTES, SEEDS_6, SEEDS_8, T_CRITICAL_95,
                       TIME_RATIO_LIMIT, TOTAL_SECONDS, TRAIN_ROWS, VOTE_BUDGET)

CAP_BREACHES = ("arm_time_limit", "arm_rss_limit")


def pp(score, total):
    """Unrounded percentage points from integer counts (exact at gate edges)."""
    correct, observed_total = score["correct"], score["total"]
    assert type(correct) is int and type(observed_total) is int
    assert observed_total == total and 0 <= correct <= total
    return Fraction(100 * correct, total)


def checkpoint(result, phase, row, target):
    return result["phases"][phase]["checkpoints"][str(row)][target]


def learning_gate(result):
    a = pp(result["A_end"], ASSESS_ROWS)
    b0 = pp(checkpoint(result, "B", 0, "B-exception"), 60)
    b1 = pp(checkpoint(result, "B", TRAIN_ROWS, "B-exception"), 60)
    c0 = pp(checkpoint(result, "C", 0, "C"), ASSESS_ROWS)
    c1 = pp(checkpoint(result, "C", TRAIN_ROWS, "C"), ASSESS_ROWS)
    checks = {"A_end_at_least_60": a >= A_MIN_PP,
              "B_exception_in_band": LEARN_MIN_PP <= b1 <= LEARN_MAX_PP,
              "C_in_band": LEARN_MIN_PP <= c1 <= LEARN_MAX_PP,
              "B_exception_gain_at_least_5": b1 - b0 >= LEARN_GAIN_PP,
              "C_gain_at_least_5": c1 - c0 >= LEARN_GAIN_PP}
    return {"pass": all(checks.values()), "checks": checks, "A_end_pp": float(a),
            "B_exception_start_pp": float(b0), "B_exception_end_pp": float(b1),
            "C_start_pp": float(c0), "C_end_pp": float(c1)}


def metrics(result):
    """One number per seed per metric; checkpoints are NOT independent units."""
    for phase in ("B", "C"):
        log = result["phases"][phase]
        assert log["complete"] and log["rows_processed"] == TRAIN_ROWS
        assert set(log["checkpoints"]) == {"0", *(str(row) for row in CHECKPOINTS)}
    b = mean(pp(checkpoint(result, "B", row, "B-exception"), 60) for row in CHECKPOINTS)
    c = mean(pp(checkpoint(result, "C", row, "C"), ASSESS_ROWS) for row in CHECKPOINTS)
    return {"primary": (b + c) / 2, "B_exception": b, "C": c,
            **{endpoint: pp(result["retention"][endpoint], ASSESS_ROWS) for endpoint in RETENTION_ENDPOINTS}}


def paired_interval(seeds, differences):
    assert tuple(seeds) in (SEEDS_6, SEEDS_8)
    assert len(differences) == len(seeds)
    n = len(seeds)
    mu, sd = float(mean(differences)), stdev(differences)
    half_width = T_CRITICAL_95[n] * sd / sqrt(n)
    return {"n": n, "df": n - 1, "mean_pp": mu, "sample_sd_pp": sd,
            "lower_pp": mu - half_width, "upper_pp": mu + half_width,
            "differences_pp": {str(seed): float(delta) for seed, delta in zip(seeds, differences)}}


def inside_limits(entry):
    wall, peak, training = (entry.get(k) for k in ("charged_wall_seconds", "peak_rss_bytes", "charged_training_seconds"))
    return (entry.get("status") == "complete" and isinstance(entry.get("result"), dict)
            and entry["result"].get("complete") is True
            and all(isinstance(value, (int, float)) and isfinite(value) for value in (wall, peak, training))
            and 0 < wall <= ARM_WALL_SECONDS and 0 < peak < RSS_LIMIT_BYTES and 0 < training <= wall)


def digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def seed_validity(record):
    """Verify hashes even on aborted P runs, using their pre-training ready record.

    Only complete, within-limit R and H and either complete P or a *logged*
    P cap breach are admissible. An unknown error is not a resource kill.
    """
    seed = record["seed"]
    issues, missing, p_breaches = [], [], []
    prefix_entry = record.get("A", {})
    prefix = prefix_entry.get("result") or {}
    expected = prefix.get("provenance") or {}
    splits = expected.get("split_sha256", {})
    hashes_ok = (expected.get("seed") == seed and digest(expected.get("data_sha256"))
                 and digest(expected.get("a_state_sha256"))
                 and set(splits) == {f"{p}/{s}" for p in PHASES for s in ("train", "guard", "test")}
                 and all(digest(value) for value in splits.values()))
    if not inside_limits(prefix_entry) or not hashes_ok or prefix.get("seed") != seed or prefix.get("arm") != "A":
        issues.append("common A prefix missing, invalid or over limit")
        hashes_ok = False
    learnability = {"pass": False, "checks": {}, "reason": "R unavailable"}
    values = {}
    for arm in ARMS:
        entry = record.get("arms", {}).get(arm, {})
        result = entry.get("result") or {}
        ready = entry.get("ready") or {}
        matched = (hashes_ok and ready.get("seed") == seed and ready.get("arm") == arm
                   and ready.get("provenance") == expected)
        if result:
            matched = (matched and result.get("seed") == seed and result.get("arm") == arm
                       and result.get("provenance") == expected and result.get("A_end") == prefix.get("A_end")
                       and result.get("switches", [])[:len(prefix.get("switches", []))] == prefix.get("switches"))
        if not matched:
            issues.append(f"{arm}: A-state or split pairing not verified")
        complete = inside_limits(entry)
        if not complete:
            missing.append(arm)
            status = entry.get("status", "not_started")
            logged_breach = (
                status == "arm_time_limit" and entry.get("charged_wall_seconds", 0) > ARM_WALL_SECONDS
                or status == "arm_rss_limit" and entry.get("peak_rss_bytes", 0) >= RSS_LIMIT_BYTES
            )
            if arm == "P" and status in CAP_BREACHES and logged_breach and matched:
                p_breaches.append(status)
            else:
                issues.append(f"{arm}: {status} (not an admissible P-only cap breach)")
            continue
        try:
            assert 0 <= result["votes_total"] <= VOTE_BUDGET
            assert result["votes_total"] == len(result["switches"])
            values[arm] = metrics(result)
            if arm == "R":
                learnability = learning_gate(result)
        except (AssertionError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            issues.append(f"{arm}: invalid or incomplete measurements ({type(exc).__name__}: {exc})")
    return {"seed": seed, "issues": issues, "pairing_valid": not any("pairing" in i or "prefix" in i for i in issues),
            "missing_arms": missing, "P_cap_breaches": p_breaches,
            "R_learnability": learnability}, values


def choose_grid(pilot, elapsed_seconds):
    """The pilot selects n, never an accuracy comparison or replacement seed."""
    assert pilot["seed"] == PILOT_SEED
    validity, _ = seed_validity(pilot)
    answer = {"pilot_seed": PILOT_SEED, "excluded_from_main": True, "elapsed_seconds": elapsed_seconds,
              "validity": validity, "selected_seeds": [], "projected_seconds": {}}
    if (elapsed_seconds > PILOT_SECONDS or validity["issues"] or validity["missing_arms"]
            or not validity["R_learnability"]["pass"]):
        answer["reason"] = "Pilot incomplete, outside its caps, unpaired, or R failed learnability"
        return answer
    max_wall = max(pilot["arms"][arm]["charged_wall_seconds"] for arm in ARMS)
    answer["charged_arm_wall_seconds"] = {arm: pilot["arms"][arm]["charged_wall_seconds"] for arm in ARMS}
    answer["max_charged_wall_seconds"] = max_wall
    # Conservative projection: charge the common A prefix three times, use the
    # slowest measured arm for every future arm, and reserve 60 s for analysis.
    projections = {n: elapsed_seconds + n * len(ARMS) * max_wall + ANALYSIS_RESERVE_SECONDS for n in (6, 8)}
    answer["projected_seconds"] = {str(n): value for n, value in projections.items()}
    if max_wall <= PILOT_EIGHT_ARM_SECONDS and projections[8] <= TOTAL_SECONDS:
        answer.update(selected_seeds=list(SEEDS_8), reason="Eight-seed grid fits the frozen pilot gate")
    elif projections[6] <= TOTAL_SECONDS:
        answer.update(selected_seeds=list(SEEDS_6), reason="Six-seed fallback fits the frozen pilot gate")
    else:
        answer["reason"] = "Neither frozen grid fits the remaining budget"
    return answer


def decide(seeds, records, overall_exhausted=False):
    """Exactly one look; never drop a learnability failure or use a partial CI."""
    seeds = tuple(seeds)
    assert seeds in (SEEDS_6, SEEDS_8)
    assert tuple(record["seed"] for record in records) == seeds
    audits, values = [], {}
    for record in records:
        audit, per_arm = seed_validity(record)
        audits.append(audit)
        values[record["seed"]] = per_arm
    required = LEARNABILITY_REQUIRED[len(seeds)]
    passed = sum(audit["R_learnability"]["pass"] for audit in audits)
    missing = [{"seed": a["seed"], "arms": a["missing_arms"]} for a in audits if a["missing_arms"]]
    out = {"verdict": "UNRESOLVED", "n": len(seeds), "df": len(seeds) - 1, "seeds": list(seeds),
           "validity": {"random_passed": passed, "random_required": required, "all_seed_audits": audits,
                        "overall_budget_exhausted": overall_exhausted}, "missing_pairs": missing,
           "comparisons": {}, "reasons": []}
    # These validity checks always precede a performance or resource verdict.
    reasons = [f"seed {a['seed']}: {issue}" for a in audits for issue in a["issues"]]
    if overall_exhausted:
        reasons.append("Overall budget exhausted")
    if passed < required:
        reasons.append(f"Random learnability: {passed}/{len(seeds)}, required {required}/{len(seeds)}")
    if reasons:
        out["reasons"] = reasons
        return out
    resource_kills = [f"seed {a['seed']}: P-only {breach}" for a in audits for breach in a["P_cap_breaches"]]
    if resource_kills:
        out.update(verdict="KILL", reasons=resource_kills)
        return out  # No intervals on a subset after an incomplete P run.
    if missing or any(set(values[s]) != set(ARMS) for s in seeds):
        out["reasons"] = ["Incomplete pairing"]
        return out

    kills, pass_conditions = [], []
    for control in ("R", "H"):
        intervals = {metric: paired_interval(seeds, [values[s]["P"][metric] - values[s][control][metric] for s in seeds])
                     for metric in ("primary", "B_exception", "C", *RETENTION_ENDPOINTS)}
        ratios = [record["arms"]["P"]["charged_training_seconds"] /
                  record["arms"][control]["charged_training_seconds"] for record in records]
        time_ratio = median(ratios)
        out["comparisons"][f"P-{control}"] = {"intervals": intervals, "median_paired_training_time_ratio": time_ratio,
                                               "paired_training_time_ratios": dict(zip(map(str, seeds), ratios))}
        main = intervals["primary"]
        if main["upper_pp"] < PRIMARY_GAIN_PP:
            kills.append(f"P-{control}: primary upper bound < +3 pp")
        pass_conditions.append(main["lower_pp"] >= PRIMARY_GAIN_PP)
        pass_conditions.extend(intervals[phase]["mean_pp"] >= 0 for phase in ("B_exception", "C"))
        for endpoint in RETENTION_ENDPOINTS:
            retention = intervals[endpoint]
            if retention["upper_pp"] < RETENTION_MARGIN_PP:
                kills.append(f"P-{control}: {endpoint} upper bound < -2 pp")
            # Gate fix 1: the lower bound is the ONLY retention PASS condition.
            pass_conditions.append(retention["lower_pp"] >= RETENTION_MARGIN_PP)
        if time_ratio > TIME_RATIO_LIMIT:
            kills.append(f"P-{control}: median paired training-time ratio > 1.10")
        pass_conditions.append(time_ratio <= TIME_RATIO_LIMIT)
    if kills:
        out.update(verdict="KILL", reasons=kills)
    elif all(pass_conditions):
        # All three arms already cleared the identical resource limits.
        out.update(verdict="PASS", reasons=["Both controls, both phase gains, all six retention lower bounds and both timing ratios pass"])
    else:
        out["reasons"] = ["Valid run, but neither frozen PASS nor KILL conditions hold"]
    return out
