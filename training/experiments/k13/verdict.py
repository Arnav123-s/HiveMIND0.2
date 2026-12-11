"""Frozen eight-pair inference. Resource failures cannot be averaged away."""
import math
import statistics

from . import config as c
from .data import require


def limits(values):
    values = list(values)
    require(len(values) == len(c.SEEDS) and all(math.isfinite(x) for x in values),
            "limits require eight finite paired seeds")
    if all(x == values[0] for x in values):
        return {"mean": values[0], "sample_sd": 0.0, "lower": values[0], "upper": values[0]}
    mean, sd = statistics.mean(values), statistics.stdev(values)
    radius = c.T_CRITICAL * sd / math.sqrt(len(c.SEEDS))
    return {"mean": mean, "sample_sd": sd, "lower": mean-radius, "upper": mean+radius}


def memory_breaches(lock_peak, ordinary_peak=None, *, isolated_lock_oom=False):
    reasons = []
    if isolated_lock_oom:
        reasons.append("isolated L arm hit its memory limit")
    if lock_peak is not None:
        require(type(lock_peak) is int and lock_peak >= 0, "invalid measured L peak")
        if lock_peak >= c.LOCK_BYTES:
            reasons.append("L peak >= 1,000,000,000 bytes")
        if ordinary_peak is not None:
            require(type(ordinary_peak) is int and ordinary_peak >= 0, "invalid measured N peak")
            if lock_peak > ordinary_peak + c.LOCK_EXTRA_BYTES:
                reasons.append("L peak > paired N peak + 50,000,000 bytes")
    return reasons


def reduce_verdict(rows, *, acquired_per_seed, losses_per_seed, b_gain_per_seed,
                   resources, recovery_valid=True, lock_valid=True):
    """rows: eight 5-element rows in registered order (None for unavailable metrics).

    resources: measured per-seed N/L peaks and charged seconds; only a verified
    breach independently kills L. Missing measurements cannot pass L.
    """
    n = len(c.SEEDS)
    resources = list(resources)
    reasons = []
    for row in resources:
        reasons.extend(f"seed {row.get('seed', '?')}: {s}" for s in
                       memory_breaches(row.get("L_peak"), row.get("N_peak"),
                                       isolated_lock_oom=row.get("isolated_lock_oom", False)))
    complete_resources = (len(resources) == n and
                          [r.get("seed") for r in resources] == list(c.SEEDS) and
                          all(type(r.get(k)) is int and r[k] >= 0 for r in resources
                              for k in ("N_peak", "L_peak")) and
                          all(isinstance(r.get(k), (int, float)) and math.isfinite(r[k]) and r[k] > 0
                              for r in resources for k in ("N_seconds", "L_seconds")))
    ratio = None
    if complete_resources:
        ordinary = math.fsum(r["N_seconds"] for r in resources)
        locked = math.fsum(r["L_seconds"] for r in resources)
        ratio = locked / ordinary
        # Compare sums directly: avoids a round-trip just at exactly 1.20.
        if locked > c.LOCK_TIME_RATIO * ordinary:
            reasons.append("sum charged L B time > 1.20 * sum charged N B time")
    common = (len(acquired_per_seed) == len(losses_per_seed) == n and
              all(x is not None and x >= c.MIN_ACQUIRED for x in acquired_per_seed) and
              all(x is not None and x >= c.MIN_LOSSES for x in losses_per_seed))
    lock_signal = (len(b_gain_per_seed) == n and
                   all(x is not None and math.isfinite(x) and x >= c.MIN_B_GAIN
                       for x in b_gain_per_seed))
    stats = {}
    for i, (name, line) in enumerate(zip(c.METRICS, c.LINES)):
        col = [r[i] for r in rows] if len(rows) == n and all(len(r) == 5 for r in rows) else []
        val = limits(col) if len(col) == n and all(x is not None and math.isfinite(x) for x in col) else None
        stats[name] = {"line": line, **(val or {"mean": None, "lower": None, "upper": None,
                                                "sample_sd": None})}

    def claim(names, valid):
        if not valid or any(stats[s]["lower"] is None for s in names):
            return "INCONCLUSIVE"
        if any(stats[s]["upper"] < stats[s]["line"] for s in names):
            return "KILL"
        if all(stats[s]["lower"] >= stats[s]["line"] for s in names):
            return "PASS"
        return "INCONCLUSIVE"

    recovery = claim(c.METRICS[:2], common and recovery_valid)
    lock = "KILL" if reasons else claim(c.METRICS[2:], common and lock_signal and
                                        lock_valid and complete_resources)
    overall = "KILL" if "KILL" in (recovery, lock) else (
        "PASS" if recovery == lock == "PASS" else "INCONCLUSIVE")
    return {"recovery": recovery, "lock": lock, "overall": overall, "limits": stats,
            "common_signal_qualified": common, "ordinary_B_gain_qualified": lock_signal,
            "recovery_controls_valid": recovery_valid, "lock_controls_valid": lock_valid,
            "resources_complete": complete_resources, "charged_L_over_N": ratio,
            "lock_resource_breaches": reasons,
            "self_falsifier": recovery == "PASS" and common and lock_valid and
            stats[c.METRICS[2]]["upper"] is not None and stats[c.METRICS[2]]["upper"] < c.LINES[2]}


def fixture_verdict(rows, *, losses_per_seed=None, acquired_per_seed=None, b_gain_per_seed=None,
                    lock_peak=110_000_000, ordinary_peak=100_000_000, lock_time_ratio=1.0,
                    recovery_valid=True, lock_valid=True, isolated_lock_oom=False):
    """Test wrapper around the exact production reducer, not a second reducer."""
    resources = [{"seed": seed, "N_peak": ordinary_peak, "L_peak": lock_peak,
                  "N_seconds": 1., "L_seconds": lock_time_ratio,
                  "isolated_lock_oom": isolated_lock_oom} for seed in c.SEEDS]
    r = reduce_verdict(rows, acquired_per_seed=[256]*8 if acquired_per_seed is None else acquired_per_seed,
                       losses_per_seed=[64]*8 if losses_per_seed is None else losses_per_seed,
                       b_gain_per_seed=[.05]*8 if b_gain_per_seed is None else b_gain_per_seed,
                       resources=resources, recovery_valid=recovery_valid, lock_valid=lock_valid)
    return r["recovery"], r["lock"]
