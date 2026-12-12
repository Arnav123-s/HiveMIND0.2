"""Project a full supervised pilot. Account for the parent and children together."""

import math
import resource
from contextlib import contextmanager

from .. import k14_contract as c
from ..k13 import resources
from ..k13.data import require
from ..k16.timing import ScreenBudget

JOB_BYTES = 1_000_000_000
MARGIN = 1.10
REDUCTION_S = 1.0


@contextmanager
def supervised(budget):
    # Both the tree watchdog and the inherited address space cap read this value.
    previous = c.k.JOB_BYTES
    c.k.JOB_BYTES = JOB_BYTES
    try:
        with resources.ProcessTreeJob(budget) as job:
            yield job
    finally:
        c.k.JOB_BYTES = previous


def check_job(job, workers):
    """Check again outside child execution, after audit, reduction and output."""
    memory = job.memory_receipt()
    parent = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    child = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
    peak = max(memory["peak_bytes"], parent + max([child] + [w["peak_bytes"] for w in workers]))
    require(
        memory["job_ceiling_bytes"] == JOB_BYTES
        and memory["measurement_verified"] is True
        and memory["memory_stops"] == memory["swap_peak_bytes"] == 0
        and 0 < memory["peak_bytes"] <= peak < JOB_BYTES
        and job.budget.remaining() > 0,
        "job limits or meter failure",
    )
    return peak


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def qualified(r):
    """Do not project from a cheap degenerate run or a failed cost check."""
    keys = ("acquired", "lost", "f_lost", "n_peak", "t_peak",
            "n_ns", "t_ns", "n_total", "t_total", "n_read", "t_read")
    return (
        r.get("seed") == c.SEEDS[0]
        and all(type(r.get(k)) is int and r[k] > 0 for k in keys)
        and 128 <= r["acquired"] <= c.PANEL * c.k.CONTEXT
        and 64 <= r["lost"] <= r["acquired"]
        and 32 <= r["f_lost"] <= r["acquired"]
        and 100 * min(r["lost"], r["f_lost"]) >= 3 * r["acquired"]
        and isinstance(r.get("gains"), (list, tuple))
        and len(r["gains"]) == 3
        and all(type(x) in (int, float) and math.isfinite(x) for x in r["gains"])
        and r["gains"][-1] >= 0.10
        and max(r["t_peak"], r["n_peak"]) < JOB_BYTES
        and r["t_peak"] - r["n_peak"] <= 50_000_000
        and r["n_ns"] < r["n_total"] and r["t_ns"] < r["t_total"]
        and 4 * r["t_total"] <= 5 * r["n_total"]
        and 4 * r["t_ns"] <= 5 * r["n_ns"]
        and r["t_read"] <= 2 * r["n_read"]
    )


def project(start, incurred, peak, pilot):
    """Include setup, checks, pilot and prior charges once. Reserve 60s to stop."""
    out = {
        "peak_bytes": peak, "gpu_count": 0, "margin": MARGIN,
        "pairs": len(c.SEEDS), "reduction_s": REDUCTION_S,
        "pilot_qualified": qualified(pilot),
    }
    ok = out["pilot_qualified"] and type(peak) is int and 0 < peak < JOB_BYTES
    for clock, limit in c.TIME_LIMITS.items():
        key = clock + "_seconds"
        total, before = incurred[key], start[key]
        require(positive(before) and positive(total) and before < total, "pilot clocks")
        elapsed = total - before
        estimate = total + MARGIN * len(c.SEEDS) * elapsed + REDUCTION_S
        out[clock] = dict(incurred_s=total, pilot_s=elapsed, projected_s=estimate)
        ok = ok and estimate <= limit - 60
    out["may_launch"] = ok
    return out
