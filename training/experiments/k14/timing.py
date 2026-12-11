"""Width-weighted live CPU and wall projection. No reference-host constants."""

import math
from statistics import median

from .. import k14_contract as c
from ..k13.data import require

MARGIN = 1.10
# The common A prefix includes its three A probes and the initial B probe.
# Later arms have B(3), C(5), D(6) probes, including incoming and end-16.
COUNTS = {
    "updates_64": 8 * (400 + 2 * 336),
    "updates_68": 8 * 2 * 336,
    "panels": 8 * (4 + 4 * 14),
    "workers": 8,
    "closes": 8 * 4 * 4,
}


def projected(incurred, costs):
    require(
        costs.keys() == COUNTS.keys()
        and all(math.isfinite(x) and x > 0 for x in (incurred, *costs.values())),
        "missing or invalid timings",
    )
    return incurred + MARGIN * math.fsum(costs[k] * n for k, n in COUNTS.items())


def may_launch(cpu, wall, peak, *, passed, swap):
    return (
        passed is True
        and swap == 0
        and 0 < peak < c.JOB_BYTES
        and 0 < cpu <= c.TIME_LIMITS["cpu"]
        and 0 < wall <= c.TIME_LIMITS["wall"]
    )


def project(samples, worker, budget, memory, signal):
    """Measure update+logging by arm, weighted by the exact number of calls.

    The pilot executes A and N in full, so pooling all 64-wide samples
    would largely ignore the cost of L. Startup is the measured residual
    including imports, data checks, checkpoint and all four restores.
    """
    require(set(samples) == set("ANRLF") | {"panels", "closes"}, "timing components")
    require(
        all(len(samples[a]) >= 8 for a in "ANRLF")
        and len(samples["panels"]) >= 18
        and len(samples["closes"]) >= 4,
        "incomplete timing pilot",
    )
    out = {
        "counts": COUNTS,
        "margin": MARGIN,
        "limit_seconds": c.TIME_LIMITS,
        "sample_counts": {k: len(v) for k, v in samples.items()},
    }
    for clock in ("cpu", "wall"):
        seconds = clock + "_seconds"
        series = {k: [v[clock + "_ns"] * 1e-9 for v in vs] for k, vs in samples.items()}
        require(
            all(math.isfinite(x) and x > 0 for vs in series.values() for x in vs),
            "invalid timing sample",
        )
        med = {k: median(vs) for k, vs in series.items()}
        residual = worker[seconds] - math.fsum(x for vs in series.values() for x in vs)
        costs = {
            "updates_64": (400 * med["A"] + 336 * (med["N"] + med["L"])) / 1072,
            "updates_68": (med["R"] + med["F"]) / 2,
            "panels": med["panels"],
            "workers": residual,
            "closes": max(series["closes"]),
        }
        # Account for the supervisor's concurrent sampling overhead on CPU.
        if clock == "cpu":
            factor = 1 + worker["monitor_cpu_seconds"] / worker[seconds]
            costs = {key: value * factor for key, value in costs.items()}
        out[clock] = {
            "medians_s": med,
            "costs_s": costs,
            "incurred_s": budget[seconds],
            "projected_s": projected(budget[seconds], costs),
        }
    ok = (
        memory["measurement_verified"]
        and not memory["memory_stops"]
        and signal["lost"] >= 64
        and signal["d_bpb_drop"] >= 0.10
    )
    out["may_launch"] = may_launch(
        out["cpu"]["projected_s"],
        out["wall"]["projected_s"],
        memory["peak_bytes"],
        passed=ok,
        swap=memory["swap_peak_bytes"],
    )
    return out
