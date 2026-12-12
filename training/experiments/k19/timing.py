"""Linux job envelope and measured projection for the complete paired screen."""

import math
import resource
from contextlib import contextmanager

from .. import k14_contract as c
from ..k13 import resources
from ..k13.data import require

JOB_BYTES = 1_000_000_000
RESERVE = 60
MARGIN = 1.10
CLOCKS = ("cpu_seconds", "wall_seconds")


def _seconds(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


class ScreenBudget(resources.Budget):
    """Two independent hard clocks, each with a minute left for shutdown."""

    def __init__(self, prior_cpu_seconds=0.0, prior_wall_seconds=0.0):
        require(_seconds(prior_cpu_seconds) and _seconds(prior_wall_seconds), "prior time")
        super().__init__(
            hard_seconds=c.TIME_LIMITS["cpu"],
            reserve_seconds=RESERVE,
            prior_cpu_seconds=prior_cpu_seconds,
        )
        self.start_wall -= prior_wall_seconds

    def remaining(self, live_child_seconds=0.0):
        return (
            min(
                self.hard_seconds - self.cpu_seconds(live_child_seconds),
                c.TIME_LIMITS["wall"] - self.wall_seconds(),
            )
            - self.reserve_seconds
        )


@contextmanager
def supervised(budget):
    """Scope the stricter RSS and inherited address-space caps to this coordinator."""
    previous = c.k.JOB_BYTES
    c.k.JOB_BYTES = JOB_BYTES
    try:
        with resources.ProcessTreeJob(budget) as job:
            yield job
            # Account for the coordinator's final audit after the last child exits.
            resources.procfs_no_swap()
            job.peak.observe(resources.sample_tree(job.pid))
            require(job.measurement_verified and not job.peak.swap_peak_bytes, "meter")
            require(job.peak.peak_bytes < JOB_BYTES, "screen memory limit")
            require(budget.remaining() >= 0, "screen time limit")
    finally:
        c.k.JOB_BYTES = previous


def peak_bytes(job, workers):
    """Count supervisor HWM alongside the largest serial worker even between ticks."""
    supervisor = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    require(
        workers
        and all(
            type(w.get("peak_bytes")) is int
            and w["peak_bytes"] > 0
            and w.get("measurement_verified") is True
            for w in workers
        ),
        "unverified peak",
    )
    return max(
        job.memory_receipt()["peak_bytes"],
        supervisor + max(w["peak_bytes"] for w in workers),
    )


def project(pilot, incurred, peak, qualified, swap):
    """Charge setup and pilot once, then eight complete supervised seed workloads."""
    require(
        all(
            isinstance(sample, dict) and all(_seconds(sample.get(k)) for k in CLOCKS)
            for sample in (pilot, incurred)
        )
        and all(0 < pilot[k] <= incurred[k] for k in CLOCKS),
        "missing or invalid timing",
    )
    require(type(peak) is int and peak > 0 and type(swap) is int and swap >= 0, "memory")
    total = {k: incurred[k] + MARGIN * (len(c.SEEDS) * pilot[k]) for k in CLOCKS}
    require(all(_seconds(v) for v in total.values()), "invalid projection")
    return {
        **total,
        "CPU_hours": total["cpu_seconds"] / 3600,
        "peak_bytes": peak,
        "swap_peak_bytes": swap,
        "gpu_count": 0,
        "pilot": {k: pilot[k] for k in CLOCKS},
        "incurred": {k: incurred[k] for k in CLOCKS},
        "seeds": len(c.SEEDS),
        "margin": MARGIN,
        "reserve_seconds": RESERVE,
        "qualified": qualified is True,
        "may_launch": (
            qualified is True
            and swap == 0
            and peak < JOB_BYTES
            and total["cpu_seconds"] <= c.TIME_LIMITS["cpu"] - RESERVE
            and total["wall_seconds"] <= c.TIME_LIMITS["wall"] - RESERVE
        ),
    }
