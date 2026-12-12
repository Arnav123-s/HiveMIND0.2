"""Charge a full unscored seed, including its five interpreters and audit."""

import math
from collections import defaultdict
from contextlib import contextmanager

from .. import k14_contract as c
from .. import k16_contract as k
from ..k13.data import require
from ..k13.resources import Budget, ProcessTreeJob
from .audit import events


class ScreenBudget(Budget):
    def __init__(self, **kwargs):
        super().__init__(
            hard_seconds=c.TIME_LIMITS["cpu"], reserve_seconds=60, **kwargs
        )

    def remaining(self, live_child_seconds=0.0):
        return min(
            super().remaining(live_child_seconds),
            c.TIME_LIMITS["wall"] - self.reserve_seconds - self.wall_seconds(),
        )


@contextmanager
def supervised(budget):
    # K13 reads this limit dynamically. Scope the stricter K14/K16 cap to the job.
    previous = c.k.JOB_BYTES
    c.k.JOB_BYTES = c.JOB_BYTES
    try:
        with ProcessTreeJob(budget) as job:
            yield job
    finally:
        c.k.JOB_BYTES = previous


def samples(directory):
    """Disjoint segments. Worker residual includes staging, imports, I/O and monitoring."""
    series = defaultdict(list)
    for arm in "ANRF":
        for row in events(directory, arm):
            kind = row["kind"]
            if kind == "update":
                series["u68" if arm in "RF" else "u64"].append(row)
            elif kind == "close":
                series["merge" if arm == "F" else "close"].append(row)
            elif kind == "probe":
                depth = len(row["frames"])
                series[f"h{depth}" if depth else "plain"].append(row)
            elif "capture" in row:
                series["capture"].append(row["capture"])
    return series


def project(directory, workers, elapsed, audit, cross, budget, peak, passed, swap):
    series = samples(directory)
    n = len(c.SEEDS)
    expected = {
        key: count // n
        for key, count in k.COUNTS.items()
        if key not in ("workers", "controls", "audit", "cross_seed")
    }
    require(
        {key: len(vals) for key, vals in series.items()} == expected, "pilot workload"
    )
    report = {"counts": k.COUNTS, "peak_bytes": peak, "margin": 1.10, "gpu_count": 0}
    for clock in ("cpu", "wall"):
        seconds = clock + "_seconds"
        costs = {
            name: math.fsum(row[clock + "_ns"] for row in rows) * 1e-9 / len(rows)
            for name, rows in series.items()
        }
        # Linux can account sub-tick CPU work to a later segment. If no
        # ticks landed in a whole category, apportion its measured wall
        # time from the full worker CPU total. Never add it a second time.
        if clock == "cpu":
            for key in ("close", "merge", "capture"):
                if costs[key] == 0:
                    costs[key] = (
                        math.fsum(v["wall_ns"] for v in series[key])
                        * 1e-9
                        / expected[key]
                    )
        product = math.fsum(costs[key] * count for key, count in expected.items())
        control = workers["controls"][seconds]
        costs.update(
            controls=control,
            workers=(elapsed[seconds] - product - control) / len(workers),
            audit=audit[seconds],
            cross_seed=cross[seconds],
        )
        report[clock] = {
            "costs_s": costs,
            "incurred_s": budget[seconds],
            "projected_s": k.project(budget[seconds], costs),
        }
    report["may_launch"] = k.may_launch(
        report["cpu"]["projected_s"],
        report["wall"]["projected_s"],
        peak,
        passed=passed,
        swap=swap,
    )
    return report
