"""Serial Linux CPU workers, charged pilot and hard launch limits."""

import math
import os
import resource
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from .. import k14_contract as c
from ..k13 import resources
from ..k13.data import require
from ..k13.proc_tree import METER, ProcessTreePeak, sample_tree, waited_cpu_seconds
from .stats import SEEDS

JOB_BYTES = 1_000_000_000
ADDRESS_BYTES = 3_000_000_000
POLL = 0.2
RESERVE = 60
MARGIN = 1.10
CLOCKS = ("cpu_seconds", "wall_seconds")


def _seconds(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


class ScreenBudget(resources.Budget):
    def __init__(self, prior_cpu_seconds=0.0, prior_wall_seconds=0.0):
        require(_seconds(prior_cpu_seconds) and _seconds(prior_wall_seconds), "prior time")
        super().__init__(
            hard_seconds=c.TIME_LIMITS["cpu"],
            reserve_seconds=RESERVE,
            prior_cpu_seconds=prior_cpu_seconds,
        )
        self.start_wall -= prior_wall_seconds

    def remaining(self, live_child_seconds=0.0):
        return min(
            self.hard_seconds - self.cpu_seconds(live_child_seconds),
            c.TIME_LIMITS["wall"] - self.wall_seconds(),
        ) - self.reserve_seconds


class Job(resources.ProcessTreeJob):
    """Use K13's hash-pinned bootstrap, subreaper, tree sampler and wait4 accounting.

    Its launch loop hard-codes RLIMIT_AS to spare RSS and polls every 20 ms.
    Here each serial worker has its own virtual limit and a much lower RSS cap
    shared with the supervisor. Include kernel high water marks between polls.
    """

    worker_peak = 0

    def memory_receipt(self):
        result = super().memory_receipt()
        supervisor = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        result.update(
            job_ceiling_bytes=JOB_BYTES,
            sample_interval_seconds=POLL,
            peak_bytes=max(self.peak.peak_bytes, supervisor + self.worker_peak),
        )
        return result

    def child(self, label, command, logfile):
        require(self.measurement_verified and self.budget.remaining() > .25, "worker budget")
        resources.procfs_no_swap()
        self.peak.observe(sample_tree(self.pid))
        require(self.memory_receipt()["peak_bytes"] < JOB_BYTES, "job RSS limit")
        inherited = resource.getrlimit(resource.RLIMIT_AS)
        address = min([ADDRESS_BYTES, *(v for v in inherited if v != resource.RLIM_INFINITY)])
        cpu = max(1, math.floor(self.budget.remaining()))
        env = {
            **os.environ, **resources.THREAD_ENV,
            "K13_PROCESS_TREE_METER": METER,
            "K13_SUPERVISOR_PID": str(self.pid),
            "K13_SUPERVISOR_CPU_SECONDS": str(self.budget.cpu_seconds()),
        }
        worker = ProcessTreePeak()
        exits = {}
        stop = proc = None
        longest = 0.
        ticks = os.sysconf("SC_CLK_TCK")
        started = last = time.monotonic()
        cpu_before = waited_cpu_seconds()
        with Path(logfile).open("x") as log:
            gate, release = os.pipe()
            try:
                proc = subprocess.Popen(
                    [sys.executable, "-c", resources._WORKER_BOOTSTRAP,
                     str(gate), str(self.pid), str(cpu), str(address), *command],
                    env=env, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, pass_fds=(gate,),
                )
                initial = self._sample(worker)
                require(len(initial) == 1 and initial[0].process.pid == proc.pid, "child identity")
                require(self.peak.peak_bytes < JOB_BYTES, "spawn RSS limit")
                os.write(release, b"1")
                while True:
                    self._reap(proc, worker, exits)
                    active = self._sample(worker)
                    self.worker_peak = max(self.worker_peak, worker.peak_bytes)
                    now = time.monotonic()
                    longest = max(longest, now - last)
                    last = now
                    live = sum(r.process.cpu_ticks for r in active) / ticks
                    if self.peak.swap_peak_bytes:
                        stop = "swap"
                    elif self.memory_receipt()["peak_bytes"] >= JOB_BYTES:
                        self.memory_stops += 1
                        stop = "memory"
                    elif self.budget.remaining(live) <= .25:
                        stop = "time"
                    if stop:
                        self._stop(proc, worker, exits)
                        self.worker_peak = max(self.worker_peak, worker.peak_bytes)
                        break
                    if proc.returncode is not None and not active:
                        break
                    time.sleep(POLL)
                resources.procfs_no_swap()
            except BaseException:
                self.measurement_verified = False
                if proc is not None:
                    self._stop(proc, worker, exits)
                raise
            finally:
                os.close(gate)
                os.close(release)
        return {
            "label": label, "root_pid": proc.pid, "returncode": proc.returncode,
            "stop_reason": stop, "baseline_bytes_at_spawn": initial[0].rss_bytes,
            "job_ceiling_bytes": JOB_BYTES, "address_space_limit_bytes": address,
            "cpu_seconds": waited_cpu_seconds() - cpu_before,
            "wall_seconds": time.monotonic() - started,
            "log": str(logfile), "measurement_verified": self.measurement_verified,
            "sample_interval_seconds": POLL, "longest_sample_interval_seconds": longest,
            "reaped_exit_codes": exits, **worker.receipt(),
        }


@contextmanager
def supervised(budget):
    with Job(budget) as job:
        require(job.memory_receipt()["peak_bytes"] < JOB_BYTES, "initial RSS limit")
        yield job
        resources.procfs_no_swap()
        job.peak.observe(sample_tree(job.pid))
        require(job.measurement_verified and not job.peak.swap_peak_bytes, "meter")
        require(job.memory_receipt()["peak_bytes"] < JOB_BYTES, "job RSS limit")
        require(budget.remaining() >= 0, "time limit")


def peak_bytes(job, workers):
    require(
        workers and all(
            type(w.get("peak_bytes")) is int and w["peak_bytes"] > 0
            and w.get("measurement_verified") is True for w in workers
        ),
        "unverified peak",
    )
    supervisor = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return max(job.memory_receipt()["peak_bytes"], supervisor + max(w["peak_bytes"] for w in workers))


def project(pilot, incurred, peak, qualified, swap, costs):
    """Add every scored pair with headroom. Compare product times in integer ns."""
    require(
        all(isinstance(s, dict) and all(_seconds(s.get(k)) for k in CLOCKS)
            for s in (pilot, incurred))
        and all(0 < pilot[k] <= incurred[k] for k in CLOCKS),
        "missing or invalid timing",
    )
    require(type(peak) is int and peak > 0 and type(swap) is int and swap >= 0, "memory")
    require(isinstance(costs, dict) and {"N", "T"} <= costs.keys(), "pilot arms")
    n, t = costs["N"], costs["T"]
    for arm in (n, t):
        require(
            isinstance(arm, dict)
            and all(type(arm.get(k)) is int and arm[k] > 0
                    for k in ("train_ns", "total_ns", "read_ns", "peak_bytes"))
            and arm["train_ns"] < arm["total_ns"] and arm["peak_bytes"] <= peak,
            "invalid pilot cost",
        )
    total = {k: incurred[k] + MARGIN * (len(SEEDS) * pilot[k]) for k in CLOCKS}
    require(all(_seconds(v) for v in total.values()), "invalid projection")
    increment = t["peak_bytes"] - n["peak_bytes"]
    checks = {
        "signal_and_meter": qualified is True,
        "swap": swap == 0,
        "peak": peak < JOB_BYTES,
        "incremental_peak": increment <= 50_000_000,
        "cpu": total["cpu_seconds"] <= c.TIME_LIMITS["cpu"] - RESERVE,
        "wall": total["wall_seconds"] <= c.TIME_LIMITS["wall"] - RESERVE,
        "train_ratio": 20 * t["train_ns"] <= 23 * n["train_ns"],
        "total_ratio": 20 * t["total_ns"] <= 23 * n["total_ns"],
        "read_ratio": 5 * t["read_ns"] <= 6 * n["read_ns"],
    }
    return {
        **total, "CPU_hours": total["cpu_seconds"] / 3600,
        "peak_bytes": peak, "swap_peak_bytes": swap, "gpu_count": 0,
        "pilot": {k: pilot[k] for k in CLOCKS},
        "incurred": {k: incurred[k] for k in CLOCKS},
        "seeds": len(SEEDS), "margin": MARGIN, "reserve_seconds": RESERVE,
        "qualified": qualified is True,
        "incremental_peak_bytes": increment,
        "train_ratio": t["train_ns"] / n["train_ns"],
        "total_ratio": t["total_ns"] / n["total_ns"],
        "read_ratio": t["read_ns"] / n["read_ns"],
        "blockers": [key for key, ok in checks.items() if not ok],
        "may_launch": all(checks.values()),
    }
