"""Linux aggregate user+system CPU budget for an entire evaluation process tree.

A fresh supervisor and its new-session worker tree share one logical CPU.
The meter sums the live process group's own + waited-child CPU ticks and the
supervisor's exact SELF/CHILDREN rusage. A subreaper accounts for orphaned
descendants on shutdown. A conservative single-core wall guard and 10-second
shutdown/report reserve supplement (do not replace) aggregate accounting.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
import resource
import signal
import subprocess
import time

from common import require, cpu_seconds, single_cpu_environment

CAP_SECONDS = 360.0
RESERVE_SECONDS = 10.0
POLL_SECONDS = .025


def proc_stat(pid):
    text = Path(f"/proc/{pid}/stat").read_text()
    f = text[text.rfind(")") + 2:].split()
    # f[0] is stat field 3 (state), hence field 14 (utime) is f[11].
    return {"pid": pid, "pgrp": int(f[2]), "state": f[0],
            "ticks": sum(int(f[i]) for i in (11, 12, 13, 14)),
            "threads": int(f[17]), "rss": max(0, int(f[21])) * os.sysconf("SC_PAGE_SIZE")}


def tree_snapshot(group, cpu=None):
    rows = []
    for name in os.listdir("/proc"):
        if not name.isdecimal():
            continue
        try:
            row = proc_stat(int(name))
            if row["pgrp"] == group:
                if cpu is not None and row["state"] != "Z":
                    require(os.sched_getaffinity(row["pid"]) == {cpu},
                            "child escaped single-core affinity")
                rows.append(row)
        except (FileNotFoundError, ProcessLookupError):
            pass  # a concurrently reaped process reappears in parent's cutime
        except PermissionError:
            # Proc mounts may hide unrelated users' processes. Never silently
            # allow a process in the worker group whose affinity is unreadable.
            if "row" in locals() and row.get("pid") == int(name) and row["pgrp"] == group:
                raise
    return {"cpu": sum(r["ticks"] for r in rows) / os.sysconf("SC_CLK_TCK"),
            "rss": sum(r["rss"] for r in rows), "pids": [r["pid"] for r in rows],
            "max_threads": max((r["threads"] for r in rows), default=0)}


def rss_now(pid=None):
    return proc_stat(os.getpid() if pid is None else pid)["rss"]


def _subreaper():
    libc = ctypes.CDLL(None, use_errno=True)
    # Linux PR_SET_CHILD_SUBREAPER; orphaned grandchildren can be waited here.
    require(libc.prctl(36, 1, 0, 0, 0) == 0, "cannot establish process-tree subreaper")


def _kill(group):
    try:
        os.killpg(group, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _reap_orphans():
    # Only this fresh dedicated supervisor owns children. All members of the
    # worker group were stopped or have exited before this loop.
    n = 0
    while True:
        try:
            pid, _ = os.waitpid(-1, 0)
            if pid > 0:
                n += 1
        except ChildProcessError:
            return n


def bounded(command, log, *, cap=CAP_SECONDS, reserve=RESERVE_SECONDS, env=None):
    """Must be called in a fresh supervisor. The cap includes this supervisor."""
    require(0 < reserve < cap, "invalid CPU shutdown reserve")
    started = time.monotonic()
    before = cpu_seconds()
    original_affinity = os.sched_getaffinity(0)
    cpu = min(original_affinity)
    os.sched_setaffinity(0, {cpu})
    _subreaper()
    base_rss, peak_rss, live_peak, max_threads = rss_now(), rss_now(), before, 0
    child_env = single_cpu_environment() if env is None else dict(env)
    proc = None
    reason = None
    orphans = 0
    exit_code = None
    # Single-core wall guard is a pessimistic upper bound even during a
    # sampling/reap race. It never permits spending more than the CPU ceiling.
    guard_wall = max(0.0, cap-reserve-before)
    try:
        if cpu_seconds() >= cap-reserve:
            reason = "CPU budget exhausted before launch"
        else:
            with Path(log).open("xb") as out:
                proc = subprocess.Popen(list(map(str, command)), stdin=subprocess.DEVNULL,
                                        stdout=out, stderr=subprocess.STDOUT,
                                        env=child_env, close_fds=True, start_new_session=True)
                while True:
                    exit_code = proc.poll()
                    snapshot = tree_snapshot(proc.pid, cpu)
                    aggregate = cpu_seconds() + snapshot["cpu"]
                    live_peak = max(live_peak, aggregate)
                    peak_rss = max(peak_rss, rss_now() + snapshot["rss"])
                    max_threads = max(max_threads, snapshot["max_threads"])
                    if aggregate >= cap-reserve:
                        reason = "aggregate user+system CPU shutdown threshold"
                        break
                    if time.monotonic()-started >= guard_wall:
                        reason = "conservative single-core shutdown guard"
                        break
                    if exit_code is not None:
                        if snapshot["pids"]:
                            reason = "worker left descendants alive"
                        break
                    time.sleep(POLL_SECONDS)
    except BaseException as exc:
        reason = f"budget supervisor interrupted/invalid: {type(exc).__name__}: {exc}"
    finally:
        if proc is not None:
            if reason is not None or proc.poll() is None:
                _kill(proc.pid)
            exit_code = proc.wait()
            # A normal worker has already waited every child; on failure the
            # subreaper adopts/reaps them and includes their user+system time.
            if tree_snapshot(proc.pid)["pids"]:
                _kill(proc.pid)
                orphans = _reap_orphans()
            else:
                orphans = _reap_orphans()
        final = cpu_seconds()
        # A fresh supervisor remains pinned through final report/receipt writing.
    if final >= cap-reserve and reason is None:
        reason = "aggregate CPU shutdown threshold at final accounting"
    if final > cap:
        reason = "aggregate CPU cap exceeded — invalid receipt"
    return {"cap_cpu_seconds": cap, "shutdown_reserve_cpu_seconds": reserve,
            "aggregate_cpu_seconds": final, "live_meter_peak_cpu_seconds": live_peak,
            "cpu_accounting": "user+system: /proc group own+waited child ticks; exact rusage final",
            "single_cpu": cpu, "cpu_affinity_verified": True,
            "wall_seconds": time.monotonic()-started, "wall_guard_seconds": guard_wall,
            "supervisor_baseline_rss_bytes": base_rss,
            "process_tree_peak_rss_bytes_sampled": peak_rss,
            "max_threads_per_child_process": max_threads, "orphan_descendants_reaped": orphans,
            "exit_code": exit_code, "shutdown_reason": reason,
            "cap_hit": reason is not None, "within_hard_cpu_cap": final <= cap,
            "gpu_hours": 0}
