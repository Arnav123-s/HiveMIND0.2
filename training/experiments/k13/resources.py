"""Run K13 under a Linux process-tree monitor and log resource use."""
from contextlib import contextmanager
import ctypes
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

from . import config as c
from .proc_tree import (METER, SAMPLE_SECONDS, ProcessTreePeak, ResourceHarnessError,
                        descendants, process, sample_tree, waited_cpu_seconds)

THREAD_ENV = {
    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
    "OMP_DYNAMIC": "FALSE", "MKL_DYNAMIC": "FALSE", "CUDA_VISIBLE_DEVICES": "",
    "PYTHONHASHSEED": "0",
}
PENDING = {"recovery": "INCONCLUSIVE", "lock": "INCONCLUSIVE", "overall": "INCONCLUSIVE"}


def cpu_environment():
    os.environ.update(THREAD_ENV)


def pin_cpu():
    # Keep all workers on the same allowed logical CPU, even on multi-core hosts.
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})


def procfs_no_swap():
    try:
        lines = Path("/proc/swaps").read_text().splitlines()
    except OSError as error:
        raise ResourceHarnessError(f"Cannot verify Linux swap state: {error}") from error
    if not lines or not lines[0].startswith("Filename"):
        raise ResourceHarnessError("Cannot verify Linux swap state from /proc/swaps")
    if any(line.strip() for line in lines[1:]):
        raise ResourceHarnessError("K13 requires zero swap. /proc/swaps lists an active device")


class Budget:
    """Account for live descendants, completed children and supervisor CPU."""
    def __init__(self, start_wall=None, hard_seconds=c.HARD_SECONDS, reserve_seconds=0.,
                 prior_cpu_seconds=0.):
        self.start_wall = time.monotonic() if start_wall is None else start_wall
        self.hard_seconds = hard_seconds
        self.reserve_seconds = reserve_seconds
        self.prior_cpu_seconds = prior_cpu_seconds

    def cpu_seconds(self, live_child_seconds=0.):
        return (self.prior_cpu_seconds + time.process_time() + waited_cpu_seconds()
                + live_child_seconds)

    def wall_seconds(self):
        return time.monotonic() - self.start_wall

    def remaining(self, live_child_seconds=0.):
        return (min(self.hard_seconds - self.cpu_seconds(live_child_seconds),
                    self.hard_seconds - self.wall_seconds()) - self.reserve_seconds)

    def receipt(self):
        cpu = self.cpu_seconds()
        return {"cpu_seconds": cpu, "CPU_hours": cpu/3600, "wall_seconds": self.wall_seconds(),
                "hard_seconds": self.hard_seconds, "reporting_reserve_seconds": self.reserve_seconds}


def _subreaper(enable=None):
    # PR_GET/SET_CHILD_SUBREAPER are unprivileged and scoped to this process.
    libc = ctypes.CDLL(None, use_errno=True)
    if enable is None:
        current = ctypes.c_int()
        result = libc.prctl(37, ctypes.byref(current), 0, 0, 0)
        value = current.value
    else:
        result = libc.prctl(36, int(enable), 0, 0, 0)
        value = enable
    if result != 0:
        raise ResourceHarnessError("Cannot configure Linux descendant reaping: "
                                   + os.strerror(ctypes.get_errno()))
    return value


# A fresh interpreter parks until the supervisor takes the starting sample.
# Set inherited CPU and virtual memory limits before importing worker code.
_WORKER_BOOTSTRAP = """
import ctypes
import os
import resource
import signal
import sys

gate, supervisor, seconds, memory = map(int, sys.argv[1:5])
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != supervisor:
    sys.exit("K13 worker could not attach to its supervisor")
with os.fdopen(gate, "rb") as start:
    if start.read(1) != b"1":
        sys.exit("K13 worker cancelled before launch")
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
for kind, cap in ((resource.RLIMIT_CPU, seconds), (resource.RLIMIT_AS, memory)):
    soft, hard = resource.getrlimit(kind)
    allowed = min([cap, *(x for x in (soft, hard) if x != resource.RLIM_INFINITY)])
    resource.setrlimit(kind, (allowed, allowed))
os.execvpe(sys.argv[5], sys.argv[5:], os.environ)
"""


class ProcessTreeJob:
    """Monitor the dedicated supervisor and each worker's complete descendant tree.

    A fresh session scopes cancellation. Subreaping keeps reparented workers
    in the job. Procfs discovery plus wait4 covers live RSS and lifetime peaks.
    """
    def __init__(self, budget=None):
        self.budget = budget or Budget()
        self.pid = os.getpid()
        self.peak = ProcessTreePeak()
        self.baseline = None
        self.previous_subreaper = None
        self.memory_stops = 0
        self.measurement_verified = False

    def __enter__(self):
        if not sys.platform.startswith("linux") or not hasattr(os, "wait4"):
            raise ResourceHarnessError("K13 process-tree measurement requires Linux procfs and wait4")
        procfs_no_swap()
        before = sample_tree(self.pid)
        if len(before) != 1:
            raise ResourceHarnessError("K13 supervisor needs exclusive ownership of its descendants")
        self.baseline = self.peak.observe(before)
        if self.peak.peak_bytes >= c.JOB_BYTES:
            raise ResourceHarnessError("K13 job memory ceiling reached before worker launch")
        self.previous_subreaper = _subreaper()
        _subreaper(True)
        self.measurement_verified = True
        return self

    def __exit__(self, *_):
        _subreaper(self.previous_subreaper)

    def memory_receipt(self):
        return {**self.peak.receipt(), "measurement_verified": self.measurement_verified,
                "baseline_bytes": self.baseline, "job_ceiling_bytes": c.JOB_BYTES,
                "sample_interval_seconds": SAMPLE_SECONDS, "memory_stops": self.memory_stops}

    def _sample(self, arm):
        readings = sample_tree(self.pid)
        self.peak.observe(readings)
        children = readings[1:]
        arm.observe(children)
        return children

    def _reap(self, proc, arm, exits):
        while True:
            try:
                pid, status, usage = os.wait4(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                return
            arm.reaped(usage)
            self.peak.reaped(usage)
            code = os.waitstatus_to_exitcode(status)
            exits[str(pid)] = code
            if pid == proc.pid:
                proc.returncode = code

    def _stop(self, proc, arm, exits):
        # Signal the new worker session, then any descendants that detached
        # from it. Recheck identity before signaling individual PIDs.
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if proc.returncode is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            children = descendants(self.pid)[1:]
            for child in children:
                now = process(child.pid)
                if now is not None and not now.exited and now.start_ticks == child.start_ticks:
                    try:
                        os.kill(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            self._reap(proc, arm, exits)
            if proc.returncode is not None and not descendants(self.pid)[1:]:
                return
            time.sleep(SAMPLE_SECONDS)
        raise ResourceHarnessError("Unable to stop and reap the supervised worker tree")

    def child(self, label, command, logfile, *, env=None):
        if not self.measurement_verified:
            raise ResourceHarnessError("Start the Linux process-tree monitor before launching workers")
        remaining = self.budget.remaining()
        if remaining <= .25:
            raise ResourceHarnessError("Hard budget exhausted before worker launch")
        procfs_no_swap()
        # Inherited RLIMIT_AS is a per-process backstop. The supervisor also
        # watches the sum of resident bytes of the whole job continuously.
        idle_rss = self.peak.observe(sample_tree(self.pid))
        ram_limit = c.JOB_BYTES - idle_rss
        if ram_limit <= 0:
            raise ResourceHarnessError("K13 job memory ceiling reached before worker launch")
        inherited = resource.getrlimit(resource.RLIMIT_AS)
        ram_limit = min([ram_limit, *(x for x in inherited if x != resource.RLIM_INFINITY)])
        cpu_limit = max(1, math.floor(self.budget.hard_seconds - self.budget.cpu_seconds()
                                     - self.budget.reserve_seconds))
        child_env = {**os.environ, **THREAD_ENV, **(env or {}),
                     "K13_PROCESS_TREE_METER": METER, "K13_SUPERVISOR_PID": str(self.pid),
                     "K13_SUPERVISOR_CPU_SECONDS": str(self.budget.cpu_seconds())}
        log = Path(logfile)
        log.parent.mkdir(parents=True, exist_ok=True)
        arm = ProcessTreePeak()
        exits = {}
        stop_reason = None
        proc = None
        started, cpu_before = time.monotonic(), waited_cpu_seconds()
        last_sample = started
        longest_interval = 0.
        gate_read, gate_write = os.pipe()
        try:
            with log.open("w", buffering=1) as out:
                proc = subprocess.Popen(
                    [sys.executable, "-c", _WORKER_BOOTSTRAP, str(gate_read), str(self.pid),
                     str(cpu_limit), str(ram_limit), *command],
                    env=child_env, stdout=out, stderr=subprocess.STDOUT,
                    start_new_session=True, pass_fds=(gate_read,))
                os.close(gate_read)
                gate_read = None
                initial = self._sample(arm)
                if len(initial) != 1 or initial[0].process.pid != proc.pid:
                    raise ResourceHarnessError("Cannot measure the fresh supervised worker before launch")
                baseline = sum(row.rss_bytes for row in initial)
                if self.peak.peak_bytes >= c.JOB_BYTES:
                    raise ResourceHarnessError("K13 job memory ceiling reached before worker launch")
                os.write(gate_write, b"1")
                os.close(gate_write)
                gate_write = None
                ticks_per_second = os.sysconf("SC_CLK_TCK")
                while True:
                    self._reap(proc, arm, exits)
                    active = self._sample(arm)
                    now = time.monotonic()
                    longest_interval = max(longest_interval, now-last_sample)
                    last_sample = now
                    if self.peak.swap_peak_bytes:
                        stop_reason = "swap"
                    elif self.peak.peak_bytes >= c.JOB_BYTES:
                        stop_reason = "memory"
                        self.memory_stops += 1
                    elif self.budget.remaining(sum(row.process.cpu_ticks for row in active)
                                               / ticks_per_second) <= .25:
                        stop_reason = "time"
                    if stop_reason is not None:
                        self._stop(proc, arm, exits)
                        break
                    if proc.returncode is not None and not active:
                        break
                    time.sleep(SAMPLE_SECONDS)
                procfs_no_swap()
        except BaseException as error:
            self.measurement_verified = False
            if proc is not None:
                try:
                    self._stop(proc, arm, exits)
                except (OSError, ResourceHarnessError) as cleanup_error:
                    error.add_note(f"Worker cleanup could not be verified: {cleanup_error}")
            raise
        finally:
            for fd in (gate_read, gate_write):
                if fd is not None:
                    os.close(fd)
        return {"label": label, "root_pid": proc.pid, "returncode": proc.returncode,
                "budget_stop": stop_reason == "time", "memory_stop": stop_reason == "memory",
                "swap_stop": stop_reason == "swap", "stop_reason": stop_reason,
                "baseline_bytes_at_spawn": baseline, "job_ceiling_bytes": c.JOB_BYTES,
                "address_space_limit_bytes": ram_limit,
                "isolated_oom": arm.peak_bytes >= c.JOB_BYTES,
                "cpu_seconds": waited_cpu_seconds()-cpu_before, "wall_seconds": time.monotonic()-started,
                "log": str(log), "measurement_verified": True,
                "sample_interval_seconds": SAMPLE_SECONDS, "longest_sample_interval_seconds": longest_interval,
                "reaped_exit_codes": exits, **arm.receipt()}


def require_supervised_worker():
    if (os.environ.get("K13_PROCESS_TREE_METER") != METER or
            os.environ.get("K13_SUPERVISOR_PID") != str(os.getppid()) or os.getsid(0) != os.getpid()):
        raise ResourceHarnessError("K13 worker requires the live process-tree supervisor")


def prove_child_memory(*, directory):
    """Hold three touched allocations concurrently and verify the live sum."""
    directory = Path(directory)
    fixture = directory/"memory_fixture.py"
    fixture.write_text(r"""
import json
import mmap
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

def rss_bytes():
    lines = Path("/proc/self/smaps").read_text().splitlines()
    return sum(int(line.split()[1]) * 1024 for line in lines if line.startswith("Rss:"))

depth = int(sys.argv[1])
if depth == 2:
    os.setsid()
n = (16, 32, 48)[depth] * 1024**2
page = os.sysconf("SC_PAGE_SIZE")
before = rss_bytes()
buf = mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
for i in range(0, n, page):
    buf[i] = 1
print(json.dumps({"pid": os.getpid(), "before": before, "after": rss_bytes(),
                  "touched_bytes": n, "rlimit_as": resource.getrlimit(resource.RLIMIT_AS)[0]}),
      flush=True)
if depth < 2:
    subprocess.run([sys.executable, __file__, str(depth+1)], check=True)
else:
    time.sleep(.35)
""")
    logfile = directory/"process-tree-probe.log"
    with ProcessTreeJob() as job:
        child = job.child("probe-memory", [sys.executable, str(fixture), "0"], logfile)
        job_receipt = job.memory_receipt()
    if child["returncode"] != 0:
        raise ResourceHarnessError("Live process-tree probe failed: " + logfile.read_text())
    obs = [json.loads(line) for line in logfile.read_text().splitlines()]
    measured = child["peak_members_rss_bytes"]
    if len(obs) != 3 or not all(
            obs_row["after"] >= obs_row["before"] + obs_row["touched_bytes"] - 1024**2 and
            measured.get(str(obs_row["pid"]), 0) >= obs_row["after"] - 1024**2 and
            0 < obs_row["rlimit_as"] <= c.JOB_BYTES for obs_row in obs):
        raise ResourceHarnessError(f"Live process-tree sample missed a touched allocation: {obs}; {measured}")
    if (not child["measurement_verified"] or child["sampled_peak_bytes"] != sum(measured.values())
            or child["peak_bytes"] < child["sampled_peak_bytes"]
            or job_receipt["peak_bytes"] < child["peak_bytes"]
            or job_receipt["swap_peak_bytes"] != 0):
        raise ResourceHarnessError("Live process-tree peak or budget accounting did not verify")
    mounts = Path("/proc/self/mountinfo").read_text().splitlines()
    cgroup_mount = next((line.split()[5] for line in mounts if line.split()[4] == "/sys/fs/cgroup"), None)
    return {"child": child, "observed": obs, "job": job_receipt, "cgroup_mount_options": cgroup_mount}

class ChargedTimer:
    """Only explicit product-path segments contribute to the charged B time."""
    def __init__(self, wall_clock=time.monotonic, cpu_clock=time.process_time):
        self.wall_clock, self.cpu_clock = wall_clock, cpu_clock
        self.segments = {}

    @contextmanager
    def measure(self, name):
        w, p = self.wall_clock(), self.cpu_clock()
        try:
            yield
        finally:
            self.add(name, self.wall_clock()-w, self.cpu_clock()-p)

    def add(self, name, wall, cpu, count=1):
        row = self.segments.setdefault(name, {"wall_seconds": 0., "cpu_seconds": 0., "calls": 0})
        row["wall_seconds"] += wall
        row["cpu_seconds"] += cpu
        row["calls"] += count

    def receipt(self):
        return {"segments": self.segments,
                "wall_seconds": sum(r["wall_seconds"] for r in self.segments.values()),
                "cpu_seconds": sum(r["cpu_seconds"] for r in self.segments.values())}


class Watch:
    def __init__(self, path, *, scope, seed=None, arm=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.scope, self.seed, self.arm = scope, seed, arm
        self.meter = ProcessTreePeak()
        self.baseline = self.meter.observe(sample_tree(os.getpid()))

    def peak(self):
        readings = sample_tree(os.getpid())
        self.meter.observe(readings)
        self.meter.reaped(resource.getrusage(resource.RUSAGE_CHILDREN))
        return self.meter.peak_bytes

    def cpu_hours(self):
        offset = float(os.environ.get("K13_SUPERVISOR_CPU_SECONDS", "0"))
        return Budget(prior_cpu_seconds=offset).cpu_seconds()/3600

    def log(self, kind, *, step=0, loss=None, bpb=None, seconds=None, flips_total=None,
            tied_fraction=None, verdicts=None, echo=False, **extra):
        row = {"kind": kind, "scope": self.scope, "seed": self.seed, "arm": self.arm,
               "step": step, "loss": loss, "bpb": bpb, "s/step": seconds, "flips_total": flips_total,
               "CPU_hours": self.cpu_hours(), "Colab_units": None if os.environ.get("COLAB_RELEASE_TAG")
               or os.environ.get("K13_ON_COLAB") else 0.,
               "Colab_units_basis": "operator records actual before/after balance" if
               os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("K13_ON_COLAB") else "not on Colab",
               "baseline_ram_bytes": self.baseline, "peak_ram_bytes": self.peak(),
               "memory_accounting": METER,
               "tied_fraction": tied_fraction, "verdicts": PENDING if verdicts is None else verdicts,
               **extra}
        line = json.dumps(row, sort_keys=True, allow_nan=False)
        with self.path.open("a") as f:
            f.write(line + "\n")
        if echo:
            print("WATCH " + line, flush=True)
        return row


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def timing_gate(projected_cpu_seconds, projected_wall_seconds=None):
    if not math.isfinite(projected_cpu_seconds) or projected_cpu_seconds < 0:
        raise ValueError("invalid CPU projection")
    if projected_wall_seconds is not None and (not math.isfinite(projected_wall_seconds)
                                              or projected_wall_seconds < 0):
        raise ValueError("invalid wall projection")
    if projected_cpu_seconds > c.TIMING_GATE_S:
        return "ABORT_PROJECTED_CPU_ABOVE_3_HOURS"
    if projected_wall_seconds is not None and projected_wall_seconds > c.HARD_SECONDS:
        return "ABORT_PROJECTED_WALL_ABOVE_4_HOURS"
    return "PASS_TIMING_GATE"
