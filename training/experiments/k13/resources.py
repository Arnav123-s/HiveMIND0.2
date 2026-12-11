"""Linux process-tree resource accounting; never substitute an RSS estimate for a gate."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import uuid

from . import config as c

THREAD_ENV = {
    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
    "OMP_DYNAMIC": "FALSE", "MKL_DYNAMIC": "FALSE", "CUDA_VISIBLE_DEVICES": "",
    "PYTHONHASHSEED": "0",
}
CGROUP_ROOT = Path("/sys/fs/cgroup")
PENDING = {"recovery": "INCONCLUSIVE", "lock": "INCONCLUSIVE", "overall": "INCONCLUSIVE"}


class ResourceHarnessError(RuntimeError):
    pass


def cpu_environment():
    os.environ.update(THREAD_ENV)


def pin_cpu():
    # Keep all workers on the same allowed logical CPU, even on multi-core hosts.
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})


def current_cgroup():
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            return CGROUP_ROOT / line.split("::", 1)[1].lstrip("/")
    raise ResourceHarnessError("K13 requires Linux cgroup v2")


def read_number(path):
    return int(Path(path).read_text().strip())


def read_kv(path):
    return {k: int(v) for k, v in (line.split() for line in Path(path).read_text().splitlines())}


def group_cpu(path):
    return read_kv(Path(path) / "cpu.stat")["usage_usec"] / 1_000_000


def group_peak(path):
    """Read the measured high-water mark, NOT memory.max or a sampling proxy."""
    return read_number(Path(path) / "memory.peak")


def group_current(path):
    return read_number(Path(path) / "memory.current")


def rss_current():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise ResourceHarnessError("VmRSS unavailable")


def rss_peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def effective_job_bytes():
    # memory.max is a page counter. Round DOWN so its readback can never
    # exceed the registered decimal 10 GB ceiling.
    page = os.sysconf("SC_PAGE_SIZE")
    return c.JOB_BYTES // page * page


def set_control(path, name, value):
    target = Path(path) / name
    target.write_text(str(value))
    if target.read_text().strip() != str(value):
        raise ResourceHarnessError(f"cgroup control readback failed: {target}")


class Budget:
    """Aggregate CPU (including descendants) plus supervisor CPU and real wall time."""
    def __init__(self, start_wall=None, job=None, hard_seconds=c.HARD_SECONDS, reserve_seconds=0., prior_cpu_seconds=0.):
        self.start_wall = time.monotonic() if start_wall is None else start_wall
        self.job = job
        self.hard_seconds = hard_seconds
        self.reserve_seconds = reserve_seconds
        self.prior_cpu_seconds = prior_cpu_seconds

    def cpu_seconds(self):
        if self.job is not None:
            return self.prior_cpu_seconds + time.process_time() + group_cpu(self.job)
        return self.prior_cpu_seconds + time.process_time() + sum((resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime,
                                          resource.getrusage(resource.RUSAGE_CHILDREN).ru_stime))

    def wall_seconds(self):
        return time.monotonic() - self.start_wall

    def remaining(self):
        return min(self.hard_seconds - self.cpu_seconds(), self.hard_seconds - self.wall_seconds()) - self.reserve_seconds

    def receipt(self):
        return {"cpu_seconds": self.cpu_seconds(), "CPU_hours": self.cpu_seconds()/3600,
                "wall_seconds": self.wall_seconds(), "hard_seconds": self.hard_seconds,
                "reporting_reserve_seconds": self.reserve_seconds}


class CgroupJob:
    """Own one new cgroup subtree in an already delegated v2 parent.

    Only controls in this new subtree are modified. The supervisor stays outside
    so it can observe OOM events and write a receipt after a worker dies.
    Every worker (including tests/benchmark/research) is placed in its own leaf
    *before exec*, with all descendants inheriting that placement.
    """
    def __init__(self, parent=None):
        self.parent = Path(parent or os.environ.get("K13_CGROUP_PARENT") or current_cgroup()).resolve()
        self.path = self.parent / ("k13-" + uuid.uuid4().hex[:12])
        self.budget = None

    def __enter__(self):
        try:
            self.parent.relative_to(CGROUP_ROOT.resolve())
            if not (self.parent / "cgroup.controllers").is_file():
                raise ResourceHarnessError("not a real cgroup v2 parent")
            self.path.mkdir()
            set_control(self.path, "memory.max", effective_job_bytes())
            set_control(self.path, "memory.swap.max", 0)
            set_control(self.path, "cpu.max", "100000 100000")
            (self.path / "cgroup.subtree_control").write_text("+memory +cpu")
            if not {"memory", "cpu"} <= set((self.path / "cgroup.subtree_control").read_text().split()):
                raise ResourceHarnessError("memory/cpu controllers not delegated")
            group_peak(self.path)
            group_cpu(self.path)
            return self
        except (OSError, ValueError, ResourceHarnessError) as exc:
            if self.path.is_dir():
                try:
                    self.path.rmdir()
                except OSError:
                    pass
            raise ResourceHarnessError(
                f"Cannot create verified K13 job under {self.parent}: {exc}. "
                "A writable cgroup v2 parent with memory/cpu controllers enabled is required.") from exc

    def __exit__(self, *_):
        self.path.rmdir()

    def memory_receipt(self):
        return {"requested_job_ceiling_bytes": c.JOB_BYTES,
                "memory_max": read_number(self.path / "memory.max"),
                "swap_max": read_number(self.path / "memory.swap.max"),
                "peak_bytes": group_peak(self.path), "events": read_kv(self.path/"memory.events")}

    def child(self, label, command, logfile, *, env=None, budget=None):
        """Run sequentially with a new measured leaf; return receipt even on budget/OOM stop."""
        budget = budget or self.budget or Budget(job=self.path)
        if budget.remaining() <= .25:
            raise ResourceHarnessError("hard budget exhausted before worker launch")
        leaf = self.path / (label + "-" + uuid.uuid4().hex[:8])
        leaf.mkdir()
        proc = None
        timed_out = False
        started = time.monotonic()
        log = Path(logfile)
        log.parent.mkdir(parents=True, exist_ok=True)
        try:
            set_control(leaf, "memory.max", effective_job_bytes())
            set_control(leaf, "memory.swap.max", 0)
            set_control(leaf, "memory.oom.group", 1)
            before = group_current(leaf)
            initial_peak = group_peak(leaf)
            child_env = {**os.environ, **THREAD_ENV, **(env or {}),
                         "K13_ACTIVE_CGROUP": str(leaf), "K13_JOB_CGROUP": str(self.path),
                         "K13_CGROUP_PARENT": str(self.path),
                         "K13_SUPERVISOR_CPU_SECONDS": str(budget.prior_cpu_seconds+time.process_time())}
            # Kernel per-process CPU fallback; the supervisor additionally
            # measures aggregate tree CPU and wall time every 100 ms below.
            remaining_cpu = max(1, math.floor(budget.hard_seconds - budget.cpu_seconds() - budget.reserve_seconds))

            def enter_leaf():
                (leaf / "cgroup.procs").write_text(str(os.getpid()))
                pin_cpu()
                inherited = resource.getrlimit(resource.RLIMIT_CPU)[1]
                limit = remaining_cpu if inherited == resource.RLIM_INFINITY else min(remaining_cpu, inherited)
                resource.setrlimit(resource.RLIMIT_CPU, (limit, limit))

            with log.open("w", buffering=1) as out:
                proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT,
                                        env=child_env, start_new_session=True, preexec_fn=enter_leaf)
                try:
                    while proc.poll() is None:
                        # A single CPU is allowed. Stop before the limit with
                        # a margin larger than the polling interval.
                        if budget.remaining() <= .25:
                            timed_out = True
                            self._kill(leaf, proc)
                            break
                        time.sleep(.1)
                    returncode = proc.wait()
                except BaseException:
                    self._kill(leaf, proc)
                    proc.wait()
                    raise
            peak = group_peak(leaf)
            events = read_kv(leaf / "memory.events")
            local = read_kv(leaf / "memory.events.local")
            # Parent/job OOM alone is not evidence that this particular arm
            # hit its own limit. Require the local limit/oom event and a kill.
            isolated_oom = bool(local.get("max", 0) and local.get("oom", 0)
                                and local.get("oom_kill", 0))
            return {"label": label, "returncode": returncode, "budget_stop": timed_out,
                    "baseline_bytes_at_spawn": before, "initial_peak_bytes": initial_peak,
                    "peak_bytes": peak, "memory_max": read_number(leaf/"memory.max"),
                    "swap_max": read_number(leaf/"memory.swap.max"),
                    "memory_events": events, "memory_events_local": local,
                    "isolated_oom": isolated_oom, "cpu_seconds": group_cpu(leaf),
                    "wall_seconds": time.monotonic()-started, "log": str(log),
                    "measurement": "fresh child cgroup v2 memory.peak"}
        finally:
            if proc is not None and proc.poll() is None:
                self._kill(leaf, proc)
                proc.wait()
            # No descendant may remain after a worker exits.
            if (leaf / "cgroup.events").exists() and read_kv(leaf / "cgroup.events").get("populated"):
                (leaf / "cgroup.kill").write_text("1")
                deadline = time.monotonic() + 2
                while read_kv(leaf / "cgroup.events").get("populated") and time.monotonic() < deadline:
                    time.sleep(.02)
            leaf.rmdir()

    @staticmethod
    def _kill(leaf, proc):
        try:
            (leaf / "cgroup.kill").write_text("1")
        except OSError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def prove_child_memory(parent=None, *, directory):
    """Live pre-flight: a descendant touches 32 MiB, then exits.

    Prove placement, measured growth and persistent high water while the cap is
    unchanged, with a fresh leaf per invocation. No simulated cgroup qualifies.
    """
    code = r"""
import json, os, subprocess, sys
from pathlib import Path
p = Path(os.environ["K13_ACTIVE_CGROUP"])
def n(key): return int((p / key).read_text())
assert os.getpid() in [int(x) for x in (p / "cgroup.procs").read_text().split()]
before = n("memory.peak")
# Descendant inherits the leaf; touch pages instead of just reserving VA.
sub = 'import os; from pathlib import Path; p=Path(os.environ["K13_ACTIVE_CGROUP"]); assert os.getpid() in [int(x) for x in (p/"cgroup.procs").read_text().split()]; a=bytearray(32*1024*1024); a[::4096]=bytes([1])*(len(a)//4096)'
subprocess.run([sys.executable, "-c", sub], check=True)
print(json.dumps({"before":before, "after":n("memory.peak"), "current":n("memory.current"), "limit":n("memory.max"), "swap_max":n("memory.swap.max")}), flush=True)
"""
    logfile = Path(directory) / "cgroup-probe.log"
    with CgroupJob(parent) as job:
        r = job.child("probe-memory", [sys.executable, "-c", code], logfile)
        job_rec = job.memory_receipt()
    if r["returncode"] != 0:
        raise ResourceHarnessError("live cgroup probe failed: " + logfile.read_text())
    obs = json.loads(logfile.read_text())
    if not (obs["after"] >= obs["before"] + 16*1024*1024 and
            obs["after"] >= obs["current"] and obs["after"] < obs["limit"] == effective_job_bytes() and
            r["peak_bytes"] >= obs["after"] and obs["swap_max"] == 0 and
            job_rec["memory_max"] == effective_job_bytes() and job_rec["swap_max"] == 0):
        raise ResourceHarnessError("peak did not measure touched descendant pages: " + repr(obs))
    return {"child": r, "observed": obs, "job": job_rec}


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
        leaf = os.environ.get("K13_ACTIVE_CGROUP")
        self.leaf = Path(leaf) if leaf else None
        if self.leaf is not None:
            # Reject stale/forged measurement paths; record the actual leaf.
            if os.getpid() not in [int(i) for i in (self.leaf/"cgroup.procs").read_text().split()]:
                raise ResourceHarnessError("worker not in declared child cgroup")
        self.baseline = group_current(self.leaf) if self.leaf else rss_current()
        self._self_peak = self.baseline

    def peak(self):
        if self.leaf is not None:
            return group_peak(self.leaf)
        # VmRSS and ru_maxrss are distinct Linux counters and may differ by
        # a few pages. Report the max of measured instantaneous and kernel
        # self high-water observations, on this diagnostic path only.
        self._self_peak = max(self._self_peak, rss_current(), rss_peak())
        return self._self_peak

    def cpu_hours(self):
        job = os.environ.get("K13_JOB_CGROUP")
        if job:
            secs = group_cpu(job) + float(os.environ.get("K13_SUPERVISOR_CPU_SECONDS", "0"))
        else:
            secs = Budget().cpu_seconds() + float(os.environ.get("K13_PRIOR_CPU_SECONDS", "0"))
        return secs/3600

    def log(self, kind, *, step=0, loss=None, bpb=None, seconds=None, flips_total=None,
            tied_fraction=None, verdicts=None, echo=False, **extra):
        row = {"kind": kind, "scope": self.scope, "seed": self.seed, "arm": self.arm,
               "step": step, "loss": loss, "bpb": bpb, "s/step": seconds, "flips_total": flips_total,
               "CPU_hours": self.cpu_hours(), "Colab_units": None if os.environ.get("COLAB_RELEASE_TAG")
               or os.environ.get("K13_ON_COLAB") else 0.,
               "Colab_units_basis": "operator records actual before/after balance" if
               os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("K13_ON_COLAB") else "not on Colab",
               "baseline_ram_bytes": self.baseline, "peak_ram_bytes": self.peak(),
               "memory_accounting": "child cgroup memory.peak" if self.leaf else
               "self RSS only; NOT eligible for scientific RAM gate",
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
