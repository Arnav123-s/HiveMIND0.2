"""Linux supervisor for serial, isolated K25 workers. Keep Torch out of the parent."""

import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import tempfile
import time


# Identical ceilings for every host. Project with a margin and also stop live.
CPU_LIMIT = 10800
WALL_LIMIT = 12600
ARM_LIMIT = 240
SETUP_LIMIT = 1800
BYTE_LIMIT = 10_000_000_000
ONE_CPU = {
    "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1", "BLIS_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
    "OMP_DYNAMIC": "FALSE", "MKL_DYNAMIC": "FALSE", "CUDA_VISIBLE_DEVICES": "",
    "PYTHONHASHSEED": "0", "MALLOC_ARENA_MAX": "1",
    # Pin CPU math before Torch imports. Tiny rounding differences can flip a vote.
    "ATEN_CPU_CAPABILITY": "avx2", "MKL_CBWR": "COMPATIBLE",
    "ONEDNN_MAX_CPU_ISA": "AVX2", "ONEDNN_DEFAULT_FPMATH_MODE": "STRICT",
}
TICKS = os.sysconf("SC_CLK_TCK")


def _check(cpu_s, peak_bytes, swap_bytes):
    if not 0 <= cpu_s < CPU_LIMIT:
        raise RuntimeError("CPU budget exhausted")
    if not 0 < peak_bytes < BYTE_LIMIT:
        raise RuntimeError("RSS limit or missing measurement")
    if swap_bytes:
        raise RuntimeError("swap detected")


def _stat(root):
    # /proc/PID/stat field 2 can contain spaces and parentheses.
    return (root / "stat").read_bytes().rsplit(b")", 1)[1].split()


def _sample(pid):
    """CPU ticks include waited children. Sum live high-water marks conservatively."""
    # Resolve PPIDs even on kernels that omit /proc/PID/task/TID/children.
    families = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdecimal():
            try:
                fields = _stat(entry)
            except (FileNotFoundError, ProcessLookupError):
                continue
            families.setdefault(int(fields[1]), []).append(int(entry.name))
    ticks = peak = swap = 0
    tree = [pid]
    for member in tree:
        tree.extend(families.get(member, ()))
        root = Path("/proc") / str(member)
        try:
            fields = _stat(root)
            if fields[0] in (b"Z", b"X"):
                continue
            ticks += sum(map(int, fields[11:15]))
            for attempt in range(40):
                status = (root / "status").read_text().splitlines()
                memory = {k: int(v) * 1024 for k, v, unit in
                          (line.split() for line in status if line.startswith(("VmHWM:", "VmSwap:")))
                          if unit == "kB"}
                if len(memory) == 2:
                    peak += memory["VmHWM:"]
                    swap += memory["VmSwap:"]
                    break
                # The address space can disappear just before zombie state.
                if _stat(root)[0] in (b"Z", b"X"):
                    break
                time.sleep(.002)
            else:
                raise RuntimeError(f"unverified process memory for {member}: {memory} state {_stat(root)[0]}")
        except (ProcessLookupError, FileNotFoundError):
            if root.exists():
                raise RuntimeError("incomplete worker measurement")
    return ticks, peak, swap


class Meter:
    """Run from a dedicated supervisor. Charge setup, subprocesses and reporting."""

    def __init__(self, prior_cpu_s=0.0, prior_wall_s=0.0):
        if not math.isfinite(prior_cpu_s) or prior_cpu_s < 0:
            raise ValueError("invalid prior CPU charge")
        if not math.isfinite(prior_wall_s) or prior_wall_s < 0:
            raise ValueError("invalid prior wall charge")
        self.prior_wall = prior_wall_s
        self.prior = prior_cpu_s
        self.start = int(_stat(Path("/proc/self"))[19]) / TICKS
        self.core = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {self.core})
        self.child_peak = 0
        self.totals()

    def totals(self):
        children = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu = self.prior + time.process_time() + children.ru_utime + children.ru_stime
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 + self.child_peak
        # Require a swap-free host, including for workers shorter than a sample.
        swaps = Path("/proc/swaps").read_text().splitlines()
        if len(swaps) != 1 or not swaps[0].startswith("Filename"):
            raise RuntimeError("cannot certify zero swap")
        _check(cpu, peak, 0)
        wall = self.prior_wall + time.clock_gettime(time.CLOCK_BOOTTIME) - self.start
        if not 0 <= wall < WALL_LIMIT:
            raise RuntimeError("wall budget exhausted")
        return dict(cpu_s=cpu, wall_s=wall,
                    peak_bytes=peak, swap_bytes=0)

    def run(self, argv, *, env=None, arm=False, setup=False):
        """Wait via wait4, never a shared lifetime high-water mark or a bounded pipe."""
        self.totals()
        start = time.monotonic()
        peak = 0
        with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
            proc = subprocess.Popen(argv, env={**os.environ, **(env or {}), **ONE_CPU},
                                    stdout=out, stderr=err, start_new_session=True)
            try:
                while True:
                    pid, status, usage = os.wait4(proc.pid, os.WNOHANG)
                    if pid:
                        proc.returncode = os.waitstatus_to_exitcode(status)
                        break
                    ticks, hwm, swap = _sample(proc.pid)
                    peak = max(peak, hwm)
                    self.child_peak = max(self.child_peak, peak)
                    job = self.totals()
                    # Leave room for polling latency and kernel clock quantization.
                    _check(job["cpu_s"] + ticks / TICKS + .2, job["peak_bytes"], swap)
                    if arm and ticks / TICKS + .2 >= ARM_LIMIT:
                        raise RuntimeError("per-arm CPU exhausted")
                    if setup and job["cpu_s"] + ticks / TICKS + .2 >= SETUP_LIMIT:
                        raise RuntimeError("setup CPU exhausted")
                    time.sleep(.075)
            finally:
                if proc.returncode is None:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
            cpu = usage.ru_utime + usage.ru_stime
            wall = time.monotonic() - start
            peak = max(peak, usage.ru_maxrss * 1024)
            self.child_peak = max(self.child_peak, peak)
            out.seek(0)
            stdout = out.read().decode()
            totals = self.totals()
            if arm and cpu >= ARM_LIMIT:
                raise RuntimeError("per-arm CPU exhausted")
            if setup and totals["cpu_s"] >= SETUP_LIMIT:
                raise RuntimeError("setup CPU exhausted")
            if proc.returncode:
                err.seek(0)
                raise RuntimeError(f"worker exit {proc.returncode}\n{stdout}\n{err.read().decode()}")
            if min(cpu, wall, peak) <= 0:
                raise RuntimeError("missing worker measurement")
            return stdout, dict(cpu_s=cpu, wall_s=wall, peak_bytes=peak, swap_bytes=0)
