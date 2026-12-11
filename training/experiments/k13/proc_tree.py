"""Linux resident memory accounting for an owned process tree."""
from collections import defaultdict
from dataclasses import dataclass
import os
from pathlib import Path
import resource
import time

PROC = Path("/proc")
METER = "linux_procfs_tree_rss_wait4"
SAMPLE_SECONDS = 0.02


class ResourceHarnessError(RuntimeError):
    pass


@dataclass(frozen=True)
class Process:
    pid: int
    parent: int
    start_ticks: int
    state: bytes
    cpu_ticks: int

    @property
    def exited(self):
        return self.state in (b"Z", b"X", b"x")


def process(pid):
    try:
        stat = (PROC / str(pid) / "stat").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return None
    _, delimiter, tail = stat.rpartition(b")")
    fields = tail.split()
    if not delimiter or len(fields) < 20:
        raise ResourceHarnessError(f"Cannot parse /proc/{pid}/stat")
    # utime, stime, cutime and cstime include work of already-waited children.
    return Process(pid, int(fields[1]), int(fields[19]), fields[0],
                   sum(int(fields[i]) for i in range(11, 15)))


def descendants(root_pid):
    """Resolve descendants from PPIDs, including children of nonleader threads.

    An orphan adopted by the supervisor stays in the scope even if it created
    a new session. Only the job's processes are opened for memory accounting.
    """
    by_parent = defaultdict(list)
    root = None
    try:
        for entry in PROC.iterdir():
            if not entry.name.isdecimal():
                continue
            try:
                info = process(int(entry.name))
            except PermissionError:
                # A hidepid mount can hide unrelated accounts. Our workers
                # run under the supervisor's UID, which must be inspectable.
                try:
                    if entry.stat().st_uid in (os.getuid(), os.geteuid()):
                        raise
                except FileNotFoundError:
                    pass
                continue
            if info is not None:
                by_parent[info.parent].append(info)
                if info.pid == root_pid:
                    root = info
    except OSError as error:
        raise ResourceHarnessError(f"Process tree discovery failed: {error}") from error
    if root is None or root.exited:
        raise ResourceHarnessError(f"Cannot inspect process-tree root PID {root_pid}")
    result = [root]
    seen = {root_pid}
    for info in result:
        for child in by_parent[info.pid]:
            if child.pid not in seen:
                seen.add(child.pid)
                result.append(child)
    return result


def _byte_fields(raw, keys):
    totals = {k: 0 for k in keys}
    seen = set()
    for line in raw.splitlines():
        key, _, value = line.partition(b":")
        if key in totals:
            fields = value.split()
            if len(fields) != 2 or fields[1] != b"kB":
                raise ResourceHarnessError(f"Invalid procfs memory field {key!r}")
            size = int(fields[0])
            if size < 0:
                raise ResourceHarnessError(f"Negative procfs memory field {key!r}")
            totals[key] += size * 1024
            seen.add(key)
    if seen != set(keys):
        raise ResourceHarnessError(f"Missing procfs memory fields {set(keys) - seen}")
    return tuple(totals[k] for k in keys)


def resident_bytes(pid):
    """RSS and swap from page-table accounting, in bytes."""
    path = PROC / str(pid)
    try:
        raw = (path / "smaps_rollup").read_bytes()
    except FileNotFoundError:
        raw = (path / "smaps").read_bytes()  # Older kernels expose each mapping.
    return _byte_fields(raw, (b"Rss", b"Swap"))


def _same_live_process(expected):
    current = process(expected.pid)
    return current is not None and not current.exited and current.start_ticks == expected.start_ticks


@dataclass(frozen=True)
class Resident:
    process: Process
    rss_bytes: int
    swap_bytes: int
    high_water_bytes: int


def sample_tree(root_pid):
    """Read precise RSS for each live member. A proven exit is a normal race."""
    readings = []
    for info in descendants(root_pid):
        if info.exited:
            continue
        for attempt in range(4):
            try:
                rss, swap = resident_bytes(info.pid)
                (high_water,) = _byte_fields(
                    (PROC / str(info.pid) / "status").read_bytes(), (b"VmHWM",))
            except (OSError, ValueError, ResourceHarnessError) as error:
                # An open procfs file can return ESRCH while stat still
                # reports a live task. A missing file (ENOENT) alone is
                # ambiguous: verify that the child itself disappeared.
                if info.pid != root_pid and (isinstance(error, ProcessLookupError)
                                             or not _same_live_process(info)):
                    break
                # Exit/exec can detach the address space a few ticks before
                # stat reports a zombie. Wait briefly to verify the transition.
                if attempt < 3 and isinstance(error, (FileNotFoundError, ProcessLookupError,
                                                       ResourceHarnessError)):
                    time.sleep(.004)
                    continue
                raise ResourceHarnessError(
                    f"Cannot measure live PID {info.pid} in process tree {root_pid}: {error}") from error
            if _same_live_process(info):
                readings.append(Resident(info, rss, swap, high_water))
            break
    # A lost procfs mount during child reads must never look like mass exit.
    if (not readings or readings[0].process.pid != root_pid
            or not _same_live_process(readings[0].process)):
        raise ResourceHarnessError(f"No resident sample for process-tree root PID {root_pid}")
    return readings


class ProcessTreePeak:
    """Track simultaneous RSS samples and kernel lifetime high-water values.

    RSS is counted per process, so shared mappings can appear in more than
    one member. Kernel HWM covers a single process between samples. Linux
    wait4 also carries the maximum RSS of children waited by that process.
    """
    def __init__(self):
        self.sampled_peak_bytes = self.kernel_high_water_bytes = 0
        self.samples = self.max_live_processes = self.swap_peak_bytes = 0
        self.peak_members = {}
        self.pids = set()

    @property
    def peak_bytes(self):
        return max(self.sampled_peak_bytes, self.kernel_high_water_bytes)

    def observe(self, readings):
        self.samples += 1
        self.max_live_processes = max(self.max_live_processes, len(readings))
        self.pids.update(row.process.pid for row in readings)
        rss = sum(row.rss_bytes for row in readings)
        if rss > self.sampled_peak_bytes:
            self.sampled_peak_bytes = rss
            self.peak_members = {str(row.process.pid): row.rss_bytes for row in readings}
        self.swap_peak_bytes = max(self.swap_peak_bytes, sum(row.swap_bytes for row in readings))
        self.kernel_high_water_bytes = max(
            self.kernel_high_water_bytes, max((row.high_water_bytes for row in readings), default=0))
        return rss

    def reaped(self, usage):
        self.kernel_high_water_bytes = max(self.kernel_high_water_bytes, usage.ru_maxrss * 1024)

    def receipt(self):
        return {
            "measurement": METER, "peak_bytes": self.peak_bytes,
            "sampled_peak_bytes": self.sampled_peak_bytes,
            "kernel_high_water_bytes": self.kernel_high_water_bytes,
            "peak_members_rss_bytes": self.peak_members,
            "observed_pids": sorted(self.pids), "samples": self.samples,
            "max_live_processes": self.max_live_processes, "swap_peak_bytes": self.swap_peak_bytes,
        }


def waited_cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime
