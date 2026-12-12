"""Linux two-arm CPU runner. Only the coordinator reads /proc during timing."""
import ctypes
import importlib
import itertools
import json
import math
import os
from pathlib import Path
import resource
import signal
import socket
import sys
import tempfile
import time


RAM = 10_000_000_000
POLL_S = .05
TICKS = os.sysconf("SC_CLK_TCK")
ARMS = ("control", "treatment")


def _topology(cpu):
    root = Path(f"/sys/devices/system/cpu/cpu{cpu}")
    core = [int((root / "topology" / key).read_text())
            for key in ("physical_package_id", "core_id")]
    if min(core) < 0:
        raise ValueError("unknown physical core")
    l2 = next(((cache / "shared_cpu_list").read_text().strip()
               for cache in sorted((root / "cache").glob("index*"))
               if (cache / "level").read_text().strip() == "2"), None)
    return dict(cpu=cpu, physical_core=core, l2=l2)


def _cores():
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.exists():
        cap, period = quota.read_text().split()
        if cap != "max" and int(cap) < 2 * int(period):
            raise ValueError("two full CPU lanes required by quota")
    return {i: _topology(i) for i in sorted(os.sched_getaffinity(0))}


def choose_cpus():
    """Prefer separate L2 caches. Never fall back to two SMT siblings."""
    cores = _cores()
    pairs = ((a, b) for a, b in itertools.combinations(cores, 2)
             if cores[a]["physical_core"] != cores[b]["physical_core"])
    return min(pairs, key=lambda pair: len({cores[i]["l2"] for i in pair} - {None}) != 2)


class _Barrier:
    """One atomic packet per side per rendezvous, independent of monitoring."""
    def __init__(self):
        self.sock = socket.socket(fileno=3)
        self.waits = 0

    def wait(self):
        packet = self.waits.to_bytes(8, "little")
        self.sock.sendall(packet)
        if self.sock.recv(8) != packet:
            raise RuntimeError("lost or mismatched partner")
        self.waits += 1


def _child(config):
    # Terminate even if the coordinator dies between exec and prctl.
    if ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != config["parent"]:
        raise RuntimeError("missing coordinator")
    cpu = config["cpu"]
    os.sched_setaffinity(0, {cpu})
    module = importlib.import_module(config["module"])
    worker = getattr(module, config["worker"])
    barrier = _Barrier()
    result = worker(config["seed"], config["treated"], barrier, config["args"])
    if not barrier.waits or os.sched_getaffinity(0) != {cpu} or not isinstance(result, dict):
        raise ValueError("unsynchronized, unpinned or invalid result")
    receipt = dict(result=result, waits=barrier.waits)
    Path(config["path"]).write_text(json.dumps(receipt, allow_nan=False))


def _spawn(config, sock):
    # No pool, queue feeder or third resource-tracker process. FD 3 is the peer.
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path), CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", PYTHONHASHSEED="0")
    argv = [sys.executable, __file__, json.dumps(config, allow_nan=False)]
    return os.posix_spawn(sys.executable, argv, env,
                          file_actions=[(os.POSIX_SPAWN_DUP2, sock.fileno(), 3)])


def _sample(pid):
    # Do not reap before sampling. Linux zombies lose Vm* lines but retain
    # their kernel watermarks and CPU accounting in wait4.
    proc = Path(f"/proc/{pid}")
    fields = dict(line.split(":", 1) for line in (proc / "status").read_text().splitlines())
    if "VmSwap" not in fields and pid != os.getpid():
        # Task may have released its mm just before entering zombie state.
        # Permit that transition only if waitid confirms actual exit.
        for _ in range(100):
            if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                return 0, 0.
            time.sleep(.001)
        raise RuntimeError("missing memory accounting for live worker")
    if int(fields["VmSwap"].split()[0]):
        raise RuntimeError("observed swap")
    stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    return int(fields["VmHWM"].split()[0]) * 1024, (int(stat[11]) + int(stat[12])) / TICKS


def run_pair(worker, seed, index, cpus, args, *, timeout=600, cpu_budget=1200, ram_limit=RAM):
    """Run one matched seed. Worker and arguments must be importable and JSON-safe.

    Call barrier.wait() *before* starting every timed interval. Even indices
    assign control to lane 0, odd indices reverse the placement. CPU and RAM
    include the coordinator, both workers, imports, scoring and exit.
    """
    cores = _cores()
    if (len(cpus) != 2 or any(type(i) != int or i not in cores for i in cpus)
            or cores[cpus[0]]["physical_core"] == cores[cpus[1]]["physical_core"]):
        raise ValueError("need two distinct physical cores in the allowed mask")
    if (any(type(i) != int or not 0 <= i < 2**64 for i in (seed, index))
            or not all(0 < x < math.inf for x in (timeout, cpu_budget))
            or not 0 < ram_limit <= RAM):
        raise ValueError("invalid seed, index or resource budget")
    start, cpu_start = time.monotonic(), time.process_time()
    active, rows, output = {}, {}, {}
    polls = 0

    def check_budget():
        parent_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        peak = parent_peak + sum(row["peak_bytes"] for row in rows.values())
        wall = time.monotonic() - start
        cpu = time.process_time() - cpu_start + sum(row["cpu_s"] for row in rows.values())
        if peak >= ram_limit or wall > timeout or cpu > cpu_budget:
            raise RuntimeError(f"pair over budget: {peak} bytes, {wall:.3f}s wall, {cpu:.3f}s CPU")
        return dict(parent_peak_bytes=parent_peak, peak_bytes=peak, wall_s=wall, cpu_s=cpu,
                    swap_bytes=0, polls=polls, **rows)

    with tempfile.TemporaryDirectory(prefix="k20b-") as folder:
        try:
            left, right = socket.socketpair(type=socket.SOCK_SEQPACKET)
            with left, right:
                for i, arm in enumerate(ARMS):
                    lane = (index + i) % 2
                    cpu = cpus[lane]
                    rows[arm] = dict(cores[cpu], lane=lane, peak_bytes=0, swap_bytes=0, cpu_s=0.)
                    config = dict(module=worker.__module__, worker=worker.__name__, cpu=cpu,
                                  parent=os.getpid(), seed=seed, treated=bool(i), args=args,
                                  path=str(Path(folder) / arm))
                    active[_spawn(config, (left, right)[i])] = arm
            spare = cores.keys() - set(cpus)
            if spare:
                os.sched_setaffinity(0, spare)
            while active:
                polls += 1
                _sample(os.getpid())
                for pid, arm in list(active.items()):
                    row = rows[arm]
                    peak, seconds = _sample(pid)
                    done, status, usage = os.wait4(pid, os.WNOHANG)
                    if done:
                        del active[pid]
                        if status:
                            raise RuntimeError(f"{arm} failed, exit {os.waitstatus_to_exitcode(status)}")
                        peak, seconds = usage.ru_maxrss * 1024, usage.ru_utime + usage.ru_stime
                    row.update(peak_bytes=max(row["peak_bytes"], peak), cpu_s=seconds)
                check_budget()
                if active:
                    time.sleep(POLL_S)
            for arm in ARMS:
                receipt = json.loads((Path(folder) / arm).read_text())
                output[arm] = receipt["result"]
                rows[arm]["waits"] = receipt["waits"]
            if rows["control"]["waits"] != rows["treatment"]["waits"]:
                raise RuntimeError("barrier mismatch")
        finally:
            for pid in active:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            os.sched_setaffinity(0, set(cores))
    return dict(**output, resources=check_budget())


if __name__ == "__main__":
    _child(json.loads(sys.argv[1]))
