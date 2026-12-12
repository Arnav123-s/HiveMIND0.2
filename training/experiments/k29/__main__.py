"""Build a standalone K29 synthetic check and emit a machine-readable receipt."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

HERE = Path(__file__).resolve().parent
FLAGS = ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-O3", "-ffp-contract=off",
         "-static", "-s", "-fopenmp"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def core_ids():
    # Avoid selecting two SMT siblings of the same core.
    selected = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        selected.setdefault((root / "thread_siblings_list").read_text().strip(), cpu)
    if len(selected) < 4:
        raise RuntimeError("four available CPU cores required")
    return sorted(selected.values())[:4]


def preflight(tmp):
    binary = tmp / "preflight"
    source = HERE / "preflight.cpp"
    subprocess.run(["g++", *FLAGS, source, "-o", binary], check=True)
    cores = core_ids()
    env = dict(os.environ, OMP_NUM_THREADS="4", OMP_DYNAMIC="FALSE", OMP_PLACES="threads",
               OMP_PROC_BIND="TRUE", OMP_TARGET_OFFLOAD="DISABLED")
    cpu_list = ",".join(map(str, cores))
    start = time.monotonic()
    raw = subprocess.check_output(["taskset", "-c", cpu_list, binary], env=env, cwd=tmp)
    elapsed = time.monotonic() - start
    run = json.loads(raw)
    trace = tmp / "trace.bin"
    if trace.stat().st_size != run["replay_frames"] * 256 * 7 * 8:
        raise RuntimeError("incomplete trace")
    if run["worker_cpus"] != cores or run["decode_B_per_s"] < 40:
        raise RuntimeError("four-core decode gate")
    if run["max_abs_logit_error"] != 0 or run["max_abs_probability_error"] != 0:
        raise RuntimeError("zero-count parity")

    # Independent layout calculation, checked against the compiled sizeof.
    parts = dict(occupancy=5 * (2**22 // 8), block_heads=5 * (2**22 // 128) * 4,
                 full_tags=1_000_000 * 8, counts=1_000_000 * 8, links=1_000_000 * 4)
    if sum(parts.values()) != run["table_bytes"]:
        raise RuntimeError("unaccounted table storage")
    executable = binary.stat().st_size
    state = run["table_bytes"] + run["counter_object_bytes"]
    charge = executable + state + run["distribution_buffer_bytes"]
    if charge > 25_000_000 or 8 * charge >= 1_000_000_000 or run["peak_rss_bytes"] >= 10**10:
        raise RuntimeError("component size or RSS limit exceeded")
    cgroup = Path("/sys/fs/cgroup")
    limits = {k: (cgroup / k).read_text().strip()
              for k in ("memory.max", "memory.swap.max", "cpu.max")}
    return {
        "status": "PASS", "scope": "synthetic counter and fixed mixer only",
        "cpu": platform.machine(), "host_cgroup_limits": limits,
        "compiler": subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
        "flags": FLAGS, "wall_seconds": elapsed, **run,
        "trace_sha256": sha256(trace), "executable_sha256": sha256(binary),
        "source_sha256": {p.name: sha256(p) for p in (source, HERE / "counter.hpp", Path(__file__))},
        "table_parts_bytes": parts, "executable_bytes": executable,
        "reserved_counter_bytes": state, "charged_bytes": charge,
        "charged_bits": 8 * charge, "remaining_static_bytes": 25_000_000 - charge,
        "gpu_seconds": 0, "kaggle_cpu_seconds": 0,
    }


if __name__ == "__main__":
    if sys.argv[1:] != ["preflight"]:
        raise SystemExit("usage: python -m training.experiments.k29 preflight")
    with TemporaryDirectory(prefix="k29-") as folder:
        print(json.dumps(preflight(Path(folder)), indent=2, sort_keys=True, allow_nan=False))
