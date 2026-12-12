"""Identical process launch and pre-forward rendezvous for pilots and SCREEN."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

import decision as d


def physical_cores():
    """Use only disjoint, self-consistent Linux thread sibling lists."""
    allowed = sorted(os.sched_getaffinity(0))
    d.check(allowed, "empty CPU affinity")
    first = None
    for cpu in allowed:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        try:
            siblings = set()
            for part in path.read_text().strip().split(","):
                if not re.fullmatch(r"[0-9]+(-[0-9]+)?", part):
                    raise ValueError
                ends = list(map(int, part.split("-")))
                if ends[0] > ends[-1]:
                    raise ValueError
                siblings.update(range(ends[0], ends[-1]+1))
        except (OSError, ValueError):
            continue
        if cpu not in siblings:
            continue
        if first is None:
            first = cpu, siblings
        elif first[1].isdisjoint(siblings):
            return [first[0], cpu]
    return allowed[:1]


def rendezvous(fd):
    """Each worker sends readiness after training and scoring, before warmup."""
    ready = time.perf_counter()
    if fd != -1:
        with socket.socket(fileno=fd) as peer:
            peer.sendall(b"R")
            d.check(peer.recv(1) == b"R", "peer left before forward timing")
    return dict(ready_s=ready, forward_start_s=time.perf_counter())


def phase(cores, commands, start, deadline):
    jobs = len(cores)
    d.check(jobs in (1, d.LANES) and jobs == len(commands) == len(set(cores)), "bad lanes")

    def launch(lane, endpoint):
        core = cores[lane]
        fd = endpoint.fileno() if endpoint else -1
        cmd = ["taskset", "-c", str(core), sys.executable, *commands[lane], str(fd)]
        before = time.perf_counter()
        timeout = min(d.WORKER_TIMEOUT_S, deadline-before)
        try:
            d.check(timeout > 0, "screen wall budget exhausted")
            raw = subprocess.check_output(cmd, timeout=timeout, pass_fds=() if fd < 0 else (fd,))
            end = time.perf_counter()
        finally:
            if endpoint:
                endpoint.close()  # wake the other worker even if its peer failed
        row = json.loads(raw)
        row.update(core=core, lane=lane, start_s=before-start, end_s=end-start,
                   ready_s=row["ready_s"]-start, forward_start_s=row["forward_start_s"]-start)
        row["wall_s"] = row["end_s"] - row["start_s"]
        d.memory_ok(row)
        d.check(row["affinity"] == [core], "worker left pinned core")
        return row

    with ExitStack() as stack:
        peers = [stack.enter_context(s) for s in socket.socketpair()] if jobs == 2 else [None]
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(launch, range(jobs), peers))
    d.check_phase(rows)
    return rows
