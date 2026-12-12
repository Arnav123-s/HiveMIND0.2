"""Two isolated single-thread processes. Never run two timed blocks concurrently."""
from contextlib import ExitStack
import json
import os
import resource
import select
import subprocess
import sys
import time

import protocol as p
from protocol import check
from sources import HERE


def cpu_seconds():
    return sum(r.ru_utime + r.ru_stime for r in
               (resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)))


def peak_bound(rows):
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 + sum(r["peak_bytes"] for r in rows)


def stop(proc):
    if proc.poll() is None:
        proc.kill()


def run(seed, order, core, pilot):
    start, cpu = time.perf_counter(), cpu_seconds()

    def remaining():
        seconds = p.PAIR_TIMEOUT - (time.perf_counter() - start)
        check(seconds > 0, "pair timeout")
        return seconds

    def receive(proc):
        check(select.select([proc.stdout], [], [], remaining())[0], "worker timeout")
        line = proc.stdout.readline()
        check(line, "worker exited")
        return json.loads(line)

    workers, blocks, rows = {}, [], []
    with ExitStack() as stack:
        for name in order:
            proc = subprocess.Popen(["taskset", "-c", str(core), sys.executable, HERE/"worker.py",
                                     str(seed), name, "pilot" if pilot else "record"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                    env=dict(os.environ, K21_RECORD="0" if pilot else "1"))
            stack.enter_context(proc)
            stack.callback(stop, proc)
            workers[name] = proc
            check(receive(proc) == "ready", "worker initialization")
        for event in p.timeline(order, pilot):
            worker = workers[event[0]]
            print(json.dumps(event), file=worker.stdin, flush=True)
            blocks.append(receive(worker))
        for name in p.d.ARMS:
            worker = workers[name]
            print("finish", file=worker.stdin, flush=True)
            rows.append(receive(worker))
            check(worker.wait(timeout=remaining()) == 0, "failed worker")
    result = dict(start=start, end=time.perf_counter(), cpu_s=cpu_seconds()-cpu, rows=rows, blocks=blocks)
    p.validate_pair(result, seed, order, core, pilot)
    check(peak_bound(rows) < p.RAM, "combined peak RSS")
    return result
