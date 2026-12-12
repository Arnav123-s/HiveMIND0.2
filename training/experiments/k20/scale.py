"""Isolated live probes for 12 blocks at width 768, context 512."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys

from sources import HERE, compile_engines


def widths(core):
    # Two separate allocators and high-water marks. One physical CPU lane.
    with ExitStack() as stack:
        workers = []
        for side in (0, 1):
            p = subprocess.Popen(["taskset", "-c", str(core), sys.executable, HERE/"probes.py",
                                  str(side)], text=True, stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, env=dict(os.environ, MALLOC_MMAP_THRESHOLD_="131072"))
            stack.enter_context(p)
            stack.callback(p.stdin.close)
            workers.append(p)
        for p in workers:
            if p.stdout.readline().strip() != "ready":
                raise RuntimeError("full-size worker failed")
        for i, first in enumerate((0, 1, 0, 1, 1, 0)):
            for j in (first, 1-first):
                p = workers[j]
                print(f"width 768 step {i+1}/6, treatment={j}", file=sys.stderr, flush=True)
                print("step", file=p.stdin, flush=True)
                if p.stdout.readline().strip() != "done":
                    raise RuntimeError("full-size step failed")
        # Two untimed calls, then 32 pairs alternating within each four-pair
        # block. No training, export or teardown between matched forwards.
        for i, first in enumerate((0, 1) + (0, 1, 1, 0)*8):
            if i in (0, 2, 10, 18, 26):
                print(f"width 768 forward {i+1}/34", file=sys.stderr, flush=True)
            for j in (first, 1-first):
                p = workers[j]
                print("forward", file=p.stdin, flush=True)
                if p.stdout.readline().strip() != "done":
                    raise RuntimeError("full-size forward failed")
        for worker in workers:
            print("finish", file=worker.stdin, flush=True)
        rows = [json.loads(p.stdout.readline()) for p in workers]
        if any(p.wait() for p in workers):
            raise RuntimeError("full-size worker exit")
    a, b = rows
    return dict(rows=rows, **{k: sum(b[k][2:])/sum(a[k][2:]) for k in ("train_s", "forward_s")},
                allocator_increment=b["allocator_sample_peak"]-a["allocator_sample_peak"])


def run(root, core):
    compile_engines(root)
    full = widths(core)
    print("full", full, file=sys.stderr, flush=True)
    digest = full["rows"][0]["checkpoint_sha256"]
    results = dict(full=full)
    for name, command in (("a", [sys.executable, HERE/"engine_a.py", digest]), ("b", ["./decode"])):
        def execute(*args):
            return json.loads(subprocess.check_output(
                ["taskset", "-c", str(core), *command, *args], cwd=root, timeout=1200))
        engine = execute()
        engine["memory"] = [execute(str(i)) for i in (0, 1)]
        print(name, engine, file=sys.stderr, flush=True)
        results[name] = engine
    return results
