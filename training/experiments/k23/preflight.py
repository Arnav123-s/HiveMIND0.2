"""Orchestrate the mandatory live checks. No mocks in engine or timing paths."""
from contextlib import ExitStack
import ast
import json
import math
import time
import os
from statistics import median
import subprocess
import sys

import decision as d
import engines
import lanes
from decision import check
from sources import HERE


def widths(core):
    # Each arm has its own allocator and RSS high-water mark. Alternate order
    # at each matched step on ONE core, so the two arms never train concurrently.
    with ExitStack() as stack:
        workers = []
        for i in (0, 1):
            p = subprocess.Popen(["taskset", "-c", str(core), sys.executable, HERE/"probes.py",
                                  str(i)], text=True, stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, env=dict(os.environ, MALLOC_MMAP_THRESHOLD_="131072"))
            stack.enter_context(p)
            stack.callback(p.stdin.close)
            workers.append(p)
        for p in workers:
            check(p.stdout.readline().strip() == "ready", "full-size worker failed")
        total = d.FULL_WARMUP + d.FULL_STEPS
        for i in range(total):
            for j in (i%2, 1-i%2):
                p = workers[j]
                print(f"full width step {i+1}/{total}, treatment={j}", file=sys.stderr, flush=True)
                print("step", file=p.stdin, flush=True)
                check(p.stdout.readline().strip() == "done", "full-size step failed")
        rows = []
        for p in workers:
            print("export", file=p.stdin, flush=True)
            rows.append(json.loads(p.stdout.readline()))
        a, b = rows
        check(all(p.wait() == 0 for p in workers), "full-size worker exit")
    return dict(control=a, treatment=b, ratios={k: median(b[k])/median(a[k])
                                                 for k in ("step_seconds", "forward_seconds")},
                ram_increment=b["peak_bytes"]-a["peak_bytes"],
                allocator_increment=b["allocator_sample_peak"]-a["allocator_sample_peak"])


def check_memory(a, b):
    for row in (a, b):
        d.memory_ok(row)
    check(b["peak_bytes"]-a["peak_bytes"] <= d.EXTRA, "RAM increment")


def check_pilots(pilots, jobs):
    a, b = pilots
    check_memory(a, b)
    for i, row in enumerate(pilots):
        check(row["lane"] == i % jobs and row["affinity"] == [row["core"]]
              and 0 < row["loop_s"] <= row["ready_s"]-row["start_s"]
              and 0 < row["forward_s"] <= row["end_s"]-row["forward_start_s"], "pilot lane")
    check((a["core"] != b["core"]) == (jobs == 2), "pilot pinning")
    if jobs == 1:
        check(a["end_s"] <= b["start_s"], "overlapping single-lane pilots")
    for i in range(0, 2, jobs):
        d.check_phase(pilots[i:i+jobs])
    check(a["treatment"] is False and b["treatment"] is True and
          a["initial"] == b["initial"] and a["batches"] == b["batches"] ==
          "6ebca48ffe9ec74ffe529cf6e7fc11321346aaf7e48474f1946ac568b29b9e5a" and
          a["panels"] == b["panels"] == d.PANELS, "pilot pair")
    return d.projection(pilots, jobs)


def check_full(full):
    a, b = full["control"], full["treatment"]
    check_memory(a, b)
    check(a["checkpoint_sha256"] != b["checkpoint_sha256"], "identical final switches")
    check(a["head_sha256"] != b["head_sha256"], "identical final readouts")
    check(full["ram_increment"] == b["peak_bytes"]-a["peak_bytes"], "full RSS")
    for i, row in enumerate((a, b)):
        check(row["treatment"] is bool(i) and row["ctx"] == 512 and row["batch"] == 2
              and row["warmup"] == d.FULL_WARMUP and row["causal"] and row["exact_readout"]
              and row["exact_mixer"]
              and row["allocator_sample_peak"] > 0, "full probe")
        for key in ("step_seconds", "forward_seconds"):
            check(len(row[key]) == d.FULL_STEPS >= 8 and all(math.isfinite(v) and v > 0 for v in row[key]),
                  "full timing samples")
    for key in ("step_seconds", "forward_seconds"):
        check(0 < full["ratios"][key] == median(b[key])/median(a[key]) <= d.RATIO_CAP,
              "full " + key)
    check(full["allocator_increment"] == b["allocator_sample_peak"]-a["allocator_sample_peak"]
          <= d.EXTRA, "full allocator increment")


def validate(result, jobs):
    expected = sorted(n.name for file in ("checks.py", "test_protocol.py")
                      for n in ast.walk(ast.parse((HERE/file).read_text()))
                      if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"))
    unit = result["unit"]
    check(len(expected) == 33 and unit["tests"] == expected and unit["on_step30"] != unit["off_step30"],
          "missing tests or inactive treatment")
    d.memory_ok(unit["small"])
    for name in ("text", "forward"):
        a, b = unit["small"]["seconds"][name]
        check(0 < a < math.inf and 0 < unit["small"]["ratios"][name] == b/a <= d.RATIO_CAP,
              name+" timing")
    check(result["projection"] == check_pilots(result["pilots"], jobs), "projection mismatch")
    check_full(result["full"])
    engines.validate(result["engines"])
    for key, engine in zip(("control", "treatment"), result["engines"]["A"]["arms"], strict=True):
        row = result["full"][key]
        check(row["checkpoint_sha256"] == engine["packed_sha256"] and
              row["head_sha256"] == engine["head_sha256"], "wrong export")
    return result


def run(root, cores):
    core, jobs = cores[0], len(cores)

    def command(*args):
        return ["taskset", "-c", str(core), sys.executable, *args]

    unit = json.loads(subprocess.check_output(command(HERE / "checks.py")))
    pilots = []
    start = time.perf_counter()
    for base in range(0, 2, jobs):
        commands = [[HERE/"pilot.py", str(side)] for side in range(base, base+jobs)]
        pilots.extend(lanes.phase(cores, commands, start, math.inf))
    projection = check_pilots(pilots, jobs)
    print("screen projection", projection, file=sys.stderr, flush=True)
    subprocess.run(command(HERE/"probes.py", "compile"), check=True)
    full = widths(core)
    print("full", full, file=sys.stderr, flush=True)
    check_full(full)
    packed = engines.run(root, core)
    return validate(dict(unit=unit, full=full, engines=packed, pilots=pilots,
                         projection=projection), jobs)
