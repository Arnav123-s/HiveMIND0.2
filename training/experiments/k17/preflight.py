"""Orchestrate the mandatory live checks. No mocks in engine or timing paths."""
from contextlib import ExitStack
import ast
import json
import math
import time
import os
import subprocess
import sys

import decision as d
from decision import check
from sources import HERE


def widths(core):
    # Each arm has its own allocator and RSS high-water mark. Alternate order
    # at each matched step on ONE core, so the two arms never train concurrently.
    with ExitStack() as stack:
        workers = []
        for i in (0, 1):
            p = subprocess.Popen(["taskset", "-c", str(core), sys.executable, HERE/"probes.py",
                                  "full", str(i)], text=True, stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, env=dict(os.environ, MALLOC_MMAP_THRESHOLD_="131072"))
            stack.enter_context(p)
            stack.callback(p.stdin.close)
            workers.append(p)
        for p in workers:
            check(p.stdout.readline().strip() == "ready", "full-size worker failed")
        for i in range(5):
            for j in (i%2, 1-i%2):
                p = workers[j]
                print(f"full width step {i+1}/5, treatment={j}", file=sys.stderr, flush=True)
                print("step", file=p.stdin, flush=True)
                check(p.stdout.readline().strip() == "done", "full-size step failed")
        a, b = [json.loads(p.stdout.readline()) for p in workers]
        check(all(p.wait() == 0 for p in workers), "full-size worker exit")
    return dict(control=a, treatment=b, ratio=sum(b["step_seconds"])/sum(a["step_seconds"]),
                ram_increment=b["peak_bytes"]-a["peak_bytes"],
                allocator_increment=b["allocator_sample_peak"]-a["allocator_sample_peak"])


def check_memory(a, b):
    for row in (a, b):
        d.memory_ok(row)
    check(b["peak_bytes"]-a["peak_bytes"] <= d.EXTRA, "RAM increment")


def check_pilots(pilots, jobs):
    a, b = pilots
    check_memory(a, b)
    check(a["treatment"] is False and b["treatment"] is True and
          a["initial"] == b["initial"] and a["batches"] == b["batches"] and
          a["panels"] == b["panels"] == d.PANELS, "pilot pair")
    return d.projection(pilots, jobs)


def check_full(full):
    a, b = full["control"], full["treatment"]
    check_memory(a, b)
    for i, row in enumerate((a, b)):
        check(row["treatment"] is bool(i) and len(row["step_seconds"]) == 5 and
              all(math.isfinite(v) and v > 0 for v in row["step_seconds"]), "full steps")
    check(0 < full["ratio"] == sum(b["step_seconds"])/sum(a["step_seconds"]) <= d.RATIO_CAP,
          "full train time")
    check(full["allocator_increment"] == b["allocator_sample_peak"]-a["allocator_sample_peak"]
          <= d.EXTRA, "full allocator increment")


def validate(result, jobs):
    tree = ast.parse((HERE/"checks.py").read_text())
    expected = sorted(n.name for n in ast.walk(tree)
                      if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"))
    unit = result["unit"]
    check(len(expected) == 17 and unit["tests"] == expected and
          unit["on_step30"] != unit["off_step30"], "missing tests or inactive treatment")
    d.memory_ok(unit["small"])
    for name in ("text", "forward"):
        a, b = unit["small"]["seconds"][name]
        check(0 < unit["small"]["ratios"][name] == b/a <= d.RATIO_CAP, name+" timing")
    check(result["projection"] == check_pilots(result["pilots"], jobs), "projection mismatch")
    check_full(result["full"])
    py, cpp = result["python_engine"], result["cpp_engine"]
    for engine in (py, cpp):
        check(engine["exact_cache"] and engine["causal"], "parity or causality")
    check(py["rope_sha256"] == cpp["rope_sha256"] and len(py["rope_sha256"]) == 64,
          "rotary table mismatch")
    for n in (40, 1):
        check(cpp[f"max_error_L{n}"] == 0, "scalar cache parity")
        check(0 <= py[f"max_error_L{n}"] <= 1e-5, "engine A mixed-shape drift")
    check(cpp["backend"] == "scalar" and cpp["tokens_per_run"] == 256 and cpp["runs"] == 2
          and 0 < cpp["ratio"] <= d.RATIO_CAP and
          math.isclose(cpp["ratio"], cpp["treatment_s"]/cpp["control_s"]), "packed decode")
    check_memory(cpp["control"], cpp["treatment"])
    return result


def run(root, core, jobs):
    def command(*args):
        return ["taskset", "-c", str(core), sys.executable, *args]

    unit = json.loads(subprocess.check_output(command(HERE / "checks.py")))
    pilots = []
    for side in (0, 1):
        before = time.perf_counter()
        row = json.loads(subprocess.check_output(command(HERE/"pilot.py", str(side)),
                                                 timeout=d.WORKER_TIMEOUT_S))
        pilots.append(dict(row, wall_s=time.perf_counter()-before))
    projection = check_pilots(pilots, jobs)
    print("screen projection", projection, file=sys.stderr, flush=True)
    subprocess.run(command("-c", "from probes import *;compile_engines(Path(os.environ['K17_TEMP']))"),
                   cwd=HERE, check=True)
    full = widths(core)
    print("full", full, file=sys.stderr, flush=True)
    check_full(full)
    py = json.loads(subprocess.check_output(command(HERE / "probes.py", "python",
                                                    full["control"]["checkpoint_sha256"])))
    cpp = json.loads(subprocess.check_output(["taskset", "-c", str(core), "./decode"], cwd=root))
    for i, name in enumerate(("control", "treatment")):
        cpp[name] = json.loads(subprocess.check_output(
            ["taskset", "-c", str(core), "./decode", str(i)], cwd=root))
    print("engine A", py, "engine B", cpp, file=sys.stderr)
    return validate(dict(unit=unit, full=full, python_engine=py, cpp_engine=cpp,
                         pilots=pilots, projection=projection), jobs)
