"""Orchestrate the mandatory live checks. No mocks in engine or timing paths."""
from contextlib import ExitStack
import json
import os
import subprocess
import sys

from decision import CAPS, check, MIB
from sources import HERE


def widths(core, root):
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
                print(f"full width step {i+1}/5, shift={j}", file=sys.stderr, flush=True)
                print("step", file=p.stdin, flush=True)
                check(p.stdout.readline().strip() == "done", "full-size step failed")
        a, b = [json.loads(p.stdout.readline()) for p in workers]
        check(all(p.wait() == 0 for p in workers), "full-size worker exit")
    return dict(control=a, shift=b, ratio=sum(b["step_seconds"])/sum(a["step_seconds"]),
                ram_increment=b["peak_bytes"]-a["peak_bytes"],
                allocator_increment=b["allocator_sample_peak"]-a["allocator_sample_peak"])


def validate(result):
    check(len(result["unit"]["tests"]) == 9 and
          "test_text_screen" in result["unit"]["tests"], "incomplete unit tests")
    for name, cap in CAPS.items():
        check(0 < result["unit"]["small"]["ratios"][name] <= cap, name+" timing")
    for name in ("python_engine", "cpp_engine"):
        for n in (40, 1):
            check(0 <= result[name][f"max_error_L{n}"] <= 1e-5, name+" parity")
    cpp = result["cpp_engine"]
    check(cpp["tokens_per_run"] == 256 and cpp["runs"] == 2
          and 0 < cpp["ratio"] <= 1.05, "packed decode overhead")
    check(cpp["shift"]["peak_bytes"] - cpp["control"]["peak_bytes"] <= 16*MIB,
          "packed decode RAM")
    full = result["full"]
    for arm in (full["control"], full["shift"], cpp["control"], cpp["shift"], result["unit"]["small"]):
        check(0 < arm["peak_bytes"] < 10**10 and arm["swap_bytes"] == 0, "RAM/swap")
    check(0 < full["ratio"] <= 1.08, "full train time")
    check(max(full["ram_increment"], full["allocator_increment"]) <= 16*MIB, "full RAM")
    return result


def run(root, core):
    def command(*args):
        return ["taskset", "-c", str(core), sys.executable, *args]

    subprocess.run(command("-c", "from probes import *;compile_engines(Path(os.environ['K15_TEMP']))"),
                   cwd=HERE, check=True)
    unit = json.loads(subprocess.check_output(command(HERE / "checks.py")))
    full = widths(core, root)
    print("full", full, file=sys.stderr)
    py = json.loads(subprocess.check_output(command(HERE / "probes.py", "python",
                                                    full["control"]["checkpoint_sha256"])))
    cpp = json.loads(subprocess.check_output(["taskset", "-c", str(core), "./decode"], cwd=root))
    for i, name in enumerate(("control", "shift")):
        cpp[name] = json.loads(subprocess.check_output(
            ["taskset", "-c", str(core), "./decode", str(i)], cwd=root))
    print("engine A", py, "engine B", cpp, file=sys.stderr)
    return validate(dict(unit=unit, full=full, python_engine=py, cpp_engine=cpp))
