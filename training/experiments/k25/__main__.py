"""Local CPU runner only. The default build stages never score the held-out split."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import sys
import time

from . import ARMS, SEEDS, order, require
from .meter import ARM_LIMIT, CPU_LIMIT, SETUP_LIMIT, WALL_LIMIT, Meter
from .stats import costs, decide, finite, pair

HERE = Path(__file__).resolve().parent
TESTS = Path("tests")
EXPECTED = {"bank": 16, "meter": 9, "data": 9, "stats": 59, "runner": 23}


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def preflight(meter, archive, out):
    files = sorted(TESTS.glob("test_k25_*.py"))
    require(set(files) == {TESTS / f"test_k25_{key}.py" for key in EXPECTED}, "test inventory")
    log, usage = meter.run([sys.executable, "-m", "pytest", "-v", "--tb=short", *map(str, files)],
                           env={"K13_ARCHIVE": str(archive), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                                "PYTEST_ADDOPTS": "", "PY_COLORS": "0"}, setup=True)
    (out / "preflight.log").write_text(log)
    for name, count in EXPECTED.items():
        found = [line for line in log.splitlines() if line.startswith(f"tests/test_k25_{name}.py::")]
        require(len(found) == count and all(" PASSED" in line for line in found),
                f"preflight inventory or result mismatch {name}")
    n = sum(EXPECTED.values())
    require(re.search(rf"\b{n} passed\b", log) is not None, "preflight incomplete")
    raw, timing_usage = meter.run([sys.executable, "-m", "training.experiments.k25.timing",
                                   str(archive)], setup=True)
    timing = json.loads(raw)
    write(out / "timing.json", dict(timing, meter=timing_usage))
    require(timing["eligible"] is True, "high-load latency exceeds 1.15x")
    return dict(passed=n, skipped=0, meter=usage, high_load=timing["ratios"],
                timing_meter=timing_usage)


def one_seed(meter, archive, out, seed, *, pilot):
    arms = {}
    mode = "PILOT" if pilot else "SCREEN"
    for c in order(seed):
        raw, usage = meter.run([sys.executable, "-m", "training.experiments.k25.worker",
                                mode, str(seed), c, str(archive)], arm=True, setup=pilot)
        arms[c] = json.loads(raw)
        arms[c]["meter"] = usage
        print(mode, seed, c, usage, flush=True)
        if not pilot:
            write(out / f"{seed}-{c}.json", arms[c])
    row = pair(seed, arms, pilot=pilot)
    if pilot:
        for x in arms.values():
            x["probe_keys"] = list(x.pop("scores"))
        write(out / "pilot-arms.json", arms)
    return row, arms


def project(row, arms, before, incurred):
    ratios, blocked = costs([row])
    arm_budget = {}
    for c in ARMS:
        x = arms[c]
        cpu, updates, first = x["meter"]["cpu_s"], x["update_cpu_s"], x["first64_cpu_s"]
        require(all(map(finite, (cpu, updates, first))) and 0 < first < updates <= cpu,
                "invalid CPU timing")
        arm_budget[c] = 1.35 * max(cpu, cpu - updates + 7 * first)
    used = {"setup": incurred["cpu_s"], **{f"arm_{c}": v for c, v in arm_budget.items()}}
    caps = {"setup": SETUP_LIMIT, **{f"arm_{c}": ARM_LIMIT for c in ARMS},
            "cpu_s": CPU_LIMIT, "wall_s": WALL_LIMIT}
    measured = {}
    for clock in ("cpu_s", "wall_s"):
        start, stop = before[clock], incurred[clock]
        require(finite(start) and finite(stop) and 0 <= start < stop, "invalid job clock")
        measured[clock] = stop - start
        used[clock] = stop + 1.10 * len(SEEDS) * measured[clock] + 1
    ratios_to_cap = {k: caps[k] / v for k, v in used.items()}
    # Same absolute admission limits on all hosts. 2.2x is a local build check,
    # never an additional slowdown factor applied to a slower host's live pilot.
    blocked.extend(k for k in used if used[k] >= caps[k])
    return dict(ratios=ratios, measured=measured, projected=used, caps=caps,
                headroom=ratios_to_cap, local_margin_ok=min(ratios_to_cap.values()) > 2.2,
                blocked=blocked, eligible=not blocked)


def execute(args, report):
    meter = Meter(args.prior_cpu_seconds, args.prior_wall_seconds)
    files = [HERE.parent / "train.py", *HERE.glob("*.py"), *HERE.glob("*.json"),
             *HERE.glob("*.cpp"), *TESTS.glob("test_k25_*.py")]
    report.update(python=platform.python_version(), system=platform.platform(), cpu=meter.core,
                  prior_cpu_s=meter.prior, prior_wall_s=meter.prior_wall,
                  source={str(p.resolve().relative_to(Path.cwd())): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(files)})
    report["preflight"] = preflight(meter, args.archive, args.out)
    if args.mode != "PREFLIGHT":
        before = meter.totals()
        row, arms = one_seed(meter, args.archive, args.out, SEEDS[0], pilot=True)
        report["pilot"] = project(row, arms, before, meter.totals())
    if args.mode == "SCREEN":
        require(report["pilot"]["eligible"], "failed live admission")
        pairs = []
        setup = meter.totals()["cpu_s"]
        for seed in SEEDS:
            _, arms = one_seed(meter, args.archive, args.out, seed, pilot=False)
            pairs.append(arms)
        report["decision"] = decide(pairs, job=dict(meter.totals(), setup_s=setup), valid=True)
    report["job"] = meter.totals()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("PREFLIGHT", "PILOT", "SCREEN"))
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prior-cpu-seconds", type=float, default=15.)
    parser.add_argument("--prior-wall-seconds", type=float, default=15.)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(mode=args.mode, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    try:
        execute(args, report)
    except (Exception, KeyboardInterrupt) as exc:
        report["decision"] = dict(overall="INCONCLUSIVE", valid=False, reasons=[str(exc)])
        raise
    finally:
        write(args.out / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "source"}, indent=2))


if __name__ == "__main__":
    main()
