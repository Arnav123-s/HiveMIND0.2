"""Offline K24 runner. Only explicit SCREEN can reach the held-out split."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import sys
import time

from . import ARMS, SEEDS, order, require
from .meter import Meter, CPU_LIMIT
from .stats import costs, decide, pair

HERE = Path(__file__).resolve().parent
TESTS = Path("tests")
EXPECTED = {"vote": 19, "meter": 9, "data": 10, "causality": 4, "stats": 53, "runner": 23}


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def preflight(meter, archive, out):
    files = sorted(TESTS.glob("test_k24_*.py"))
    require(set(files) == {TESTS / f"test_k24_{key}.py" for key in EXPECTED}, "test inventory")
    log, usage = meter.run([sys.executable, "-m", "pytest", "-v", "--tb=short", *map(str, files)],
                           env={"K13_ARCHIVE": str(archive), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
                                "PYTEST_ADDOPTS": ""})
    (out / "preflight.log").write_text(log)
    for name, count in EXPECTED.items():
        prefix = f"tests/test_k24_{name}.py::"
        found = [line for line in log.splitlines() if line.startswith(prefix)]
        require(len(found) == count and all(" PASSED" in line for line in found),
                f"preflight inventory or result mismatch {name}")
    n = sum(EXPECTED.values())
    require(re.search(rf"\b{n} passed\b", log) is not None, "preflight incomplete")
    return dict(passed=n, skipped=0, meter=usage)


def one_seed(meter, archive, out, seed, *, pilot):
    arms = {}
    mode = "PILOT" if pilot else "SCREEN"
    for c in order(seed):
        raw, usage = meter.run([sys.executable, "-m", "training.experiments.k24.worker",
                                mode, str(seed), c, str(archive)])
        result = arms[c] = json.loads(raw)
        result["meter"] = usage
        print(mode, seed, c, usage, flush=True)
        if not pilot:
            write(out / f"{seed}-{c}.json", result)
    row = pair(seed, arms, pilot=pilot)
    if pilot:
        # Keep resource and integrity evidence. No pilot predictions enter the screen.
        for x in arms.values():
            x["probe_keys"] = list(x.pop("scores"))
        write(out / "pilot-arms.json", arms)
    return row, arms


def project(row, arms, seed_cpu, incurred):
    ratios, blocked = costs([row])
    arm_budget = {}
    for c in ARMS:
        x = arms[c]
        cpu, updates, first = x["meter"]["cpu_s"], x["update_cpu_s"], x["first64_cpu_s"]
        require(0 < first < updates <= cpu, "invalid CPU timing")
        # Extend the audit's 6.5 blocks to seven to include all 32 relearning steps.
        arm_budget[c] = 1.35 * (cpu - updates + 7 * first)
        if arm_budget[c] > 135:
            blocked.append(f"arm {c} exceeds 135 CPU seconds")
    projection = incurred + 1.10 * len(SEEDS) * seed_cpu + 1
    if incurred > 900 or projection > CPU_LIMIT:
        blocked.append("setup or projected job exceeds CPU budget")
    return dict(ratios=ratios, pilot_cpu_s=seed_cpu, arm_budget_s=arm_budget,
                projected_cpu_s=projection, projected_cpu_h=projection / 3600,
                incurred_cpu_s=incurred, blocked=blocked, eligible=not blocked)


def execute(args, report):
    meter = Meter(args.prior_cpu_seconds)
    files = [HERE.parent / "train.py", *HERE.glob("*.py"), *HERE.glob("*.json"),
             *TESTS.glob("test_k24_*.py")]
    report.update(python=platform.python_version(), system=platform.platform(), cpu=meter.core,
                  source={str(p.resolve().relative_to(Path.cwd())): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(files)})
    report["preflight"] = preflight(meter, args.archive, args.out)
    if args.mode != "PREFLIGHT":
        before = meter.totals()["cpu_s"]
        row, arms = one_seed(meter, args.archive, args.out, SEEDS[0], pilot=True)
        incurred = meter.totals()["cpu_s"]
        report["pilot"] = project(row, arms, incurred - before, incurred)
        write(args.out / "pilot.json", report["pilot"])
    if args.mode == "SCREEN":
        require(report["pilot"]["eligible"], "failed pilot admission")
        rows = []
        for seed in SEEDS:
            row, _ = one_seed(meter, args.archive, args.out, seed, pilot=False)
            rows.append(row)
        report["rows"] = rows
        report["decision"] = decide(rows, job=meter.totals(), valid=True)
    report["job"] = meter.totals()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("PREFLIGHT", "PILOT", "SCREEN"))
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prior-cpu-seconds", type=float, default=0.)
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
    print(json.dumps({k: v for k, v in report.items() if k not in ("source", "rows")}, indent=2))


if __name__ == "__main__":
    main()
