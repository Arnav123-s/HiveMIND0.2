"""Offline K20c protocol. Only an explicit 'screen' command can train on screen seeds."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import torch

from ..k20b import data, lanes, pilot, run as base
from ..k20b.decision import COST, GUARD, LINE, check, positive
from ..k20b.run import get, key, put, totals
from . import decision, worker
from .decision import ARM_SECONDS

HERE = Path(__file__).resolve().parent
BASE = "3dfea6b250ddceae01127f0c8f2e57677fbadfcb"
# 48 two-lane waves. Reserve 120 EPYC seconds per full-panel arm before
# 25% padding and a 2x host slowdown. Round totals up including 60 s setup.
WALL_SECONDS, CPU_SECONDS = 15_000, 30_000
HOST_MARGIN = 2
PADDING = 1.25
LIMITS = dict(wall_s=WALL_SECONDS, cpu_s=CPU_SECONDS, arm_s=ARM_SECONDS)


def protocol():
    sources = base.source_hashes()
    for path in sorted(HERE.glob("*.py")):
        sources[str(path.relative_to(base.ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(base=BASE, sources=sources, archive=data.SHA256, arms=list(worker.ARMS),
                pilot_seed=pilot.PILOT_SEED, seeds=list(pilot.SEEDS), updates_per_book=pilot.UPDATES,
                pilot_rows=data.PILOT_ROWS, screen_rows=data.ROWS, batch=data.BATCH, context=data.CTX,
                score_from=data.BURN, score_books=["B", "C"], preserve_null=True, distant_age=128,
                primary=list(decision.PRIMARY), threshold=LINE, shuffle_advantage_lower_gt=0,
                emma_after_b_upper=GUARD, forgetting="diagnostic", mean_step_cap=COST,
                limits=LIMITS, host_margin=HOST_MARGIN, padding=PADDING, max_ram=lanes.RAM, lanes=2)


def host():
    check(torch.version.cuda is None, "requires the CPU-only torch wheel")
    info = base.plan()
    return {k: info[k] for k in ("python", "torch", "numpy", "platform", "compiler", "processor", "cpus")}


def read_plan(folder):
    config = json.loads((folder / "plan.json").read_bytes())["body"]
    check(get(folder, "plan", key(config)) == config and config["protocol"] == protocol(),
          "different sources or protocol")
    return config


def check_tests(folder):
    root = ET.parse(folder / "preflight.xml")
    cases = root.findall(".//testcase")
    check(cases and all(case.find(tag) is None for case in cases for tag in ("failure", "error", "skipped"))
          and any(c.get("name") == "test_frozen_zero_updates_full_run" for c in cases)
          and sum("k20b" in c.get("classname", "") for c in cases) >= 49
          and sum("k20c" in c.get("classname", "") for c in cases) >= 38, "incomplete or failed preflight")
    return dict(passed=len(cases), failed=0, skipped=0,
                sha256=hashlib.sha256((folder / "preflight.xml").read_bytes()).hexdigest())


def scale_check(folder, machine):
    # Independent K20b training-only and native probe at 12 x 768, unchanged.
    root = folder / "scale"
    plan = json.loads((root / "plan.json").read_bytes())["body"]
    pin = key(plan)
    check(get(root, "plan", pin) == plan and plan["sources"] == base.source_hashes()
          and plan["archive"] == data.SHA256 and all(plan[k] == v for k, v in machine.items()),
          "different scale probe")
    scale = base.verify_scale(get(root, "scale", pin), get(root, "native", pin), machine["cpus"])
    check(decision.within_cost(scale["step"]), "scale overhead")
    return dict(plan=pin, **scale)


def preflight(folder, archive):
    folder.mkdir(parents=True, exist_ok=True)
    config = dict(protocol=protocol(), host=host())
    put(folder, "plan", config, key(config))
    env = dict(os.environ, K13_ARCHIVE=archive, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    env.pop("PYTEST_ADDOPTS", None)
    with (folder / "preflight.log").open("x") as log:
        subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "--capture=tee-sys", "--junitxml",
                        folder / "preflight.xml", base.HERE, HERE], env=env, cwd=base.ROOT,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    tests = check_tests(folder)
    if not (folder / "scale").exists():
        for stage in ("plan", "scale"):
            subprocess.run([sys.executable, "-m", base.__name__, stage, folder / "scale"],
                           env=env, cwd=base.ROOT, check=True)
    result = dict(tests=tests, scale=scale_check(folder, config["host"]))
    put(folder, "preflight", result, key(config))
    return result


def verified_preflight(folder, config):
    actual = dict(tests=check_tests(folder), scale=scale_check(folder, config["host"]))
    check(get(folder, "preflight", key(config)) == actual, "preflight receipt mismatch")
    return actual


def projection(waves, factor=1):
    """Estimate 32 simultaneous bare/trained and 16 simultaneous frozen waves.

    The frozen pilot peer was idle. Charge two whole pilot CPU bills for that
    wave. Charge extra evaluation serially in wall time, including both heads.
    """
    estimates = []
    extra_panels = data.ROWS / data.PILOT_ROWS - 1
    for wave, copies in zip(waves, (1, 2), strict=True):
        r = wave["resources"]
        extra = extra_panels * sum(a["eval_cpu_s"] for a in wave["arms"] if a["arm"] != "idle")
        wall = r["wall_s"] + copies * extra
        cpu = copies * (r["cpu_s"] + extra)
        arm = max(wall, max(m["cpu_s"] for m in r["workers"]) + extra)
        estimates.append(dict(wall_s=wall, cpu_s=cpu, arm_s=arm))
    n = len(pilot.SEEDS)
    result = {k: 60 + factor * PADDING * (n*estimates[0][k] + n//2*estimates[1][k])
              for k in ("wall_s", "cpu_s")}
    return dict(result, arm_s=factor * PADDING * max(e["arm_s"] for e in estimates))


def admit(result):
    check(result["pilot"]["pilot_cost_and_loss"], "pilot gain or mean step cost")
    check(decision.within_cost(result["scale"]["step"]), "scale overhead")
    # Test the slowdown once against EPYC evidence. A pilot run locally on
    # the target already measures the slower clock.
    budget = result["projected_2x"] if "EPYC" in result["host"]["processor"] else result["projected"]
    for k, limit in LIMITS.items():
        check(positive(budget[k]) and budget[k] <= limit, "projection exceeds " + k)


def measure(index, jobs, machine, archive, local, wall=ARM_SECONDS, cpu=2*ARM_SECONDS):
    wave = worker.run_wave(index, jobs, machine["cpus"], archive, local,
                           min(wall, ARM_SECONDS), min(cpu, 2*ARM_SECONDS))
    decision.validate_wave(wave, index, jobs, machine["cpus"], local)
    return wave


def run_pilot(folder, config, archive):
    verified_preflight(folder, config)
    check(host() == config["host"], "pilot host changed")
    # Reserve the run before starting any arm. Refuse a partial rerun.
    (folder / "pilot.started").touch(exist_ok=False)
    waves = [measure(i, jobs, config["host"], archive, True) for i, jobs in worker.schedule(True)]
    put(folder, "pilot", waves, key(config))


def verify(folder):
    config = read_plan(folder)
    evidence = verified_preflight(folder, config)
    waves = get(folder, "pilot", key(config))
    local = decision.summarize(waves, config["host"]["cpus"], local=True)
    return dict(plan=key(config), host=config["host"], **evidence, pilot=local,
                projected=projection(waves), projected_2x=projection(waves, HOST_MARGIN), limits=LIMITS)


def screen_plan(folder, result, machine):
    # A target machine may have different cores and speed. Bind its own host,
    # and keep pilot rows, seeds and timing separate from screen inference.
    return dict(build=result["plan"], pilot=key(get(folder, "pilot", result["plan"])),
                preflight=key(get(folder, "preflight", result["plan"])), host=machine)


def check_totals(summary, total):
    for k in ("wall_s", "cpu_s"):
        check(summary[k] <= total[k]+1e-4 and total[k] <= LIMITS[k], "incomplete or over-budget " + k)


def verify_screen(folder, result):
    admit(result)
    root = folder / "screen"
    plan = json.loads((root / "plan.json").read_bytes())["body"]
    p = key(plan)
    check(get(root, "plan", p) == screen_plan(folder, result, plan["host"]), "screen plan mismatch")
    names = [f"wave-{j:02d}" for j, _ in enumerate(worker.schedule(False))]
    check(sorted(f.stem for f in root.glob("wave-*.json")) == names, "unexpected wave receipts")
    waves = [get(root, name, p) for name in names]
    summary = decision.summarize(waves, plan["host"]["cpus"], local=False)
    total = get(root, "totals", p)
    check_totals(summary, total)
    return dict(plan=p, screen=summary, totals=total)


def screen(folder, result, archive):
    admit(result)
    cpu0, wall0 = totals()
    machine = host()
    plan = screen_plan(folder, result, machine)
    root = folder / "screen"
    root.mkdir(exist_ok=False)
    put(root, "plan", plan, key(plan))
    for j, (index, jobs) in enumerate(worker.schedule(False)):
        cpu, wall = totals()
        wave = measure(index, jobs, machine, archive, False, WALL_SECONDS-(wall-wall0), CPU_SECONDS-(cpu-cpu0))
        put(root, f"wave-{j:02d}", wave, key(plan))
    cpu, wall = totals()
    put(root, "totals", dict(cpu_s=cpu-cpu0, wall_s=wall-wall0), key(plan))
    return verify_screen(folder, result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("preflight", "pilot", "verify", "admit", "screen", "verify-screen"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--archive", default=os.environ.get("K13_ARCHIVE"))
    args = ap.parse_args()
    stage, folder = args.stage, args.out.resolve()
    if stage in ("preflight", "pilot", "screen"):
        if not args.archive:
            ap.error("supply --archive or K13_ARCHIVE")
        archive = str(Path(args.archive).resolve(strict=True))
    if stage == "preflight":
        result = preflight(folder, archive)
    else:
        if stage == "pilot":
            run_pilot(folder, read_plan(folder), archive)
        result = verify(folder)
        if stage == "admit":
            admit(result)
            result.update(admitted=True, target=host())
        elif stage == "screen":
            result = screen(folder, result, archive)
        elif stage == "verify-screen":
            result = verify_screen(folder, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
