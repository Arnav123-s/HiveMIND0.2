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
from . import audit, decision, panels, worker
from .decision import ARM_SECONDS

HERE = Path(__file__).resolve().parent
BASE = "3dfea6b250ddceae01127f0c8f2e57677fbadfcb"
# Keep the hard abort limits independent of pilot hardware. Stress every
# measured time, including the one-time setup allowance, on every host.
WALL_SECONDS, CPU_SECONDS, SETUP_SECONDS = 15_000, 30_000, 60
HOST_MARGIN = 2.2
PADDING = 1.25
LIVE_LIMITS = dict(wall_s=WALL_SECONDS, cpu_s=CPU_SECONDS, arm_s=ARM_SECONDS, setup_s=SETUP_SECONDS)
# Only stressed admission projections use the higher wall and per-arm ceilings.
LIMITS = dict(LIVE_LIMITS, wall_s=21_600, arm_s=450)
REQUIRED_TESTS = {
    "test_fixed_zero_updates_full_run", "test_fixed_self_match_copies_following_value",
    "test_both_primary_gains_required", "test_distant_off_gate", "test_head_off_emma_guard",
    "test_forward_latency_gate", "test_distinct_eval_slices_across_seeds",
    "test_admission_independent_of_host", "test_uniform_margin_includes_setup",
    "test_no_diagnostic_passes_in_screen", "test_posthoc_audit",
}


def protocol():
    sources = base.source_hashes()
    for path in sorted(HERE.glob("*.py")):
        sources[str(path.relative_to(base.ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(base=BASE, sources=sources, archive=data.SHA256, arms=list(worker.ARMS),
                pilot_seed=pilot.PILOT_SEED, seeds=list(panels.SEEDS), updates_per_book=pilot.UPDATES,
                pilot_rows=data.PILOT_ROWS, screen_rows=data.ROWS, batch=data.BATCH, context=data.CTX,
                score_from=data.BURN, score_books=["B", "C"], preserve_null=True, distant_age=worker.DISTANT_AGE,
                fixed_bits=worker.FIXED_BITS, fixed_scales="matched, excluded from Adam",
                primary=list(decision.PRIMARY), threshold=LINE, distant_off_lower=decision.DISTANT_MIN,
                shuffle="diagnostic", emma_after_b_off_upper=GUARD, forgetting="diagnostic",
                mean_step_cap=COST, mean_forward_cap=COST, strata=panels.STRATA,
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
          and REQUIRED_TESTS <= {c.get("name") for c in cases if "k20c" in c.get("classname", "")}
          and sum("k20b" in c.get("classname", "") for c in cases) >= 49
          and sum("k20c" in c.get("classname", "") for c in cases) >= 57, "incomplete or failed preflight")
    return dict(passed=len(cases), failed=0, skipped=0, required=sorted(REQUIRED_TESTS),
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
    check(decision.within_cost(scale["step"], scale["forward"]), "scale overhead")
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


def setup_time(summary, total):
    # Charge the slower of elapsed wall and CPU outside measured waves.
    gaps = []
    for k in ("wall_s", "cpu_s"):
        gap = total[k] - summary[k]
        check(-1e-4 <= gap < float("inf"), "incomplete enclosing " + k)
        gaps.append(gap)
    return max(0., *gaps)


def projection(waves, setup):
    """Project all 96 jobs, without treating the idle peer as a second arm."""
    pair, single = (w["resources"] for w in waves)
    # Only the hot scores scale with panel length. Keep pilot-only diagnostics
    # in baseline time and charge additional scoring serially on the wall.
    extra = data.ROWS / data.PILOT_ROWS - 1
    pair_extra = extra * sum(a["eval_cpu_s"] for a in waves[0]["arms"])
    fixed_extra = extra * waves[1]["arms"][0]["eval_cpu_s"]
    pair_wall = pair["wall_s"] + pair_extra
    pair_cpu = pair["cpu_s"] + pair_extra
    # Floor the fixed pair at the busy pilot wave to allow for peer contention.
    fixed_wall = max(single["wall_s"], pair["wall_s"]) + 2 * fixed_extra
    fixed_cpu = max(2 * single["cpu_s"], pair["cpu_s"]) + 2 * fixed_extra
    arm = max(pair_wall, fixed_wall,
              max(m["cpu_s"] for m in pair["workers"]) + pair_extra,
              single["workers"][0]["cpu_s"] + fixed_extra)
    n = len(panels.SEEDS)
    overhead = PADDING * setup
    reserve = max(SETUP_SECONDS, overhead)
    return dict(wall_s=reserve + PADDING * (n * pair_wall + n//2 * fixed_wall),
                cpu_s=reserve + PADDING * (n * pair_cpu + n//2 * fixed_cpu),
                arm_s=PADDING * arm, setup_s=overhead)


def stressed(projected):
    return {k: HOST_MARGIN * projected[k] for k in LIMITS}


def admit(result):
    check(result["pilot"]["pilot_cost_and_loss"], "pilot gain or latency")
    scale = result["scale"]
    check(decision.within_cost(scale["step"], scale["forward"]), "scale overhead")
    budget = stressed(result["projected"])
    for k, limit in LIMITS.items():
        check(positive(budget[k]) and budget[k] <= limit, "projection exceeds " + k)


def measure(index, jobs, machine, archive, local, out, wall=ARM_SECONDS, cpu=2*ARM_SECONDS):
    wave = worker.run_wave(index, jobs, machine["cpus"], archive, local,
                           min(wall, ARM_SECONDS), min(cpu, 2*ARM_SECONDS), out)
    decision.validate_wave(wave, index, jobs, machine["cpus"], local)
    return wave


def run_pilot(folder, config, archive):
    cpu0, wall0 = totals()
    verified_preflight(folder, config)
    check(host() == config["host"], "pilot host changed")
    # Reserve the run before starting any arm. Refuse a partial rerun.
    (folder / "pilot.started").touch(exist_ok=False)
    waves = [measure(i, jobs, config["host"], archive, True, folder) for i, jobs in worker.schedule(True)]
    put(folder, "pilot", waves, key(config))
    cpu, wall = totals()
    put(folder, "pilot-totals", dict(cpu_s=cpu-cpu0, wall_s=wall-wall0), key(config))


def verify(folder):
    config = read_plan(folder)
    evidence = verified_preflight(folder, config)
    waves = get(folder, "pilot", key(config))
    local = decision.summarize(waves, config["host"]["cpus"], local=True)
    elapsed = get(folder, "pilot-totals", key(config))
    projected = projection(waves, setup_time(local, elapsed))
    return dict(plan=key(config), host=config["host"], **evidence, pilot=local,
                pilot_totals=elapsed, projected=projected, stressed=stressed(projected),
                host_margin=HOST_MARGIN, limits=LIMITS)


def screen_plan(folder, result, machine):
    # A target machine may have different cores and speed. Bind its own host,
    # and keep pilot rows, seeds and timing separate from screen inference.
    return dict(build=result["plan"], pilot=key(get(folder, "pilot", result["plan"])),
                timing=key(get(folder, "pilot-totals", result["plan"])),
                preflight=key(get(folder, "preflight", result["plan"])), host=machine)


def check_totals(summary, total):
    for k in ("wall_s", "cpu_s"):
        check(total[k] <= LIVE_LIMITS[k], "over-budget " + k)
    check(setup_time(summary, total) <= SETUP_SECONDS, "setup budget exceeded")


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
        wave = measure(index, jobs, machine, archive, False, root,
                       WALL_SECONDS-(wall-wall0), CPU_SECONDS-(cpu-cpu0))
        put(root, f"wave-{j:02d}", wave, key(plan))
    cpu, wall = totals()
    put(root, "totals", dict(cpu_s=cpu-cpu0, wall_s=wall-wall0), key(plan))
    return verify_screen(folder, result)


def posthoc(folder, result, archive, seed):
    """Report interventions for one completed triple. Never launch a wave."""
    if seed == pilot.PILOT_SEED:
        waves = get(folder, "pilot", result["plan"])
        arms = [a for w in waves for a in w["arms"]]
    else:
        check(seed in panels.SEEDS, "unregistered audit seed")
        pin = verify_screen(folder, result)["plan"]
        folder = folder / "screen"
        arms = [a for j, (_, jobs) in enumerate(worker.schedule(False))
                if any(s == seed for s, _ in jobs)
                for a in get(folder, f"wave-{j:02d}", pin)["arms"]]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return {a["arm"]: audit.replay(folder, a, archive) for a in arms
            if a.get("seed") == seed and a["arm"] != "bare"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("preflight", "pilot", "verify", "admit", "audit", "screen", "verify-screen"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--archive", default=os.environ.get("K13_ARCHIVE"))
    ap.add_argument("--seed", type=int, help="audit one completed seed (default 977)")
    args = ap.parse_args()
    if args.seed is not None and args.stage != "audit":
        ap.error("--seed is only valid with audit")
    stage, folder = args.stage, args.out.resolve()
    if stage in ("preflight", "pilot", "audit", "screen"):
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
        elif stage == "audit":
            seed = pilot.PILOT_SEED if args.seed is None else args.seed
            result = posthoc(folder, result, archive, seed)
        elif stage == "screen":
            result = screen(folder, result, archive)
        elif stage == "verify-screen":
            result = verify_screen(folder, result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
