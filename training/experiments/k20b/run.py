"""Offline entry points. A plan or a preflight never starts the 32-pair comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import resource
import time

import numpy as np
import torch

from . import data, decision, lanes, packed, pilot, scale
from .decision import check

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LIMIT_CPU, LIMIT_WALL = 5400, 4200


def source_hashes():
    files = [*HERE.glob("*.py"), HERE / "packed.cpp", HERE.parent / "train.py"]
    for suffix in ("*.h", "*.cpp"):
        files.extend((ROOT / "bench/cpu").glob(suffix))
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(files)}


def plan():
    return dict(base="1e560f97c594e63ebd93582db350ea897ac914d1", sources=source_hashes(),
                archive=data.SHA256, torch=str(torch.__version__), numpy=np.__version__,
                python=platform.python_version(), platform=platform.platform(),
                compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
                processor=next(line.split(":")[1].strip() for line in Path("/proc/cpuinfo")
                               .read_text().splitlines() if line.startswith("model name")),
                cpus=list(lanes.choose_cpus()), seeds=list(pilot.SEEDS), pilot_seed=pilot.PILOT_SEED,
                treatments=["control", "treatment"], updates_per_book=pilot.UPDATES,
                context=512, batch=2, score_from=256, score_books=["B", "C"], max_ram=lanes.RAM,
                accelerator_count=0, cpu_seconds=LIMIT_CPU, wall_seconds=LIMIT_WALL,
                threshold=decision.LINE, guard=decision.GUARD, mean_cap=decision.COST)


def canonical(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def key(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def put(folder, name, body, plan_hash):
    raw = dict(plan=plan_hash, name=name, body=body)
    with (folder / (name + ".json")).open("x") as f:
        json.dump(dict(**raw, sha256=key(raw)), f, sort_keys=True, allow_nan=False)
        f.write("\n")


def get(folder, name, plan_hash):
    item = json.loads((folder / (name + ".json")).read_bytes())
    digest = item.pop("sha256")
    check(digest == key(item) and item["plan"] == plan_hash and item["name"] == name,
          "receipt or plan mismatch")
    return item["body"]


def verify_scale(pair, native, cpus):
    decision.validate(pair, cpus, 0, scale=True)
    check(set(native["hashes"]) == set(packed.FILES)
          and all(decision.sha(x) for x in native["hashes"].values())
          and native["gap_bpb"] == abs(native["scalar_bpb"] - native["dense_bpb"]),
          "native hash manifest or bpb mismatch")
    check(native["backend"] == "Engine B scalar" and native["bitplanes"] == 16 and
          native["threads"] == 1 and native["hashes"] == pair["treatment"]["files"]
          and native["bit_exact_rows"] == 512 and 0 < native["peak_bytes"] < 2_000_000_000
          and 0 <= native["max_abs_logit"] <= .05 and 0 <= native["gap_bpb"] <= .0005,
          "packed scalability check")
    return dict(step=decision.costs([pair], "step_ns"), forward=decision.costs([pair], "forward_ns"),
                peak_bytes=pair["resources"]["peak_bytes"])


def admit(prior):
    check(prior["pilot"]["pilot_cost_and_loss"] and
          max(prior["scale"]["step"][k] for k in ("mean_ratio", "mean_of_ratios")) <= decision.COST,
          "failed pilot or scale")
    projected = prior["projected"]
    check(projected["cpu_s"] <= LIMIT_CPU and projected["wall_s"] <= LIMIT_WALL, "projection")


def totals():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime, time.monotonic()


def verify(folder, config, *, include_screen=False):
    p, cpus = key(config), config["cpus"]
    check(get(folder, "plan", p) == config and source_hashes() == config["sources"],
          "different plan or source files")
    scales = verify_scale(get(folder, "scale", p), get(folder, "native", p), cpus)
    pair = get(folder, "pilot", p)
    local = decision.summarize([pair], cpus, pilot=True)
    # A screen panel has six times as many rows. Charge even the single
    # restoration check six times and assume no overlap for extra scoring.
    extra = 5 * sum(pair[arm]["eval_cpu_s"] for arm in lanes.ARMS)
    projected = {k: 60 + 32 * 1.25 * (local[k] + extra) for k in ("cpu_s", "wall_s")}
    result = dict(plan=p, scale=scales, pilot=local, projected=projected)
    if include_screen:
        admit(result)
        pairs = [get(folder, f"pair-{s}", p) for s in pilot.SEEDS]
        result["screen"] = decision.summarize(pairs, cpus)
        total = get(folder, "totals", p)
        for field, limit in (("cpu_s", LIMIT_CPU), ("wall_s", LIMIT_WALL)):
            check(result["screen"][field] <= total[field] + 1e-4 and total[field] <= limit,
                  "screen budget exceeded or incomplete clock")
        result["totals"] = total
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("plan", "scale", "pilot", "verify", "screen", "verify-screen"))
    ap.add_argument("out", type=Path)
    ap.add_argument("--archive", default=os.environ.get("K13_ARCHIVE"))
    args = ap.parse_args()
    folder, stage = args.out.resolve(), args.stage
    if stage.startswith("verify"):
        config = json.loads((folder / "plan.json").read_bytes())["body"]
        print(json.dumps(verify(folder, config, include_screen=stage == "verify-screen"), indent=2))
        return
    config = plan()
    cpus, p = config["cpus"], key(config)
    if stage == "plan":
        folder.mkdir(parents=True, exist_ok=False)
        put(folder, "plan", config, p)
        print(p)
        return
    check(get(folder, "plan", p) == config, "different source, platform, or settings")
    common = dict(archive=str(Path(args.archive).resolve(strict=True)), cpus=cpus)
    if stage == "scale":
        check(not (folder / "scale.json").exists(), "scale already run")
        pair = lanes.run_pair(scale.worker, 901, 0, cpus, dict(common, out=str(folder)),
                              timeout=1200, cpu_budget=2350)
        put(folder, "scale", pair, p)
        native = packed.verify(folder / "checkpoint")
        put(folder, "native", native, p)
        print(verify_scale(pair, native, cpus))
    elif stage == "pilot":
        check(not (folder / "pilot.json").exists(), "pilot already run")
        pair = lanes.run_pair(pilot.worker, pilot.PILOT_SEED, 0, cpus, dict(common, pilot=True))
        put(folder, "pilot", pair, p)
        print(json.dumps(decision.summarize([pair], cpus, pilot=True), indent=2))
    else:
        admit(verify(folder, config))
        check(not list(folder.glob("pair-*.json")), "screen already started")
        cpu0, wall0 = totals()
        for index, seed in enumerate(pilot.SEEDS):
            cpu, wall = totals()
            pair = lanes.run_pair(pilot.worker, seed, index, cpus, dict(common, pilot=False),
                                  timeout=min(LIMIT_WALL - (wall-wall0), 600),
                                  cpu_budget=LIMIT_CPU - (cpu-cpu0))
            put(folder, f"pair-{seed}", pair, p)
            decision.validate(pair, cpus, index)
        cpu, wall = totals()
        put(folder, "totals", dict(cpu_s=cpu-cpu0, wall_s=wall-wall0), p)
        print(json.dumps(verify(folder, config, include_screen=True), indent=2))


if __name__ == "__main__":
    main()
