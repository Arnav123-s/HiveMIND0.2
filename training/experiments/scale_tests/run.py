"""Explicit local runner. Default is canonical; --smoke runs one tiny paired seed."""
import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from training.experiments.switch_org.run import SEEDS, atomic_json
from . import probation, freeze, retirement

VERSION = 1


@dataclass(frozen=True)
class Config:
    initial: int = 1024
    gap: int = 2048
    returns: int = 512
    retention: int = 128  # per non-rare rule
    budget: int = 256
    window: int = 64
    min_hits: int = 3
    candidates: int = 96
    history: int = 128
    guard: int = 24
    freeze_budget: int = 8
    capacity: int = 24
    rare_rules: int = 12
    idle: int = 64
    dormancy: int = 1024
    pressure: int = 4


SMOKE = Config(initial=64, gap=96, returns=16, retention=8, budget=24,
               window=12, min_hits=2, candidates=24, history=24, guard=8,
               freeze_budget=2, capacity=8, rare_rules=4, idle=24, dormancy=32, pressure=2)


def run_seed(seed, cfg):
    return {"seed": seed,
            "T1": {str(noise): {arm: probation.run(seed, cfg, noise, arm) for arm in probation.ARMS}
                   for noise in (0.0, 0.1)},
            "T2": freeze.run(seed, cfg),
            "T3": {arm: retirement.run(seed, cfg, arm) for arm in retirement.ARMS},
            "T3_saturated": {arm: retirement.run(seed, cfg, arm, saturated=True) for arm in retirement.ARMS}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="one small seed; NOT evidence")
    parser.add_argument("--output", type=Path, help="fresh output directory")
    args = parser.parse_args(argv)
    cfg, seeds = (SMOKE, SEEDS[:1]) if args.smoke else (Config(), SEEDS)
    root = args.output or Path("runs/scale_tests_smoke" if args.smoke else "runs/scale_tests")
    if (root/"results.json").exists():
        parser.error("results.json already exists; choose a fresh --output")
    torch.set_num_threads(1)
    result = {"version": VERSION, "config": asdict(cfg), "smoke": args.smoke, "seeds": []}
    if args.smoke:
        print("SMOKE — NOT EVIDENCE (one seed, reduced scale)", flush=True)
    for seed in seeds:
        print(f"Running paired seed {seed}", flush=True)
        result["seeds"].append(run_seed(seed, cfg))
        atomic_json(root/"results.json", result)
    from .report import make_report
    report = make_report(root)
    print(report.read_text(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
