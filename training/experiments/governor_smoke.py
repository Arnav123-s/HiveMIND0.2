"""Preregistered Pressure-Gated Elastic Governor smoke; no parameter tuning.

Run from repo root with python -m training.experiments.governor_smoke OUTDIR.
Each trainer shares the harness' torch, data, and counter seeds.
"""
import argparse
import json
from pathlib import Path

import torch

from training.experiments import micro_lab as lab

TRAINERS = ("bin-bivote", "bin-pwm", "bin-muonbivote")
MODES = ("gov", "12", "16", "24", "32")


def run(name, mode):
    torch.set_num_threads(1)
    return lab.run_cell("add", name, 250, bs=256, dim=64,
                        tau=64 if mode == "gov" else int(mode),
                        stagger=True, servo=mode == "gov", trace=True)


def summarize(gov, fixed):
    history = gov["governor_history"]
    thresholds = torch.tensor([[t for layer in h["thresholds"] for t in layer]
                               for h in history])
    anchors = torch.tensor([[sc[4] for layer, sc in zip(h["thresholds"], h["scales"])
                             for _ in layer] for h in history])
    floors = torch.tensor([sc[2] for layer, sc in zip(history[-1]["thresholds"],
                                                      history[-1]["scales"]) for _ in layer])
    assert thresholds.shape == (250, 1728)
    median100, median250 = (float(torch.quantile(thresholds[i], .5)) for i in (99, 249))
    iqr100 = float(torch.quantile(thresholds[99], .75) - torch.quantile(thresholds[99], .25))
    floor_share = float((thresholds[-1] == floors).float().mean())
    anchor = float(torch.quantile(anchors[-1].float(), .5))
    offsets = thresholds - anchors
    visits = float(((offsets[49:200] > 0).any(0) & (offsets[49:200] < 0).any(0)).float().mean())
    glued = float((offsets[49:].abs() <= 2).all(0).float().mean())
    best = min(fixed, key=lambda r: r["final_train_loss"])
    loss_delta = gov["final_train_loss"] - best["final_train_loss"]
    em_delta = gov["exact_match"] - best["exact_match"]
    reversal_delta = gov["reversal_rate"] - best["reversal_rate"]
    gate1 = floor_share <= .10 and .65 * anchor <= median250 <= 1.35 * anchor and median250 >= 12
    gate2 = iqr100 >= 4 and visits >= .05
    gate3 = loss_delta <= .02 and em_delta >= -.01 and reversal_delta <= 0
    return dict(rows=1728, floor_share=floor_share, median100=median100,
                median250=median250, iqr100=iqr100, anchor250=anchor,
                anchor_min250=int(anchors[-1].min()), anchor_max250=int(anchors[-1].max()),
                visits=visits, glued=glued, best_fixed=best["tau"],
                loss=gov["final_train_loss"], em=gov["exact_match"],
                reversal=gov["reversal_rate"], loss_delta=loss_delta,
                em_delta=em_delta, reversal_delta=reversal_delta,
                gate1=gate1, gate2=gate2, gate3=gate3,
                kill_floor=gov["trainer"] == "bin-bivote" and (floor_share > .25 or median250 <= 10),
                kill_glued=gate1 and glued > .90, kill_loss=loss_delta > .03)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--trainer", choices=TRAINERS)
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    for name in (args.trainer,) if args.trainer else TRAINERS:
        for mode in (args.mode,) if args.mode else MODES:
            result = run(name, mode)
            path = args.outdir / f"gov-{name}-{mode}.json"
            path.write_text(json.dumps(result))
            print(name, mode, result["final_train_loss"], result["exact_match"],
                  result["reversal_rate"], flush=True)
    if not args.trainer and not args.mode:
        for name in TRAINERS:
            gov, *fixed = [json.loads((args.outdir / f"gov-{name}-{mode}.json").read_text())
                           for mode in MODES]
            print(name, json.dumps(summarize(gov, fixed)), flush=True)


if __name__ == "__main__":
    main()
