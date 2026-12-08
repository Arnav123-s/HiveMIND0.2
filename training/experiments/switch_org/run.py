"""Run/resume individual arm/seed jobs; only explicit invocation starts work."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import os

import numpy as np
import torch

from .data import PHASES, fingerprint, generate
from .machine import (ARMS, Machine, Switch, proposals, resolve_device, signed_margin,
                      tensor, winner)

VERSION = 2
SEEDS = (11, 23, 37, 53, 71)


@dataclass(frozen=True)
class Config:
    train: int = 1000
    heldout: int = 300
    budget: int = 3000
    candidates: int = 128
    log_every: int = 50
    plateau: int = 2


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def run_one(root, arm, seed, cfg, device, stop_after=None):
    """Checkpoint at each log interval/phase end; replay at most one interval.

    stop_after is a local test hook counting examples from the start of the stream.
    """
    folder = Path(root) / arm / f"seed_{seed}"
    checkpoint = folder / "checkpoint.json"
    data = generate(seed, cfg.train, cfg.heldout)
    digest = fingerprint(data)
    meta = {"version": VERSION, "arm": arm, "seed": seed, "config": asdict(cfg),
            "data_sha256": digest}
    splits = {}
    pos = 0
    xs, ys = [], []
    for p in PHASES:
        for name in ("train", "guard", "test"):
            sp = data[p][name]
            splits[p, name] = np.arange(pos, pos + len(sp.x))
            pos += len(sp.x)
            xs.append(sp.x)
            ys.append(sp.y)
    x, y = np.concatenate(xs), np.concatenate(ys)
    rows = {k: tensor(v, device) for k, v in splits.items()}
    # A seed-paired random two-wire front selector; local copies of other wires.
    selector = np.random.default_rng(np.random.SeedSequence([seed, 333])).choice(64, 2, replace=False).tolist()
    state = {"meta": meta, "phase_i": 0, "next_example": 0, "switches": [],
             "logs": [], "first90": {}, "layer": 0, "frozen": [], "best": None,
             "stale": 0, "claimed": [], "phase_start": 0, "attempted": 0,
             "rejected": 0, "bank_attempted": [0]*4, "bank_rejected": [0]*4,
             "false_fires": 0, "false_switches": 0, "a_hits": [], "a_margin": None, "a_winning_margin": None, "complete": False}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state["meta"] != meta:
            raise ValueError(f"Incompatible checkpoint: {checkpoint}; use a new output folder")
    machine = Machine(arm, x, y, selector, device, [Switch(**s) for s in state["switches"]])
    a_test = rows["A", "test"]

    def save():
        state["switches"] = [asdict(s) for s in machine.switches]
        atomic_json(checkpoint, state)

    def accuracy(rr):
        return float((winner(machine.votes[rr]) == machine.y[rr]).double().mean().item())

    def metrics(p, n):
        test = rows[p, "test"]
        held = accuracy(test)
        train = rows[p, "train"][:n]
        # Report the training prefix, never unrevealed labels.
        train_acc = accuracy(train) if n else None
        current_a = winner(machine.votes[a_test]) == machine.y[a_test]
        margin = float(signed_margin(machine.votes[a_test], machine.y[a_test]).double().mean().item())
        top = machine.votes[a_test].topk(2, dim=1).values
        winning_margin = float((top[:, 0]-top[:, 1]).double().mean().item())
        prev = state["a_hits"]
        retention = float(current_a.double().mean().item())
        retained_correct = (float(current_a[tensor(prev, device)].double().mean().item())
                            if prev else None)
        used = len(machine.switches) - state["phase_start"]
        r = {"phase": p, "examples": n, "switches_total": len(machine.switches),
             "switches_phase": used, "heldout": held, "train": train_acc,
             "gap_pp": None if train_acc is None else 100 * (train_acc-held),
             "a_accuracy": retention, "a_retained_correct": retained_correct,
             "a_signed_margin": margin, "a_signed_margin_decay": None if state["a_margin"] is None else state["a_margin"]-margin,
             "a_winning_margin": winning_margin, "a_margin_decay": None if state["a_winning_margin"] is None else state["a_winning_margin"]-winning_margin,
             "guard_attempted": state["attempted"], "guard_rejected": state["rejected"],
             "guard_rejection": state["rejected"]/state["attempted"] if state["attempted"] else None,
             "bank_attempted": state["bank_attempted"][:], "bank_rejected": state["bank_rejected"][:],
             "bank_rejection": [r/a if a else None for r,a in zip(state["bank_rejected"],state["bank_attempted"])],
             "crosstalk": state["false_fires"]/(used*len(a_test)) if p != "A" and used else None,
             "crosstalk_switch_fraction": state["false_switches"]/used if p != "A" and used else None,
             "false_fires": state["false_fires"], "active_layer": state["layer"],
             "frozen_layers": state["frozen"][:], "claimed_banks": state["claimed"][:],
             "first90": dict(state["first90"])}
        if p == "C":
            for k, label in enumerate(("C-disjoint", "C-compositional")):
                sub = test[tensor(np.flatnonzero(data[p]["test"].kind == k), device)]
                r[label] = accuracy(sub)
        return r

    def threshold(p, n):
        test = rows[p, "test"]
        subsets = {p: test}
        if p == "C":
            for k, name in enumerate(("C-disjoint", "C-compositional")):
                subsets[name] = test[tensor(np.flatnonzero(data[p]["test"].kind == k), device)]
        for key, rr in subsets.items():
            if key not in state["first90"] and accuracy(rr) >= .9:
                state["first90"][key] = {"phase_switches": len(machine.switches)-state["phase_start"],
                                         "total_switches": len(machine.switches), "examples": n}

    if not state["complete"]:
        for phase_i in range(state["phase_i"], 3):
            p = PHASES[phase_i]
            start = state["next_example"]
            guard = torch.cat([rows[q, "guard"] for q in PHASES[:phase_i+1]])
            if start == 0:
                threshold(p, 0)
            for i in range(start, cfg.train):
                at = int(splits[p, "train"][i])
                can_add = len(machine.switches) < cfg.budget and (arm != "stack" or state["layer"] < 5)
                if can_add and int(machine.votes[at].argmax().item()) != int(y[at]):
                    masks, group = proposals(arm, seed, phase_i, i, cfg.train, cfg.candidates, state["layer"], selector)
                    if arm == "columns":
                        group = int(machine.banks[at].item())
                        if group not in state["claimed"]:
                            # Claim a selector-defined domain before any bank vote is added.
                            state["claimed"].append(group)
                    chosen, rejected = machine.choose(masks, at, rows[p, "train"][:i+1], guard, group)
                    state["attempted"] += len(masks)
                    state["rejected"] += rejected
                    if arm == "columns":
                        state["bank_attempted"][group] += len(masks)
                        state["bank_rejected"][group] += rejected
                    if chosen:
                        fire = machine.append(Switch(*chosen, p))
                        if p != "A":
                            false = fire[a_test] & (machine.y[a_test] != chosen[2])
                            state["false_fires"] += int(false.sum().item())
                            state["false_switches"] += int(false.any().item())
                        threshold(p, i+1)
                n = i+1
                state["next_example"] = n
                if n % cfg.log_every == 0 or n == cfg.train:
                    if arm == "stack" and state["layer"] < 5:
                        score = accuracy(rows[p, "guard"])
                        if state["best"] is None or score > state["best"]:
                            state["best"], state["stale"] = score, 0
                        else:
                            state["stale"] += 1
                        if state["stale"] >= cfg.plateau:
                            state["frozen"].append(state["layer"])
                            state["layer"] += 1
                            state["best"], state["stale"] = None, 0
                    row = metrics(p, n)
                    state["logs"].append(row)
                    print(f"{arm:15s} {seed:3d} {p} {n:4d} switches={row['switches_total']:4d} held={row['heldout']:.3f}", flush=True)
                    save()
                if stop_after is not None and phase_i*cfg.train+n >= stop_after and n < cfg.train:
                    save()
                    return state
            if p == "A":
                state["a_hits"] = torch.nonzero(winner(machine.votes[a_test]) == machine.y[a_test]).flatten().tolist()
                state["a_margin"] = float(signed_margin(machine.votes[a_test], machine.y[a_test]).double().mean().item())
                top = machine.votes[a_test].topk(2, dim=1).values
                state["a_winning_margin"] = float((top[:, 0]-top[:, 1]).double().mean().item())
            state.update(phase_i=phase_i+1, next_example=0, phase_start=len(machine.switches),
                         attempted=0, rejected=0, bank_attempted=[0]*4, bank_rejected=[0]*4,
                         false_fires=0, false_switches=0, best=None, stale=0)
            save()
            if stop_after is not None and (phase_i+1)*cfg.train >= stop_after:
                return state
        state["complete"] = True
        save()
    # The final result exposes everything without requiring checkpoint internals.
    phases = {p: next(row for row in reversed(state["logs"]) if row["phase"] == p) for p in PHASES}
    result = {"meta": meta, "selector": selector if arm == "columns" else None,
              "first90": state["first90"], "phases": phases, "logs": state["logs"],
              "switches": state["switches"], "complete": True}
    atomic_json(folder / "result.json", result)
    return state


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/switch_org"))
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--smoke", action="store_true", help="small one-seed default (not decision evidence)")
    p.add_argument("--train", type=int)
    p.add_argument("--heldout", type=int)
    p.add_argument("--budget", type=int)
    p.add_argument("--candidates", type=int, default=128)
    args = p.parse_args(argv)
    cfg = Config(train=args.train if args.train is not None else (100 if args.smoke else 1000),
                 heldout=args.heldout if args.heldout is not None else (60 if args.smoke else 300),
                 budget=args.budget if args.budget is not None else (300 if args.smoke else 3000),
                 candidates=args.candidates)
    if cfg.train < 1 or cfg.heldout < 12 or cfg.budget < 1 or cfg.candidates < 1:
        p.error("train, budget, candidates must be positive; heldout must be >= 12")
    if args.smoke and args.output == Path("runs/switch_org"):
        args.output = Path("runs/switch_org_smoke")
    seeds = SEEDS[:1] if args.smoke and tuple(args.seeds) == SEEDS else args.seeds
    device = resolve_device(args.device)
    torch.set_num_threads(1)
    for seed in seeds:
        for arm in args.arms:
            run_one(args.output, arm, seed, cfg, device)


if __name__ == "__main__":
    main()
