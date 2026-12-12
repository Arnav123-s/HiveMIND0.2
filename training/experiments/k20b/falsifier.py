"""Seed 977 only. The control lane has the same head with its initial bits fixed."""
import argparse
import json
import os
from pathlib import Path
from statistics import fmean

from . import data, decision, lanes, pilot, run
from .decision import check

ARMS = ["frozen", "trained"]
BASE = "00f3255c786219a5515799bbc2d29d6c6984ea43"


def plan():
    config = run.plan()
    # The screen's seeds, budgets and guard do not belong to this comparison.
    for field in ("seeds", "cpu_seconds", "wall_seconds", "guard"):
        del config[field]
    config.update(source_commit=BASE, treatments=ARMS, preserve_null=True,
                  distant_age=128, shuffle_threshold=decision.LINE)
    return config


def summarize(pair, cpus):
    decision.validate(pair, cpus, 0, pilot=True, falsifier=True)
    frozen, trained = pair["control"], pair["treatment"]
    for field in ("initial_head", "initial_head_bits", "extra_rng"):
        check(decision.sha(trained[field]) and trained[field] == frozen[field], "unmatched " + field)
    check(frozen["losses"][0] == trained["losses"][0], "different first forward")
    scores = {}
    for arm, a in zip(ARMS, (frozen, trained), strict=True):
        check(a["arm"] == arm and all(0 < a[k] <= 128 for k in ("alpha_changed", "beta_changed")),
              "wrong arm or untrained head rows")
        diag = a["ablation"]
        changes = a["head_changes_by_step"]
        check(len(changes) == 2 * pilot.UPDATES and
              all(type(x) is int and 0 <= x <= 128**2 for x in changes) and
              changes[-1] == sum(diag["changes"]) and decision.sha(a["final_head_bits"]),
              "invalid switch history")
        if arm == "frozen":
            check(not any(changes) and a["initial_head_bits"] == a["final_head_bits"],
                  "frozen switches moved")
        else:
            check(a["initial_head_bits"] != a["final_head_bits"], "trained switches unchanged")
        # Both lanes use the pilot's "trained" label for their own intact state.
        loss = fmean(a["b_c"])
        shuffled, near = fmean(diag["trained_far_shuffle"]), fmean(diag["trained_near"])
        n = data.PILOT_ROWS
        scores[arm] = dict(loss=loss, persuasion=fmean(a["b_c"][:n]), alice=fmean(a["b_c"][n:]),
                           emma_after_a=fmean(a["a_after_a"]), emma_after_b=fmean(a["a_after_b"]),
                           shuffled=shuffled, shuffle_cost=shuffled-loss, near=near, near_cost=near-loss)
    gain = scores["frozen"]["loss"] - scores["trained"]["loss"]
    return dict(bpb=scores, trained_minus_frozen_loss=-gain, trained_gain=gain,
                gain_met=gain >= decision.LINE,
                shuffle_met=scores["trained"]["shuffle_cost"] >= decision.LINE,
                step=decision.costs([pair], "step_ns"), forward=decision.costs([pair], "forward_ns"),
                resources=pair["resources"])


def verify(folder):
    config = json.loads((folder / "plan.json").read_bytes())["body"]
    p = run.key(config)
    check(run.get(folder, "plan", p) == config and config["sources"] == run.source_hashes()
          and config["source_commit"] == BASE and config["archive"] == data.SHA256
          and config["pilot_seed"] == pilot.PILOT_SEED and config["treatments"] == ARMS
          and config["threshold"] == config["shuffle_threshold"] == decision.LINE
          and config["preserve_null"] is True and config["distant_age"] == 128,
          "different falsifier plan or sources")
    return dict(plan=p, **summarize(run.get(folder, "falsifier", p), config["cpus"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("run", "verify"))
    ap.add_argument("folder", type=Path)
    ap.add_argument("--archive", default=os.environ.get("K13_ARCHIVE"))
    args = ap.parse_args()
    if args.stage == "run":
        config = plan()
        p, cpus = run.key(config), config["cpus"]
        archive = str(Path(args.archive).resolve(strict=True))
        args.folder.mkdir(parents=True, exist_ok=False)
        run.put(args.folder, "plan", config, p)
        pair = lanes.run_pair(pilot.worker, pilot.PILOT_SEED, 0, cpus,
                              dict(archive=archive, cpus=cpus, pilot=True, falsifier=True))
        run.put(args.folder, "falsifier", pair, p)
    print(json.dumps(verify(args.folder), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
