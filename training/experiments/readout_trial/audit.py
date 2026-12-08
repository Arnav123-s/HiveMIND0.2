"""Replay only the disputed readout measurements; never run the full grid.

Without --include-delay, the learning/correction prefix suffices for fanout
and a lower bound on monotonicity. The optional delayed replay is limited to
FLAT's observer and clean/contaminated CMEM subtype recall.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path

from .machine import Machine
from .readout import Arm
from .stream import Stream, Switch
from .trial import Config, COMPOSITION_STARTS, composition, correlated


def replay_seed(seed, cfg, include_delay=False):
    stream = Stream(seed)
    learning, correction, unrelated = stream.events(cfg.updates if include_delay else 0)
    probes = tuple(row[2] for row in stream.heldout(1, "probes"))
    subtype = tuple(row for row in stream.heldout(cfg.heldout_per_subtype)
                    if row[:2] == (0, 0))
    row = {"seed": seed, "arms": {}}
    for arm in Arm:
        machine = Machine(arm, stream, probes)
        for event in learning:
            machine.learn(event)
        for event in correction:
            machine.learn(event, check_miss=False)
        rate = machine.refused/machine.attempts if machine.attempts else 0.0
        before = machine.falls
        row["arms"][arm.value] = {
            "attempts": machine.attempts, "refused": machine.refused, "rate": rate,
            "falls_before_delay": before, "positive_proposals": machine.positive_proposals,
            "proposals_with_refusal": machine.proposals_with_refusal,
        }
        if include_delay and arm in (Arm.FLAT, Arm.CMEM):
            for event in unrelated:
                machine.learn(event, check_miss=False)
            if arm == Arm.FLAT:
                row["flat_monotonicity"] = {
                    "seed": seed, "falls": machine.falls, "falls_before_delay": before,
                    "falls_during_delay": machine.falls-before,
                    "append_checks": machine.append_checks, "seal_checks": machine.seal_checks,
                }
            else:
                row["contamination"] = {"clean": machine.accuracy(subtype)}
    if include_delay:
        machine = Machine(Arm.CMEM, stream, contaminated=True)
        for event in learning:
            machine.learn(event)
        for event in correction + unrelated:
            machine.learn(event, check_miss=False)
        row["contamination"]["contaminated"] = machine.accuracy(subtype)
    row["original_composition"] = composition(stream, cfg.heldout_per_subtype)
    row["composition_4"] = composition(stream, 4)
    row["composition_thresholds"] = [
        stream.threshold_for(tuple(Switch.single(w) for w in range(start,start+64)),stream.bank)
        for start in COMPOSITION_STARTS
    ]
    row["correlated"] = correlated(stream, cfg.correlated_words, cfg.cue_probes)
    row["latent"] = correlated(stream, cfg.correlated_words, cfg.cue_probes, latent=True)
    return row


def compare_saved(saved, replay):
    """Compare fields actually replayed, not primary accuracy or survival."""
    differences = []
    for arm in Arm:
        a = arm.value
        raw, fresh = saved["arms"][a], replay["arms"][a]
        for key in ("attempts", "refused", "rate", "positive_proposals", "proposals_with_refusal"):
            if key in raw["fanout"] and raw["fanout"][key] != fresh[key]:
                differences.append(f"{a} fanout {key}")
        mon = raw["monotonicity"]
        if mon["falls"] < fresh["falls_before_delay"]:
            differences.append(f"{a} monotonicity below prefix lower bound")
        if "falls_before_delay" in mon and mon["falls_before_delay"] != fresh["falls_before_delay"]:
            differences.append(f"{a} falls before delay")
        if arm != Arm.FLAT and mon["falls"] != 0:
            differences.append(f"{a} affirmative monotonicity")
        if arm == Arm.FLAT and "flat_monotonicity" in replay:
            for key in ("falls", "append_checks", "seal_checks"):
                if mon[key] != replay["flat_monotonicity"][key]:
                    differences.append(f"{a} monotonicity {key}")
        if saved["composition"][a] != replay["original_composition"][a]:
            differences.append(f"{a} composition")
        for key in ("correlated", "latent"):
            if saved[key][a] != replay[key][a]:
                differences.append(f"{a} {key} score samples")
    if "contamination" in replay and saved["contamination"] != replay["contamination"]:
        differences.append("CMEM contamination recall")
    return differences


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="optional saved trial JSON to compare directly")
    parser.add_argument("--start-seed",type=int,default=31000)
    parser.add_argument("--seeds",type=int,default=10)
    parser.add_argument("--include-delay",action="store_true")
    parser.add_argument("--jobs",type=int,default=1)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.seeds < 1:
        parser.error("jobs and seeds must be positive")
    saved = json.loads(args.results.read_text()) if args.results else None
    cfg = Config(**saved["config"]) if saved else Config()
    seeds = [row["seed"] for row in saved["seeds"]] if saved else range(args.start_seed,args.start_seed+args.seeds)
    worker = partial(replay_seed,cfg=cfg,include_delay=args.include_delay)
    if args.jobs == 1:
        rows = list(map(worker,seeds))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            rows = list(pool.map(worker,seeds))
    out = {"kind":"targeted-replay (not a full-grid result)","config":asdict(cfg),
           "include_delay":args.include_delay,"seeds":rows}
    if saved:
        out["differences"] = {str(raw["seed"]):compare_saved(raw,row)
                              for raw,row in zip(saved["seeds"],rows)}
    args.output.write_text(json.dumps(out,indent=2)+"\n")
    if saved and any(out["differences"].values()):
        print(json.dumps(out["differences"],indent=2))
        return 1
    print(f"Wrote {args.output}; {len(rows)} targeted seed replays.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
