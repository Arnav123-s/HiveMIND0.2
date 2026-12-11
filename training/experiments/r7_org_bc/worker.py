"""Internal, single-thread CPU worker. No work happens on import.

The only learning engine is the pinned switch_org.machine.Machine: same
integer unit votes, tie-breaking, prefix scoring, guard veto and append rule.
R, P and H differ only in their row width profiles. A is trained once; each
B/C worker restores exactly that switch list and verifies the cached votes.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch

from training.experiments.switch_org.machine import Machine, Switch, mask_for, winner
from .fixture import generate, split_hashes
from .protocol import (ARMS, CANDIDATES, CHECKPOINTS, INPUT_WIRES, MASTERY_PP,
                       PHASES, PILOT_SEED, PROPOSAL_SALT, PYRAMID_PROFILES,
                       RANDOM_PROFILE, SEEDS_8, SHUFFLE_SALT, TRAIN_ROWS,
                       VOTE_BUDGET, WIDTHS, assert_frozen, third_index,
                       verify_base_hashes)
from .records import read_json, write_json

TARGETS = {
    "A": ("A",),
    "B": ("B", "B-exception", "B-stay"),
    "C": ("C", "C-disjoint", "C-compositional", "C-compositional-same-bank", "C-compositional-cross-bank"),
}
# Original first-90% crossings, plus the B-exception diagnostic. They do not
# enter admission, schedules, the primary metric or the decision margins.
CROSSINGS = {"A": TARGETS["A"], "B": ("B", "B-exception"), "C": TARGETS["C"]}


def width_profiles(arm, seed, phase_i):
    """H shuffles the *whole row profiles*, not just a marginal histogram."""
    assert arm in ARMS and 0 <= phase_i < len(PHASES)
    if phase_i == 0 or arm == "R":
        return (RANDOM_PROFILE,) * TRAIN_ROWS
    pyramid = tuple(PYRAMID_PROFILES[third_index(i)] for i in range(TRAIN_ROWS))
    if arm == "P":
        return pyramid
    rng = np.random.default_rng(np.random.SeedSequence([seed, SHUFFLE_SALT, phase_i]))
    shuffled = tuple(pyramid[int(i)] for i in rng.permutation(TRAIN_ROWS))
    assert Counter(shuffled) == Counter(pyramid)
    return shuffled


def proposals(seed, phase_i, example_index, widths):
    """The ONE variable-width proposal path, including R with width list [4].

    Each (seed, phase, example, candidate) gets its own RNG. Every candidate
    consumes the same permutation and width ticket, even for the single-width
    profile. Width only selects how many of the uniformly ordered raw wires
    to use. Different mistakes and widths therefore cannot desynchronize any
    later candidate or example. No arm appears in the seed or this function.
    """
    masks, chosen_widths = [], []
    for candidate_index in range(CANDIDATES):
        rng = np.random.default_rng(np.random.SeedSequence(
            [seed, PROPOSAL_SALT, phase_i, example_index, candidate_index],
        ))
        order = rng.permutation(INPUT_WIRES)
        ticket = int(rng.integers(0, 15))  # original common width ticket; 15 divisible by 1 and 5
        width = widths[ticket % len(widths)]
        masks.append(mask_for(order[:width]))
        chosen_widths.append(width)
    return masks, chosen_widths


class Inputs:
    """Raw rows and train/guard labels for Machine; a separate assessment view.

    Machine receives -1 for all assessment labels. The evaluator alone holds
    those labels and stratum metadata. No motif IDs, selector positions, or
    stratum flags are provided to the vote learner or proposal code.
    """
    def __init__(self, data):
        xs, ys = [], []
        self.rows, self.eval_rows = {}, {}
        offset = 0
        for p in PHASES:
            for name in ("train", "guard", "test"):
                split = data[p][name]
                length = len(split.x)
                rows = torch.arange(offset, offset + length, dtype=torch.int64, device="cpu")
                self.rows[p, name] = rows
                xs.append(split.x)
                ys.append(np.full(length, -1, dtype=np.int64) if name == "test" else split.y)
                offset += length
                if name != "test":
                    continue
                labels = torch.as_tensor(split.y, dtype=torch.int64, device="cpu")
                self.eval_rows[p] = (rows, labels)

                def subset(target, mask):
                    indices = torch.as_tensor(np.flatnonzero(mask), dtype=torch.int64, device="cpu")
                    self.eval_rows[target] = (rows[indices], labels[indices])

                if p == "B":
                    subset("B-exception", split.kind == 1)
                    subset("B-stay", split.kind == 0)
                elif p == "C":
                    subset("C-disjoint", split.kind == 0)
                    subset("C-compositional", split.kind == 1)
                    subset("C-compositional-same-bank", split.composition == 0)
                    subset("C-compositional-cross-bank", split.composition == 1)
        self.x, self.learner_y = np.concatenate(xs), np.concatenate(ys)

    def machine(self, switches=()):
        # All three are the original single global/ungated vote pool. Even the
        # pyramid and H use group 0; only their proposal-width schedule differs.
        machine = Machine("random", self.x, self.learner_y, None, "cpu", switches=switches)
        assert all((machine.y[self.rows[p, "test"]] == -1).all().item() for p in PHASES)
        return machine

    def score(self, machine, target):
        rows, labels = self.eval_rows[target]
        correct = int((winner(machine.votes[rows]) == labels).sum().item())
        total = len(rows)
        return {"correct": correct, "total": total, "accuracy_pp": 100.0 * correct / total}

    def scores(self, machine, phase):
        return {target: self.score(machine, target) for target in TARGETS[phase]}


def state_hash(machine):
    """Hash the entire ordered A switch list AND all cached integer vote state."""
    switches = [asdict(s) for s in machine.switches]
    h = hashlib.sha256(json.dumps(switches, sort_keys=True, separators=(",", ":")).encode("ascii"))
    h.update(machine.votes.detach().cpu().numpy().astype("<i8", copy=False).tobytes())
    return h.hexdigest()


def width_counts():
    return {str(w): 0 for w in WIDTHS}


def train_phase(machine, inputs, seed, phase, arm, folder):
    """One ordered pass, at most one accepted vote per mistaken row.

    The training timer includes profile construction, proposal RNG, the full
    pinned guard/seen-prefix selection, appends and width accounting. Held-out
    scores/crossings and file writes are diagnostic-only (charged in full wall
    time, not the training ratio); training never branches on them. A's timer
    is later charged to *every* arm.
    """
    start_time = time.perf_counter()
    phase_i = PHASES.index(phase)
    profiles = width_profiles(arm, seed, phase_i)
    train = inputs.rows[phase, "train"]
    guard = torch.cat([inputs.rows[p, "guard"] for p in PHASES[:phase_i+1]])
    phase_start = len(machine.switches)
    thirds = [{"third": i + 1, "planned_rows": 0, "planned_profile_rows": {},
               "rows_processed": 0, "mistakes": 0, "proposed_by_width": width_counts(),
               "accepted_by_width": width_counts(), "guard_rejected": 0} for i in range(3)]
    for i, profile in enumerate(profiles):
        third = thirds[third_index(i)]
        key = ",".join(map(str, profile))
        third["planned_rows"] += 1
        third["planned_profile_rows"][key] = third["planned_profile_rows"].get(key, 0) + 1
    log = {"phase": phase, "complete": False, "rows_processed": 0,
           "checkpoints": {}, "first90": dict.fromkeys(CROSSINGS[phase]), "thirds": thirds,
           "width_profile_sha256": hashlib.sha256(json.dumps(profiles).encode("ascii")).hexdigest(),
           "phase_votes": 0, "total_votes": phase_start}
    training_seconds = time.perf_counter() - start_time

    def first_crossings(row):
        for target in CROSSINGS[phase]:
            if log["first90"][target] is not None:
                continue
            score = inputs.score(machine, target)
            if score["correct"] * 100 >= MASTERY_PP * score["total"]:
                log["first90"][target] = {"status": "crossed", "at_row": row, "score": score,
                                           "phase_votes": len(machine.switches) - phase_start,
                                           "total_votes": len(machine.switches)}

    def save_progress(row):
        log.update(rows_processed=row, phase_votes=len(machine.switches) - phase_start,
                   total_votes=len(machine.switches), training_seconds=training_seconds)
        write_json(folder / f"{phase}_progress.json", log)

    log["checkpoints"]["0"] = inputs.scores(machine, phase)
    first_crossings(0)
    save_progress(0)
    for i in range(TRAIN_ROWS):
        row_start = time.perf_counter()
        accepted = False
        third = thirds[third_index(i)]
        at = int(train[i].item())
        third["rows_processed"] += 1
        if int(machine.votes[at].argmax().item()) != int(machine.y[at].item()):
            third["mistakes"] += 1
            if len(machine.switches) < VOTE_BUDGET:
                masks, actual_widths = proposals(seed, phase_i, i, profiles[i])
                for width in actual_widths:
                    third["proposed_by_width"][str(width)] += 1
                # Crucially, the same chooser, guard rows and group for R/P/H.
                chosen, rejected = machine.choose(masks, at, train[:i+1], guard, 0)
                third["guard_rejected"] += rejected
                if chosen is not None:
                    width = int(chosen[0]).bit_count()
                    assert width in profiles[i] and 0 < chosen[0] < (1 << INPUT_WIRES)
                    machine.append(Switch(*chosen, phase))
                    third["accepted_by_width"][str(width)] += 1
                    accepted = True
        training_seconds += time.perf_counter() - row_start
        row = i + 1
        if accepted:
            first_crossings(row)
        if row in CHECKPOINTS:
            log["checkpoints"][str(row)] = inputs.scores(machine, phase)
        # Preserve partial width counts even if an arm is terminated by a cap.
        if row in CHECKPOINTS or (row < TRAIN_ROWS and third_index(row) != third_index(i)):
            save_progress(row)
    for target, crossing in log["first90"].items():
        if crossing is None:
            log["first90"][target] = {"status": "censored", "at_row": None, "censored_after_rows": TRAIN_ROWS,
                                      "phase_votes_at_censor": len(machine.switches) - phase_start,
                                      "total_votes_at_censor": len(machine.switches)}
    assert len(machine.switches) <= VOTE_BUDGET
    assert sum(sum(t["accepted_by_width"].values()) for t in thirds) == len(machine.switches) - phase_start
    log["complete"] = True
    save_progress(TRAIN_ROWS)
    return log


def peak_rss_bytes():
    # Linux reports ru_maxrss in KiB; each arm is a fresh isolated process.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arm", choices=("A", *ARMS), required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--prefix", type=Path)
    args = parser.parse_args(argv)
    if os.environ.get("R7_INTERNAL_WORKER") != "1":
        parser.error("Internal worker: use the frozen R7 coordinator, not individual arms")
    assert_frozen()
    assert args.seed in (PILOT_SEED, *SEEDS_8)
    assert (args.arm == "A") == (args.prefix is None)
    assert len(os.sched_getaffinity(0)) == 1
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    verify_base_hashes(Path(__file__).resolve().parents[3])
    data = generate(args.seed)
    provenance = {"seed": args.seed, **split_hashes(data)}
    inputs = Inputs(data)
    del data
    if args.arm == "A":
        machine = inputs.machine()
        log = train_phase(machine, inputs, args.seed, "A", "R", args.folder)
        provenance["a_state_sha256"] = state_hash(machine)
        result = {"seed": args.seed, "arm": "A", "provenance": provenance,
                  "A_end": inputs.score(machine, "A"), "phases": {"A": log},
                  "switches": [asdict(s) for s in machine.switches],
                  "training_seconds": log["training_seconds"], "votes_total": len(machine.switches)}
    else:
        prefix = read_json(args.prefix)
        assert prefix["seed"] == args.seed and prefix["arm"] == "A" and prefix["complete"]
        assert provenance == {k: v for k, v in prefix["provenance"].items() if k != "a_state_sha256"}
        machine = inputs.machine(switches=[Switch(**s) for s in prefix["switches"]])
        provenance["a_state_sha256"] = state_hash(machine)
        assert provenance == prefix["provenance"], "A-state or split hash mismatch"
        assert inputs.score(machine, "A") == prefix["A_end"]
        # Durable proof of pairing *before* B/C, including on a later timeout.
        write_json(args.folder / "ready.json", {"seed": args.seed, "arm": args.arm, "provenance": provenance})
        b = train_phase(machine, inputs, args.seed, "B", args.arm, args.folder)
        a_after_b = inputs.score(machine, "A")
        c = train_phase(machine, inputs, args.seed, "C", args.arm, args.folder)
        result = {"seed": args.seed, "arm": args.arm, "provenance": provenance,
                  "A_end": prefix["A_end"], "phases": {"B": b, "C": c},
                  "retention": {"A_after_B": a_after_b, "A_after_C": inputs.score(machine, "A"),
                                "B_after_C": inputs.score(machine, "B")},
                  "training_seconds": b["training_seconds"] + c["training_seconds"],
                  "votes_total": len(machine.switches), "switches": [asdict(s) for s in machine.switches]}
    result.update(complete=True, worker_peak_rss_bytes=peak_rss_bytes(),
                  versions={"numpy": np.__version__, "torch": str(torch.__version__)})
    write_json(args.folder / "result.json", result)


if __name__ == "__main__":
    main()
