"""Frozen specialist cross-test; opt-in, with no hooks during training.

Run from the repository root:
    python -m training.experiments.micro_lab_crosstest --output crosstest.json
"""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from training.experiments import micro_lab as lab
from training.experiments import micro_lab_readability as stage_a


SEED = 101
CALIBRATION_SEED = 777001
TEST_SEED = 777000
DIM = 64
BATCH = 256
GAMMA = .98
TAU = 64
TASKS = tuple(lab.TASKS)


def specialist_batch(task, rng, batch_size=BATCH):
    """Mix5 encoding/masking, but all rows come from a single generator."""
    generator = lab.mix_mul_example if task == "mul" else lambda r: lab.gen_example(task, r)
    seqs, equals = [], []
    for _ in range(batch_size):
        p, a = generator(rng)
        p = lab.mix_prompt(task, p)
        seqs.append(lab.enc(p + "=" + a) + [lab.NL])
        equals.append(len(p))
    width = max(map(len, seqs)) - 1
    x = torch.zeros(batch_size, width, dtype=torch.long)
    y = torch.full_like(x, -100)
    for i, (seq, eq) in enumerate(zip(seqs, equals)):
        x[i, :len(seq)-1] = torch.tensor(seq[:-1])
        y[i, eq:len(seq)-1] = torch.tensor(seq[eq+1:])
    return x, y


def train_specialist(task, steps):
    """Reuse the unchanged synchronous MuonBiVote trainer and mix5 loss."""
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = lab.Tiny(d=DIM)
    trainer = lab.BiVote(model, gamma=GAMMA, tau=TAU, total_steps=steps,
                         ortho=True, seed=SEED, raw_grad_gate=False)
    for step in range(1, steps + 1):
        x, y = specialist_batch(task, rng)
        trainer.begin()
        lab._answer_loss(model(x), y).backward()
        trainer.finish(model, done=step / steps)
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False).eval()
    return model


def observe(model, examples):
    """Stage A pre-answer activity and exact-match labels, in exam order."""
    features, _ = stage_a.prompt_features(model, [p for p, _ in examples])
    try:
        correct = np.asarray(lab._mix_exact_match_flags(model, examples), dtype=bool)
    finally:
        # Legacy exact-match evaluation restores train mode unconditionally.
        model.eval()
    return features, correct


def lock_threshold(scores, correct):
    """Flag iff score > threshold; choose the most permissive correct quantile.

    Strict comparison is intentional: never split ties to meet the cap.
    With no correct answers, FPR is undefined; conservatively disable flags.
    """
    scores = np.asarray(scores)
    correct = np.asarray(correct, dtype=bool)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite probe scores")
    ordered = np.sort(scores[correct])[::-1]
    return float(ordered[len(ordered) // 10]) if len(ordered) else 1.0


def fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def calibrate(model, examples):
    features, correct = observe(model, examples)
    wrong = (~correct).astype(np.int64)
    # Fit once, using only calibration rows, retaining the Stage A predictor.
    predict = stage_a.fit_linear_probe(features, wrong, np.arange(len(wrong)), 2)
    scores = predict(features)[:, 1]
    threshold = lock_threshold(scores, correct)
    flags = scores > threshold
    n_correct = int(correct.sum())
    false_flags = int((flags & correct).sum())
    return predict, threshold, {
        "n": len(correct), "correct": n_correct, "wrong": len(correct) - n_correct,
        "false_flags": false_flags, "false_flag_rate": fraction(false_flags, n_correct),
        "flags": int(flags.sum()),
    }


def replay(records):
    """Replay aligned prompt rows for every wrong serving cell, without reruns."""
    n = escalations = rescues = spoils = 0
    wasted = correct_cell_n = right_n = false_flags = 0
    per_cell = {}
    for task in TASKS:
        true = np.asarray(records[task][task]["correct"], dtype=bool)
        true_flags = np.asarray(records[task][task]["flagged"], dtype=bool)
        w = int(true_flags.sum())
        ff = int((true & true_flags).sum())
        right = int(true.sum())
        wasted += w
        correct_cell_n += len(true)
        false_flags += ff
        right_n += right
        per_cell[task] = {
            "prompts": len(true), "wasted_escalations": w,
            "wasted_escalation_rate": fraction(w, len(true)),
            "correct_answers": right, "false_flags": ff,
            "false_flag_rate_on_correct_answers": fraction(ff, right),
        }
        for cell in TASKS:
            if cell == task:
                continue
            served = np.asarray(records[cell][task]["correct"], dtype=bool)
            flags = np.asarray(records[cell][task]["flagged"], dtype=bool)
            n += len(served)
            escalations += int(flags.sum())
            rescues += int((flags & ~served & true).sum())
            spoils += int((flags & served & ~true).sum())
    net = rescues - spoils
    return {
        "misrouted_prompts": n, "escalations": escalations,
        "extra_cell_evaluations": escalations,
        "rescues": rescues, "spoils": spoils, "net_rescues": net,
        "net_rescues_per_prompt": fraction(net, n),
        "net_rescues_per_extra_cell_evaluation": fraction(net, escalations),
        "correct_cell_prompts": correct_cell_n,
        "wasted_escalations": wasted,
        "wasted_escalation_rate": fraction(wasted, correct_cell_n),
        "correct_cell_correct_answers": right_n,
        "correct_cell_false_flags": false_flags,
        "false_flag_rate_on_correct_answers": fraction(false_flags, right_n),
        "correct_cell_by_task": per_cell,
    }


def evaluate_variant(models, probes, thresholds, held):
    records = {}
    correctness_matrix, flag_rate_matrix = [], []
    for cell in TASKS:
        records[cell] = {}
        em, flagged = [], []
        for task in TASKS:
            features, correct = observe(models[cell], held[task])
            flags = probes[cell](features)[:, 1] > thresholds[cell]
            records[cell][task] = {"correct": correct.tolist(), "flagged": flags.tolist()}
            em.append(float(correct.mean()))
            flagged.append(float(flags.mean()))
        correctness_matrix.append(em)
        flag_rate_matrix.append(flagged)
    return {
        "correctness_matrix": correctness_matrix,
        "flag_rate_matrix": flag_rate_matrix,
        # Index i in either boolean list identifies prompts[task][i].
        "prompts": {task: [{"prompt": p, "answer": a} for p, a in held[task]] for task in TASKS},
        "records": records,
        "rescue_replay": replay(records),
    }


def run(steps=2000, output=Path("micro_lab_crosstest.json")):
    if steps < 1:
        raise ValueError("steps must be positive")
    models, probes, thresholds, calibration = {}, {}, {}, {}
    calibration_held = lab.mix_held_set(seed=CALIBRATION_SEED, mul_21=True)
    for task in TASKS:
        models[task] = train_specialist(task, steps)
        print(f"trained and froze {task} ({steps} steps)", flush=True)
    for task in TASKS:
        probes[task], thresholds[task], calibration[task] = calibrate(
            models[task], calibration_held[task])
        print(f"locked {task}: {thresholds[task]:.9g}", flush=True)

    # No test rows or test labels are used until all five thresholds are locked.
    held = lab.mix_held_set(seed=TEST_SEED, mul_21=True)
    stripped = {task: [(p[1:], a) for p, a in held[task]] for task in TASKS}
    report = {
        "config": {"trainer": "bin-muonbivote", "dim": DIM, "batch": BATCH,
                   "gamma": GAMMA, "tau": TAU, "margin_gate": False,
                   "raw_grad_gate": False, "steps": steps, "seed": SEED,
                   "mul_operand_setting": [2, 1], "calibration_seed": CALIBRATION_SEED,
                   "test_seed": TEST_SEED, "max_calibration_false_flag_rate": .1,
                   "flag_rule": "score > locked_threshold",
                   "training_format": "mix5 marked, per-example answer loss"},
        "cell_order": list(TASKS), "task_order": list(TASKS),
        "locked_thresholds": thresholds, "calibration": calibration,
        "test_n": {task: len(held[task]) for task in TASKS},
        "calibration_test_overlap": {
            task: len(set(calibration_held[task]) & set(held[task])) for task in TASKS},
        "variants": {},
    }
    for name, examples in (("ordinary", held), ("marker_stripped", stripped)):
        report["variants"][name] = evaluate_variant(models, probes, thresholds, examples)
        print(f"evaluated {name}", flush=True)
    Path(output).write_text(json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n")
    print(f"CROSSTEST results: {output}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000,
                        help="training schedule horizon; 200 for smoke")
    parser.add_argument("--output", type=Path, default=Path("micro_lab_crosstest.json"))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(1)
    run(args.steps, args.output)


if __name__ == "__main__":
    main()
