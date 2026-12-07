"""Offline linear readability probes for the calibrated binary mix5 micro-lab.

Run: python -m training.experiments.micro_lab_readability [--steps 200]
No probe hook is installed until the final training checkpoint is loaded.
"""
import argparse
from dataclasses import dataclass
import json
import random
from pathlib import Path
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

from training.experiments import micro_lab as lab

GROUPS = 8
SHIFTS = (2, 5, 8)
SCALE = 1 << 20
SPLIT_SEED = 777002


def group_rates(activation):
    """Q20 relative positive-activation rate, (..., channels) -> (..., 8).

    Equal contiguous groups; divide each group's positive fraction by the
    layer-wide positive fraction. Sum is eight (within Q20 rounding), or
    zero for a completely inactive layer. No activation magnitude is used.
    """
    if activation.shape[-1] < GROUPS or activation.shape[-1] % GROUPS:
        raise ValueError("channels must be a positive multiple of eight")
    counts = (activation > 0).reshape(*activation.shape[:-1], GROUPS, -1).sum(-1)
    total = counts.sum(-1, keepdim=True)
    return (counts * (GROUPS * SCALE) + total // 2) // total.clamp_min(1)


class ChannelSummary:
    """Independent EMA state per batch row, layer and group, in Q20 integers."""

    def reset(self, batch_size, layers):
        self.current = torch.zeros(batch_size, layers, GROUPS, dtype=torch.int64)
        self.averages = [torch.zeros_like(self.current) for _ in SHIFTS]

    def update(self, rates):
        if rates.shape != self.current.shape or rates.dtype != torch.int64:
            raise ValueError("expected Q20 int64 rates for each row/layer/group")
        self.current = rates
        for avg, shift in zip(self.averages, SHIFTS):
            avg += (rates - avg) >> shift

    def features(self):
        """Return full (instant + 3 EMAs + fast-slow) and instant-only vectors."""
        channels = [self.current, *self.averages,
                    self.averages[0] - self.averages[-1]]
        full = torch.stack(channels, dim=2).flatten(1)
        return full.double() / SCALE, self.current.flatten(1).double() / SCALE


@torch.no_grad()
def prompt_features(model, prompts, batch_size=256):
    """Capture GELU outputs feeding each block's fc2, on prompt + '=' only.

    Bucket by length to avoid padding and use one causal forward per group.
    Every row is an independent example, reset before accumulating its tokens.
    Hooks cannot affect activations and are removed even if extraction fails.
    """
    if not prompts or batch_size < 1:
        raise ValueError("need prompts and a positive batch size")
    layers = len(model.blocks)
    full = torch.empty(len(prompts), layers * GROUPS * 5, dtype=torch.float64)
    instant = torch.empty(len(prompts), layers * GROUPS, dtype=torch.float64)
    buckets = {}
    for i, p in enumerate(prompts):
        buckets.setdefault(len(p), []).append(i)
    captured = {}
    handles = []
    previous_mode = model.training

    def capture(layer):
        def hook(_module, args):
            # fc2 consumes the actual post-GELU activations in the base model.
            captured[layer] = group_rates(args[0])
        return hook

    try:
        model.eval()
        for layer, block in enumerate(model.blocks):
            handles.append(block.fc2.register_forward_pre_hook(capture(layer)))
        for indices in buckets.values():
            for start in range(0, len(indices), batch_size):
                ids = indices[start:start + batch_size]
                tokens = torch.tensor([lab.enc(prompts[i] + "=") for i in ids])
                captured.clear()
                model(tokens)
                rates = torch.stack([captured[i] for i in range(layers)], dim=2)
                summary = ChannelSummary()
                summary.reset(len(ids), layers)
                for token in rates.unbind(dim=1):
                    summary.update(token)
                full[ids], instant[ids] = summary.features()
    finally:
        for handle in handles:
            handle.remove()
        model.train(previous_mode)
    return full.numpy(), instant.numpy()


@dataclass
class Records:
    prompts: np.ndarray
    answers: np.ndarray
    task: np.ndarray
    wrong: np.ndarray
    full: np.ndarray
    instant: np.ndarray


def extract(model, held):
    """Record one feature/label row per held example, preserving exam order."""
    prompts, answers, task, wrong = [], [], [], []
    for label, name in enumerate(lab.TASKS):
        examples = held[name]
        prompts.extend(p for p, _ in examples)
        answers.extend(a for _, a in examples)
        task.extend([label] * len(examples))
    # All features are captured before any answer generation or label use.
    full, instant = prompt_features(model, prompts)
    previous_mode = model.training
    try:
        for name in lab.TASKS:
            wrong.extend(not ok for ok in lab._mix_exact_match_flags(model, held[name]))
    finally:
        model.train(previous_mode)
    return Records(np.array(prompts), np.array(answers), np.array(task),
                   np.array(wrong, dtype=np.int64), full, instant)


def split_records(task, wrong, seed=SPLIT_SEED):
    """Seeded ~70/30 split, stratified jointly by task and wrong/right.

    Singletons stay in train. The same split is used by both probes/variants.
    """
    rng = np.random.default_rng(seed)
    train, test = [], []
    for t in np.unique(task):
        for w in (0, 1):
            ids = rng.permutation(np.flatnonzero((task == t) & (wrong == w)))
            n_test = min(len(ids) - 1, max(1, round(.3 * len(ids)))) if len(ids) > 1 else 0
            test.extend(ids[:n_test])
            train.extend(ids[n_test:])
    return rng.permutation(train), rng.permutation(test)


def fit_linear_probe(x, y, train, classes):
    """L2 logistic/softmax regression, fitted exclusively on train rows.

    Training-only standardization, fixed regularization and deterministic
    full-batch L-BFGS. An unregularized bias models the class priors.
    """
    xtr = torch.from_numpy(x[train]).double()
    mean = xtr.mean(0)
    std = xtr.std(0, unbiased=False)
    std = torch.where(std > 1e-12, std, 1.)
    xtr = (xtr - mean) / std
    ytr = torch.from_numpy(y[train]).long()
    weight = torch.zeros(x.shape[1], classes, dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(classes, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=150,
                                  line_search_fn="strong_wolfe")

    calls = 0
    def closure():
        nonlocal calls
        calls += 1
        optimizer.zero_grad()
        loss = F.cross_entropy(xtr @ weight + bias, ytr) + .0005 * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    @torch.no_grad()
    def probabilities(features):
        xte = (torch.from_numpy(features).double() - mean) / std
        return (xte @ weight + bias).softmax(-1).numpy()

    probabilities.frozen_state = dict(mean=mean.detach(), std=std.detach(), weight=weight.detach(), bias=bias.detach(), closure_calls=calls, n=len(train))
    return probabilities


def linear_probabilities(x, y, train, test, classes):
    """Fit the Stage A probe and return probabilities for the requested rows."""
    return fit_linear_probe(x, y, train, classes)(x[test])


def macro_f1(y, pred, classes):
    scores = []
    for c in range(classes):
        true, guessed = y == c, pred == c
        denom = true.sum() + guessed.sum()
        scores.append(2 * (true & guessed).sum() / denom if denom else 0.)
    return float(np.mean(scores))


def auroc(y, scores):
    """Mann-Whitney AUROC, including half-credit for tied scores."""
    positive = int(y.sum())
    negative = len(y) - positive
    if not positive or not negative:
        return None  # mathematically undefined
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = np.cumsum(counts) - (counts - 1) / 2
    return float((ranks[inverse][y == 1].sum() - positive * (positive + 1) / 2)
                 / (positive * negative))


def fit_probes(records, train, test):
    if not len(test):
        raise ValueError("empty probe test split")
    task, wrong = records.task, records.wrong
    classes = len(lab.TASKS)
    majority = np.bincount(task[train], minlength=classes).argmax()
    result = {
        "majority_task": lab.TASKS[majority],
        "majority_macro_f1": macro_f1(task[test], np.full(len(test), majority), classes),
        "train_n": len(train), "test_n": len(test),
        "train_wrong": int(wrong[train].sum()), "test_wrong": int(wrong[test].sum()),
    }
    for name, features in (("full", records.full), ("instant", records.instant)):
        pred = linear_probabilities(features, task, train, test, classes).argmax(1)
        error_auc = None
        if len(np.unique(wrong[train])) == 2 and len(np.unique(wrong[test])) == 2:
            scores = linear_probabilities(features, wrong, train, test, 2)[:, 1]
            error_auc = auroc(wrong[test], scores)
        result[name] = {"task_macro_f1": macro_f1(task[test], pred, classes),
                        "wrong_auroc": error_auc}
    return result


def run(steps=3000, output=None):
    """Train exactly one calibrated mix cell, then measure its frozen copy."""
    with tempfile.TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "final.pt"
        bench = lab.run_cell("mix5", "bin-muonbivote", steps, dim=64, bs=256,
                             gamma=.98, tau=64, margin_gate=False,
                             raw_grad_gate=False, seed=101, held_seed=777000,
                             mix_mul_21=True, checkpoint_path=checkpoint,
                             checkpoint_step=steps, state_digest=True)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        with torch.random.fork_rng(devices=[]):
            model = lab.Tiny(d=state["config"]["dim"])
        model.load_state_dict(state["model"])
        model.requires_grad_(False).eval()
    held = lab.mix_held_set(seed=777000, mul_21=True)
    records = extract(model, held)
    for label, name in enumerate(lab.TASKS):
        # The frozen checkpoint must produce the same labels as the bench.
        if sum(records.wrong[records.task == label] == 0) / len(held[name]) != bench["per_task_em"][name]:
            raise RuntimeError(f"frozen model exact-match mismatch for {name}")
    train, test = split_records(records.task, records.wrong)
    report = fit_probes(records, train, test)
    report.update(steps=steps, state_digest=bench["state_digest"],
                  per_task_n={name: len(held[name]) for name in lab.TASKS},
                  per_task_em=bench["per_task_em"])
    if output is not None:
        np.savez_compressed(output, **vars(records), train=train, test=test,
                            report=json.dumps(report), task_names=lab.TASKS)
    print("READABILITY " + json.dumps(report, sort_keys=True), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3000,
                        help="training schedule horizon; use 200 for smoke only")
    parser.add_argument("--output", type=Path, help="optional NPZ of records and split")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(1)
    run(args.steps, args.output)


if __name__ == "__main__":
    main()
