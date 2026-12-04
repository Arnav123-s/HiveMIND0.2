"""Isolated BEP addition experiment; no integration with micro_lab.

All layers are bias-free, initialized uniformly in {-1, 0, 1}. A step is
256 online samples: compute all signals using the pre-update weights of
each sample, then update, clipping after each sample. A hidden target is
its current activation XOR its gated error. A correct zero-margin output
triggers the error calculation but is not itself wrong under the XOR rule.
With integer logits, the default tau=0.5 admits only exactly zero logits.
Each eligible incoming synapse gets an independent Bernoulli(nu) trial.
Output neurons are not grouped; all erroneous output neurons qualify.
Ties within a group go to its first neuron in partition order.
"""
import argparse
import json

import numpy as np

WIDTH = 64
BATCH_SIZE = 256
EXAM_SEED = 9000
BUCKETS = ("0", "1-2", "3-4", ">=5")


def bits(values, width):
    """MSB-first binary representation."""
    return ((np.asarray(values)[..., None] >> np.arange(width - 1, -1, -1))
            & 1).astype(np.int16)


def examples(pairs, n):
    return (np.concatenate((bits(pairs[:, 0], n), bits(pairs[:, 1], n)), axis=1),
            bits(pairs.sum(axis=1), n + 1))


def exam_pairs(n):
    if n in (2, 4):
        return np.indices((2**n, 2**n)).reshape(2, -1).T
    # Fixed, distinct ordered pairs, independent of the training seed.
    ids = np.random.default_rng(EXAM_SEED).choice(2**(2*n), 4096, replace=False)
    return np.column_stack((ids // 2**n, ids % 2**n))


def carry_lengths(pairs, n):
    """Longest consecutive run of carry-outs, including the generating bit."""
    carry = np.zeros(len(pairs), dtype=np.int64)
    length = np.zeros_like(carry)
    longest = np.zeros_like(carry)
    for i in range(n):
        carry = (((pairs[:, 0] >> i) & 1) +
                 ((pairs[:, 1] >> i) & 1) + carry) >= 2
        length = np.where(carry, length + 1, 0)
        longest = np.maximum(longest, length)
    return longest


def metrics(prediction, desired, lengths):
    correct = prediction == desired
    exact = correct.all(axis=1)
    masks = (lengths == 0, (lengths >= 1) & (lengths <= 2),
             (lengths >= 3) & (lengths <= 4), lengths >= 5)
    return {
        "exact_match": float(exact.mean()),
        "per_bit_accuracy": correct.mean(axis=0).tolist(),
        "carry_chain_exact_match": {
            key: {"count": int(mask.sum()),
                  "exact_match": float(exact[mask].mean()) if mask.any() else None}
            for key, mask in zip(BUCKETS, masks)
        },
        "exam_size": len(desired),
    }


def backward_gate(h_next, error, z, gate_tau):
    """H_next.T @ error > 0, AND strict unsaturated margin."""
    return ((h_next.T @ error.astype(np.int16)) > 0) & (np.abs(z) < gate_tau)


def partition(rng, width, group_size):
    """Fixed random groups, with the final group possibly smaller."""
    order = rng.permutation(width)
    return tuple(order[i:i + group_size] for i in range(0, width, group_size))


def select_group_errors(error, z, groups):
    """Return at most one erroneous neuron per group."""
    selected = []
    for group in groups:
        wrong = group[error[group]]
        if wrong.size:
            selected.append(wrong[np.argmin(np.abs(z[wrong]))])
    return np.asarray(selected, dtype=np.intp)


def update_weights(h, previous, desired, selected, nu, rng):
    """One unit stochastic movement per active incoming synapse."""
    if not len(selected):
        return
    direction = 2 * desired[selected].astype(np.int16) - 1
    mask = rng.random((len(selected), len(previous))) < nu
    delta = direction[:, None] * previous[None, :] * mask
    h[selected] = np.clip(h[selected].astype(np.int16) + delta, -7, 7)


class BEP:
    def __init__(self, n, rng, nu=0.25, gate_tau=0.5, group_size=7):
        if not 0 <= nu <= 1 or not np.isfinite(gate_tau) or gate_tau < 0 or group_size < 1:
            raise ValueError("require 0 <= nu <= 1, finite gate_tau >= 0, group_size >= 1")
        self.rng, self.nu, self.gate_tau = rng, nu, gate_tau
        self.group_size = group_size
        dims = (2*n, WIDTH, WIDTH, WIDTH, n+1)
        self.weights = [rng.integers(-1, 2, size=(out, inp), dtype=np.int8)
                        for inp, out in zip(dims, dims[1:])]
        self.reshuffle()

    def reshuffle(self):
        self.groups = [partition(self.rng, WIDTH, self.group_size) for _ in range(3)]

    def forward(self, x):
        activations, logits = [x.astype(np.int16)], []
        for h in self.weights:
            # int16 accumulation prevents int8 wraparound (max |z|=448).
            z = activations[-1] @ h.T
            logits.append(z)
            activations.append((z > 0).astype(np.int16))
        return activations, logits

    def train_sample(self, x, desired):
        a, z = self.forward(x)
        error = (desired != a[-1])
        if not (error.any() or (np.abs(z[-1]) < 1).any()):
            return
        errors = [None] * 3 + [error]
        for i in range(2, -1, -1):
            errors[i] = backward_gate(self.weights[i+1], errors[i+1], z[i], self.gate_tau)
        # All desired activations and gates refer to the same forward pass.
        for i, h in enumerate(self.weights):
            target = desired if i == 3 else np.logical_xor(a[i+1], errors[i])
            selected = (np.flatnonzero(errors[i]) if i == 3 else
                        select_group_errors(errors[i], z[i], self.groups[i]))
            update_weights(h, a[i], target, selected, self.nu, self.rng)


def run(n, steps=None, seed=0, nu=0.25, gate_tau=0.5, group_size=7):
    """Run a single rung/main; return a JSON-ready dict (accuracies in [0,1])."""
    if n not in (2, 4, 8):
        raise ValueError("n must be 2, 4 or 8")
    if steps is None:
        steps = {2: 200, 4: 1000, 8: 2000}[n]
    if steps < 0:
        raise ValueError("steps must be nonnegative")
    # Independent streams keep training pairs fixed across hyperparameters.
    model_seed, data_seed = np.random.SeedSequence(seed).spawn(2)
    model = BEP(n, np.random.default_rng(model_seed), nu, gate_tau, group_size)
    data_rng = np.random.default_rng(data_seed)
    pairs = exam_pairs(n)
    exam_x, exam_y = examples(pairs, n)
    lengths = carry_lengths(pairs, n)

    def evaluate():
        return metrics(model.forward(exam_x)[0][-1], exam_y, lengths)

    history = []
    first_hit = None
    at_500 = None
    result = evaluate()
    completed = 0
    for step in range(steps + 1):
        if step:
            if step > 1 and (step - 1) % 100 == 0:
                model.reshuffle()
            x, y = examples(data_rng.integers(0, 2**n, (BATCH_SIZE, 2)), n)
            for sample, target in zip(x, y):
                model.train_sample(sample, target)
            completed = step
        if n != 8 or step % 200 == 0 or step == steps:
            result = evaluate()
            score = result["exact_match"]
            if n == 8 and step % 200 == 0:
                history.append({"step": step, "exact_match": score})
            if n == 2 and score == 1.0:
                first_hit = step
                break
            if n == 4:
                if score > 0.99 and first_hit is None:
                    first_hit = step
                if step == 500:
                    at_500 = score
                if first_hit is not None and step >= 500:
                    break
    result.update(n=n, seed=seed, steps=completed, max_steps=steps,
                  nu=nu, gate_tau=gate_tau, group_size=group_size,
                  batch_size=BATCH_SIZE, exam_seed=EXAM_SEED)
    if n == 2:
        result["steps_to_100_percent"] = first_hit
    elif n == 4:
        result.update(steps_to_exceed_99_percent=first_hit, exact_match_at_500=at_500)
    else:
        result["exact_match_history"] = history
    return result


def run_experiment(mode="ladder", steps=None, seed=0, **kwargs):
    """Single entry point: ladder, individual rung, or main."""
    if mode == "ladder":
        return {"2_bit": run(2, steps, seed, **kwargs),
                "4_bit": run(4, steps, seed, **kwargs)}
    if mode not in ("2", "4", "main"):
        raise ValueError("mode must be ladder, 2, 4 or main")
    return run({"2": 2, "4": 4, "main": 8}[mode], steps, seed, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("ladder", "2", "4", "main"))
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nu", type=float, default=0.25)
    parser.add_argument("--gate-tau", type=float, default=0.5)
    parser.add_argument("--group-size", type=int, default=7)
    args = parser.parse_args()
    print(json.dumps(run_experiment(**vars(args)), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
