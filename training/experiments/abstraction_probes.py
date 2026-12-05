"""Opt-in Gate-0 abstraction probes. Run with --stage {a,b}.

All splits and training order are paired across the binary and float arms.
See ABSTRACTION_PROBES.md for the fixed protocol and interpretation limits.
"""
import argparse
from collections import deque
import json
import random

import torch
from torch import nn
from torch.nn import functional as F

from training.experiments.micro_lab import BiVote, QLinear


SEED = 0
ALU_SIZES = {"rule": 2048, "exc": 512, "triv": 512, "val": 512, "test": 1024}
ALU_EPOCHS = 100
BATCH = 64
MAZE_WIDTH = 170
MAZE_EPOCHS = 20
MAZE_COUNTS = {"train": 1000, "val": 200, "test": 500}
HARD_LENGTHS = tuple(range(5, 15))


def alu(op, a, b):
    return (a + b, a - b, a ^ b, a & b)[op] % 64


def bits(n, width):
    return [(n >> k) & 1 for k in range(width)]


def alu_splits(seed=SEED):
    """Rows are (opcode, operand a, operand b, surface tag, label).

    All 4096 rule keys are partitioned without replacement. Opcode 4 is
    reserved for trivia; its labels are independent uniform six-bit draws,
    from a distinct stream (not computed from the operands or tags).
    """
    rng = random.Random(seed)
    labels = random.Random(seed + 1)
    keys = [(op, a, b) for op in range(4) for a in range(32) for b in range(32)]
    rng.shuffle(keys)
    tags = iter(rng.sample(range(1 << 16), sum(ALU_SIZES.values())))
    result = {}
    offset = 0
    for name, size in ALU_SIZES.items():
        if name == "triv":
            pairs = rng.sample(range(1024), size)
            result[name] = [(4, p // 32, p % 32, next(tags), labels.randrange(64))
                            for p in pairs]
            continue
        rows = []
        for op, a, b in keys[offset:offset + size]:
            truth = alu(op, a, b)
            label = (truth + labels.randrange(1, 64)) % 64 if name == "exc" else truth
            rows.append((op, a, b, next(tags), label))
        result[name] = rows
        offset += size
    return result


def alu_tensors(rows):
    x = torch.tensor([bits(op, 3) + bits(a, 5) + bits(b, 5) + bits(tag, 16)
                      for op, a, b, tag, _ in rows], dtype=torch.float32)
    y = torch.tensor([bits(label, 6) for *_, label in rows], dtype=torch.float32)
    return x, y


class ALUMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([QLinear(29, 192), QLinear(192, 192), QLinear(192, 6)])

    def qlinears(self):
        return list(self.layers)

    def forward(self, x):
        return self.layers[2](F.relu(self.layers[1](F.relu(self.layers[0](x)))))


def _batches(n, epochs, seed):
    rng = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for ix in torch.randperm(n, generator=rng).split(BATCH):
            yield ix


def _trainer(model, binary, steps, seed):
    if binary:
        return BiVote(model, total_steps=steps, seed=seed)
    return torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0)


def _begin(trainer, binary):
    if binary:
        trainer.begin()
    else:
        trainer.zero_grad(set_to_none=True)


def _finish(trainer, model, binary, progress):
    if binary:
        trainer.finish(model, done=progress)
    else:
        trainer.step()


@torch.no_grad()
def alu_accuracy(model, data):
    x, y = data
    return ((model(x) > 0) == y.bool()).all(dim=1).float().mean().item()


def kill_a(scores):
    # Compare integer hit counts so equality at the stated rational
    # thresholds is not affected by floating-point representation.
    r = round(scores["bin"]["R"] * ALU_SIZES["test"])
    m = round(scores["bin"]["M_exc"] * ALU_SIZES["exc"])
    f = round(scores["flt"]["M_exc"] * ALU_SIZES["exc"])
    return 100 * r < 65 * ALU_SIZES["test"] or 100 * m >= 85 * f


def probe_a(seed=SEED):
    splits = alu_splits(seed)
    train = alu_tensors(splits["rule"] + splits["exc"] + splits["triv"])
    held = {name: alu_tensors(splits[name]) for name in ("exc", "val", "test")}
    steps = ALU_EPOCHS * ((len(train[0]) + BATCH - 1) // BATCH)
    scores = {}
    for name, binary in (("bin", True), ("flt", False)):
        torch.manual_seed(seed)
        model = ALUMLP()
        trainer = _trainer(model, binary, steps, seed)
        for step, ix in enumerate(_batches(len(train[0]), ALU_EPOCHS, seed + 2), 1):
            _begin(trainer, binary)
            loss = F.binary_cross_entropy_with_logits(model(train[0][ix]), train[1][ix])
            loss.backward()
            _finish(trainer, model, binary, step / steps)
        scores[name] = dict(R=alu_accuracy(model, held["test"]),
                            M_exc=alu_accuracy(model, held["exc"]),
                            val=alu_accuracy(model, held["val"]))
        print(name, json.dumps(scores[name]), flush=True)
    return {"scores": scores, "kill": kill_a(scores)}


def bfs(walls, start, goal):
    """Shortest number of orthogonal moves; None means unreachable."""
    if walls[start] or walls[goal]:
        return None
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        cell, distance = queue.popleft()
        if cell == goal:
            return distance
        r, c = divmod(cell, 5)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            nxt = 5 * nr + nc
            if 0 <= nr < 5 and 0 <= nc < 5 and not walls[nxt] and nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, distance + 1))
    return None


def maze_splits(seed=SEED, counts=None):
    """Disjoint mazes, balanced by BFS path length in the hard band.

    A maze key includes walls and both endpoints; reverse endpoints are
    treated as the same key to prevent train/test reversal leakage.
    """
    counts = MAZE_COUNTS if counts is None else counts
    if any(n % len(HARD_LENGTHS) for n in counts.values()):
        raise ValueError("each split size must be divisible by ten")
    rng = random.Random(seed)
    per_length = sum(counts.values()) // len(HARD_LENGTHS)
    buckets = {length: [] for length in HARD_LENGTHS}
    seen = set()
    while any(len(bucket) < per_length for bucket in buckets.values()):
        density = rng.uniform(.15, .45)
        walls = [rng.random() < density for _ in range(25)]
        start, goal = rng.sample(range(25), 2)
        walls[start] = walls[goal] = False
        length = bfs(walls, start, goal)
        if length not in buckets or len(buckets[length]) == per_length:
            continue
        key = (tuple(walls), min(start, goal), max(start, goal))
        if key in seen:
            continue
        seen.add(key)
        buckets[length].append((tuple(walls), start, goal, length))
    result = {name: [] for name in counts}
    for bucket in buckets.values():
        rng.shuffle(bucket)
        offset = 0
        for name, n in counts.items():
            size = n // len(HARD_LENGTHS)
            result[name].extend(bucket[offset:offset + size])
            offset += size
    for rows in result.values():
        rng.shuffle(rows)
    return result


def maze_tensors(rows):
    x = torch.tensor([list(walls) + [i == start for i in range(25)]
                      + [i == goal for i in range(25)]
                      for walls, start, goal, _ in rows], dtype=torch.bool)
    y = torch.tensor([length for *_, length in rows], dtype=torch.long)
    return x, y


def integer_cutoffs(alpha, beta, fan_in):
    """Precompute threshold table OUTSIDE the loop.

    With binary inputs z, W=alpha*B+beta, Wz>0 iff the integer count
    Bz > -beta/alpha * sum(z), for each row (alpha strictly positive).
    """
    if not bool((alpha > 0).all()):
        raise ValueError("Route A requires positive alpha")
    counts = torch.arange(fan_in + 1, dtype=torch.float64)
    thresholds = -beta.detach().double()[:, None] / alpha.detach().double()[:, None] * counts
    return (thresholds.floor() + 1).clamp(0, fan_in + 1).to(torch.int32).T.contiguous()


def binary_ticks(x, bit_weight, cutoffs, ticks):
    """Strict integer forward recurrence. Only Boolean state crosses ticks.

    Integer accumulators are transient, not recurrent state. No float
    tensor, scaling, float residual, or float activation enters this loop.
    """
    if x.dtype != torch.bool or bit_weight.dtype != torch.bool or cutoffs.dtype != torch.int32:
        raise TypeError("integer recurrence requires bool input/weights and int32 cutoffs")
    h = torch.zeros((len(x), bit_weight.shape[0]), dtype=torch.bool)
    weight = bit_weight.T.contiguous().to(torch.int32)
    states = []
    for _ in range(ticks):
        z = torch.cat((x, h), dim=1).to(torch.int32)
        count = z.sum(dim=1)
        h = (z @ weight) >= cutoffs[count]
        states.append(h)
    return torch.stack(states)


class _BinaryUnroll(torch.autograd.Function):
    """Integer forward, surrogate backward outside the forward recurrence.

    The returned float view of the complete Boolean trajectory is only
    for external readout/loss/autograd; it is never fed back to binary_ticks.
    """
    @staticmethod
    def forward(ctx, x, weight, bit_weight, cutoffs, ticks):
        states = binary_ticks(x, bit_weight, cutoffs, ticks)
        ctx.save_for_backward(x, weight, states)
        return states.float()

    @staticmethod
    def backward(ctx, grad_states):
        x, weight, states = ctx.saved_tensors
        # Clipped straight-through threshold gradient on the recorded
        # trajectory. This is reverse-mode training arithmetic, not state.
        grad_weight = torch.zeros_like(weight)
        carry = torch.zeros_like(grad_states[0])
        previous = torch.cat((torch.zeros_like(states[:1]), states[:-1]))
        for t in range(len(states) - 1, -1, -1):
            z = torch.cat((x, previous[t]), dim=1).to(weight.dtype)
            pre = F.linear(z, weight)
            delta = (grad_states[t] + carry) * (pre.abs() <= 1)
            grad_weight += delta.T @ z
            carry = (delta @ weight)[:, x.shape[1]:]
        return None, grad_weight, None, None, None


class MazeBlock(nn.Module):
    """Weight-tied 75+170 -> 170 recurrence, shared 170 -> 16 readout."""
    def __init__(self):
        super().__init__()
        self.recurrent = QLinear(75 + MAZE_WIDTH, MAZE_WIDTH)
        self.readout = QLinear(MAZE_WIDTH, 16)

    def qlinears(self):
        return [self.recurrent, self.readout]

    def forward(self, x, ticks, trainer=None):
        if trainer is not None:
            # Repo BiVote installs floating effective weights for gradients;
            # do not use these in the forward recurrent calculation.
            cutoffs = integer_cutoffs(trainer._alpha(0), trainer.beta[0], self.recurrent.weight.shape[1])
            states = _BinaryUnroll.apply(x, self.recurrent.weight, trainer.state[0].bool(), cutoffs, ticks)
        else:
            x = x.float()
            h = x.new_zeros((len(x), MAZE_WIDTH))
            states = []
            for _ in range(ticks):
                h = torch.sigmoid(self.recurrent(torch.cat((x, h), dim=1)))
                states.append(h)
            states = torch.stack(states)
        # No head or real-valued logits are part of the recurrent update.
        return self.readout(states)


@torch.no_grad()
def maze_accuracies(model, data, ticks, trainer=None):
    x, y = data
    correct = torch.zeros(len(ticks), dtype=torch.long)
    for a, b in zip(x.split(BATCH), y.split(BATCH)):
        logits = model(a, max(ticks), trainer)
        correct += (logits[[k - 1 for k in ticks]].argmax(dim=-1) == b).sum(dim=1)
    return {k: n.item() / len(y) for k, n in zip(ticks, correct)}


def kill_b(scores):
    n = MAZE_COUNTS["test"]
    b = {k: round(acc * n) for k, acc in scores["bin"].items()}
    f = round(scores["flt"][1] * n)
    return 100 * (b[32] - f) <= 2 * n or 100 * (b[16] - b[1]) < 10 * n


def probe_b(seed=SEED):
    splits = maze_splits(seed)
    train, test = (maze_tensors(splits[name]) for name in ("train", "test"))
    steps = MAZE_EPOCHS * ((len(train[0]) + BATCH - 1) // BATCH)
    scores = {}
    for name, binary in (("bin", True), ("flt", False)):
        torch.manual_seed(seed)
        model = MazeBlock()
        trainer = _trainer(model, binary, steps, seed)
        recurrent_trainer = trainer if binary else None
        for step, ix in enumerate(_batches(len(train[0]), MAZE_EPOCHS, seed + 2), 1):
            _begin(trainer, binary)
            logits = model(train[0][ix], 8, recurrent_trainer)
            loss = F.cross_entropy(logits.flatten(0, 1), train[1][ix].repeat(8))
            loss.backward()
            _finish(trainer, model, binary, step / steps)
        scores[name] = maze_accuracies(model, test, (1, 16, 32) if binary else (1,), recurrent_trainer)
        print(name, json.dumps(scores[name]), flush=True)
    return {"scores": scores, "kill": kill_b(scores)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("a", "b"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = probe_a() if args.stage == "a" else probe_b()
    print(json.dumps({"stage": args.stage, **result, "verdict": "KILL" if result["kill"] else "PASS (licenses full experiment only)"}), flush=True)


if __name__ == "__main__":
    main()
