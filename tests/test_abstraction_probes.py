import random
from collections import Counter

import torch

from training.experiments import abstraction_probes as p
from training.experiments.micro_lab import BiVote


def test_alu_splits_partition_rule_keys_and_tagged_inputs():
    splits = p.alu_splits()
    assert splits == p.alu_splits()
    assert {name: len(rows) for name, rows in splits.items()} == p.ALU_SIZES
    rows = [row for name, split in splits.items() if name != "triv" for row in split]
    assert len({row[:3] for row in rows}) == 4 * 32 * 32
    assert {row[0] for row in rows} == set(range(4))
    for name in ("rule", "val", "test"):
        assert all(label == p.alu(op, a, b) for op, a, b, _, label in splits[name])
    assert all(label != p.alu(op, a, b) for op, a, b, _, label in splits["exc"])
    all_rows = sum(splits.values(), [])
    assert len({row[3] for row in all_rows}) == len(all_rows)
    x, y = p.alu_tensors(all_rows)
    assert x.shape == (4608, 29) and y.shape == (4608, 6)
    assert set(x.unique().tolist()) == set(y.unique().tolist()) == {0, 1}
    assert p.alu(1, 0, 1) == 63
    assert p.alu(0, 31, 31) == 62
    assert p.alu(2, 25, 15) == 22
    assert p.alu(3, 25, 15) == 9


def test_trivia_has_reserved_opcode_and_independent_uniform_label_stream():
    # Reconstruct labels using only seed and split sizes, without ANY
    # operands/tags/opcodes. No correlation is deliberately planted.
    for seed in (0, 123):
        rows = p.alu_splits(seed)["triv"]
        rng = random.Random(seed + 1)
        for _ in range(p.ALU_SIZES["exc"]):
            rng.randrange(1, 64)
        assert [row[-1] for row in rows] == [rng.randrange(64) for _ in rows]
        assert all(row[0] == 4 for row in rows)
        assert len({row[:3] for row in rows}) == len(rows)
        assert len({row[-1] for row in rows}) > 50


def test_bfs_labels_detour_blocked_and_no_wrap():
    empty = (False,) * 25
    assert p.bfs(empty, 0, 24) == 8
    assert p.bfs(empty, 4, 5) == 5  # no row wrapping
    assert p.bfs(empty, 5, 5) == 0
    walls = tuple(i in {1, 6, 11, 16} for i in range(25))
    assert p.bfs(walls, 0, 4) == 12
    assert p.bfs(walls, 4, 0) == 12
    assert p.bfs(walls, 0, 1) is None
    blocked = tuple(i in {1, 5} for i in range(25))
    assert p.bfs(blocked, 0, 24) is None


def test_maze_splits_balanced_and_disjoint():
    sizes = {"train": 20, "val": 10, "test": 10}
    splits = p.maze_splits(counts=sizes)
    assert splits == p.maze_splits(counts=sizes)
    keys = set()
    for name, rows in splits.items():
        assert len(rows) == sizes[name]
        assert Counter(row[-1] for row in rows) == {k: sizes[name] // 10 for k in range(5, 15)}
        for walls, start, goal, label in rows:
            assert label == p.bfs(walls, start, goal)
            key = (walls, min(start, goal), max(start, goal))
            assert key not in keys
            keys.add(key)
        x, y = p.maze_tensors(rows)
        assert x.dtype == torch.bool and x.shape == (sizes[name], 75)
        assert y.min() >= 5 and y.max() <= 14


def test_integer_ticks_match_route_a_and_have_boolean_states():
    x = torch.tensor([[True, True], [False, True], [False, False]])
    weights = torch.tensor([[True, False, False, True], [False, True, True, False]])
    alpha, beta = torch.tensor([2., 3.]), torch.tensor([-1., -.5])
    cutoffs = p.integer_cutoffs(alpha, beta, 4)
    states = p.binary_ticks(x, weights, cutoffs, 32)
    assert states.shape == (32, 3, 2) and states.dtype == torch.bool
    effective = alpha[:, None] * weights.float() + beta[:, None]
    h = torch.zeros_like(x)
    for tick in states:
        h = (torch.cat((x, h), dim=1).float() @ effective.T) > 0
        assert torch.equal(tick, h)


def test_twins_weight_counts_and_deep_supervision():
    assert sum(q.weight.numel() for q in p.ALUMLP().qlinears()) == 43584
    torch.manual_seed(0)
    model = p.MazeBlock()
    assert sum(q.weight.numel() for q in model.qlinears()) == 44370
    trainer = BiVote(model, total_steps=2)
    x = torch.randint(0, 2, (3, 75), dtype=torch.bool)
    trainer.begin()
    logits = model(x, 8, trainer)
    assert logits.shape == (8, 3, 16)
    target = torch.tensor([5, 8, 14]).repeat(8)
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), target).backward()
    assert all(q.weight.grad is not None and q.weight.grad.abs().sum() > 0
               for q in model.qlinears())
    trainer.finish(model, done=.5)
    assert model(x, 32, trainer).shape == (32, 3, 16)
    assert model(x, 1).shape == (1, 3, 16)


def test_no_float_operations_in_recurrent_forward():
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    class NoFloat(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            for value in tree_flatten((args, kwargs))[0]:
                if isinstance(value, torch.Tensor):
                    assert not value.is_floating_point(), func
            result = func(*args, **kwargs)
            for value in tree_flatten(result)[0]:
                if isinstance(value, torch.Tensor):
                    assert not value.is_floating_point(), func
            return result

    x = torch.randint(0, 2, (7, 75), dtype=torch.bool)
    w = torch.randint(0, 2, (170, 245), dtype=torch.bool)
    cutoffs = p.integer_cutoffs(torch.ones(170), -torch.ones(170) / 2, 245)
    with NoFloat():
        states = p.binary_ticks(x, w, cutoffs, 32)
    assert states.dtype == torch.bool


def test_kill_predicates_include_exact_boundaries():
    scores = {"bin": {"R": 666 / 1024, "M_exc": 17 / 512},
              "flt": {"M_exc": 20 / 512}}
    assert p.kill_a(scores)  # equality at 0.85 kills
    scores["bin"]["M_exc"] = 16 / 512
    assert not p.kill_a(scores)
    scores["bin"]["R"] = 665 / 1024
    assert p.kill_a(scores)

    scores = {"bin": {1: .17, 16: .27, 32: .22}, "flt": {1: .20}}
    assert p.kill_b(scores)  # equality at float + .02 kills
    scores["bin"][32] = .222
    assert not p.kill_b(scores)  # equality at +.10 gain does not kill
    scores["bin"][16] = .268
    assert p.kill_b(scores)
