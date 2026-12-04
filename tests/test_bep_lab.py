import json

import numpy as np

from training.experiments import bep_lab as bep


def test_seeded_runs_and_json_metrics():
    result = bep.run_experiment("2", steps=2, seed=19)
    assert result == bep.run_experiment("2", steps=2, seed=19)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["exam_size"] == 16
    assert len(result["per_bit_accuracy"]) == 3
    assert set(result["carry_chain_exact_match"]) == set(bep.BUCKETS)
    assert sum(b["count"] for b in result["carry_chain_exact_match"].values()) == 16
    assert result["carry_chain_exact_match"][">=5"]["exact_match"] is None
    assert 0 <= result["exact_match"] <= 1
    assert "steps_to_100_percent" in result


def test_gate_strict_boundary_and_positive_weighted_error():
    h = np.array([[1, 1, 1, 1, -1, 0], [0, 0, 0, 0, 0, 3]], dtype=np.int8)
    e = np.array([1, 0])
    z = np.array([0., .49, .5, -.5, 0., 0.])
    assert bep.backward_gate(h, e, z, .5).tolist() == [
        True, True, False, False, False, False
    ]


def test_sparse_update_and_clipping():
    groups = (np.array([0, 1, 2]), np.array([3, 4]), np.array([5]))
    errors = np.array([True, True, False, True, True, False])
    z = np.array([2, -1, 0, 0, 0, 0])
    chosen = bep.select_group_errors(errors, z, groups)
    assert chosen.tolist() == [1, 3]
    h = np.zeros((6, 3), np.int8)
    h[1, 0] = -7
    h[3, 0] = 7
    old = h.copy()
    bep.update_weights(h, np.array([1, 1, 0]), np.array([0, 0, 0, 1, 0, 0]),
                       chosen, 1., np.random.default_rng(0))
    assert h[1].tolist() == [-7, -1, 0]
    assert h[3].tolist() == [7, 1, 0]
    assert np.flatnonzero((h != old).any(axis=1)).tolist() == [1, 3]
    assert h.dtype == np.int8


def test_architecture_and_integer_accumulation():
    model = bep.BEP(2, np.random.default_rng(0))
    assert [h.shape for h in model.weights] == [(64, 4), (64, 64), (64, 64), (3, 64)]
    for h in model.weights:
        h.fill(7)
    a, z = model.forward(np.ones(4, dtype=np.int8))
    assert z[-1].tolist() == [448] * 3
    assert a[-1].tolist() == [1] * 3
    for groups in model.groups:
        assert sorted(np.concatenate(groups).tolist()) == list(range(64))
        assert [len(g) for g in groups] == [7] * 9 + [1]


def test_bit_order_and_carry_chain():
    pairs = np.array([[0, 0], [1, 1], [3, 1], [2, 2]])
    x, y = bep.examples(pairs, 2)
    assert x.tolist() == [[0, 0, 0, 0], [0, 1, 0, 1], [1, 1, 0, 1], [1, 0, 1, 0]]
    assert y.tolist() == [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 0, 0]]
    assert bep.carry_lengths(pairs, 2).tolist() == [0, 1, 2, 1]


def test_dispatch_without_running_other_rungs(monkeypatch):
    monkeypatch.setattr(bep, "run", lambda n, steps, seed, **kwargs: (n, steps, seed))
    assert bep.run_experiment("ladder", seed=1) == {"2_bit": (2, None, 1), "4_bit": (4, None, 1)}
    assert bep.run_experiment("main", steps=10000, seed=1) == (8, 10000, 1)
