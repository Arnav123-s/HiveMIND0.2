"""Frozen specialist experiment contracts (small fixtures, no efficacy claims)."""
import json
import random

import numpy as np
import pytest
import torch

from training.experiments import micro_lab as lab
from training.experiments import micro_lab_crosstest as cross
from training.experiments import micro_lab_readability as stage_a


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("task", lab.TASKS)
def test_specialist_batch_matches_mix_protocol(task):
    x, y = cross.specialist_batch(task, random.Random(101), 32)
    rng = random.Random(101)
    for tokens, targets in zip(x.tolist(), y.tolist()):
        p, a = (lab.mix_mul_example(rng) if task == "mul" else lab.gen_example(task, rng))
        p = lab.mix_prompt(task, p)
        full = lab.enc(p + "=" + a) + [lab.NL]
        assert tokens[:len(full)-1] == full[:-1]
        assert targets == [-100] * len(p) + lab.enc(a) + [lab.NL] + (
            [-100] * (len(tokens) - len(full) + 1))


@pytest.mark.parametrize("scores,correct,expected", [
    (np.arange(10) / 10, [True] * 10, .8),
    ([.9, .9] + [.1] * 8, [True] * 10, .9),
    ([.2, .9], [True, False], .2),
    ([.5, .9], [False, False], 1.),
])
def test_locked_threshold_never_exceeds_cap(scores, correct, expected):
    threshold = cross.lock_threshold(scores, correct)
    assert threshold == expected
    n = sum(correct)
    assert ((np.asarray(scores) > threshold) & correct).sum() <= n // 10


def test_stage_a_reusable_probe_matches_existing_wrapper():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(40, 6))
    y = (x[:, 2] > 0).astype(int)
    train, test = np.arange(30), np.arange(30, 40)
    predict = stage_a.fit_linear_probe(x, y, train, 2)
    first = predict(x[test])
    np.testing.assert_array_equal(first, stage_a.linear_probabilities(x, y, train, test, 2))
    predict(x[:2] * 5)
    np.testing.assert_array_equal(first, predict(x[test]))


def test_replay_rescues_spoils_and_wasted_escalations():
    records = {cell: {task: {"correct": [True, False, False, True],
                             "flagged": [True, True, False, False]}
                      for task in cross.TASKS} for cell in cross.TASKS}
    # Every wrong cell makes both a rescuable mistake and a spoil, and two
    # unflagged answers that must not affect the replay.
    for task in cross.TASKS:
        for cell in cross.TASKS:
            if cell != task:
                records[cell][task] = {"correct": [False, True, False, True],
                                       "flagged": [True, True, False, False]}
    r = cross.replay(records)
    assert r["misrouted_prompts"] == 80
    assert r["escalations"] == r["extra_cell_evaluations"] == 40
    assert r["rescues"] == r["spoils"] == 20
    assert r["net_rescues"] == r["net_rescues_per_prompt"] == 0
    assert r["net_rescues_per_extra_cell_evaluation"] == 0
    assert r["wasted_escalation_rate"] == .5
    assert r["false_flag_rate_on_correct_answers"] == .5
    records["sub"]["add"]["flagged"][1] = False
    r = cross.replay(records)
    assert r["net_rescues"] == 1
    assert r["net_rescues_per_prompt"] == 1 / 80
    assert r["net_rescues_per_extra_cell_evaluation"] == 1 / 39
    for cells in records.values():
        for pair in cells.values():
            pair["flagged"] = [False] * 4
    assert cross.replay(records)["net_rescues_per_extra_cell_evaluation"] is None


def test_frozen_specialist_observation_and_calibration():
    model = cross.train_specialist("mul", 1)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    assert not model.training and all(not p.requires_grad for p in model.parameters())
    examples = [(lab.mix_prompt("mul", f"{i}*2"), str(i * 2)) for i in range(10)]
    features, correct = cross.observe(model, examples)
    predict, threshold, calibration = cross.calibrate(model, examples)
    assert features.shape == (10, 120)
    assert predict(features).shape == (10, 2)
    assert calibration["correct"] == int(correct.sum())
    assert calibration["false_flag_rate"] is None or calibration["false_flag_rate"] <= .1
    assert 0 <= threshold <= 1
    assert not model.training
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert all(not block.fc2._forward_pre_hooks for block in model.blocks)


def test_run_locks_before_test_and_preserves_record_alignment(monkeypatch, tmp_path):
    trained, locked = [], []
    def train(task, steps):
        trained.append(task)
        assert steps == 200
        return task

    def examples(seed, mul_21):
        assert mul_21
        if seed == cross.TEST_SEED:
            assert locked == list(cross.TASKS)
        else:
            assert seed == cross.CALIBRATION_SEED
        return {task: [(lab.mix_prompt(task, "x"), "y"), (lab.mix_prompt(task, "z"), "w")]
                for task in cross.TASKS}

    def calibrate(model, rows):
        assert trained == list(cross.TASKS)
        assert rows[0][0].startswith(lab.MIX_MARKERS[model])
        locked.append(model)
        return lambda features: np.column_stack([1 - features[:, 0], features[:, 0]]), .5, {}

    def observe(model, rows):
        assert locked == list(cross.TASKS)
        return np.array([[.9], [.1]]), np.array(
            [rows[0][0].startswith(lab.MIX_MARKERS[model]), False])

    monkeypatch.setattr(cross, "train_specialist", train)
    monkeypatch.setattr(lab, "mix_held_set", examples)
    monkeypatch.setattr(cross, "calibrate", calibrate)
    monkeypatch.setattr(cross, "observe", observe)
    output = tmp_path / "result.json"
    report = cross.run(200, output)
    assert json.loads(output.read_text()) == report
    assert report["locked_thresholds"] == dict.fromkeys(cross.TASKS, .5)
    for variant in ("ordinary", "marker_stripped"):
        result = report["variants"][variant]
        assert np.shape(result["correctness_matrix"]) == (5, 5)
        assert result["flag_rate_matrix"] == [[.5] * 5] * 5
        for cell in cross.TASKS:
            for task in cross.TASKS:
                assert result["records"][cell][task] == {
                    "correct": [variant == "ordinary" and cell == task, False],
                    "flagged": [True, False]}
                assert result["prompts"][task][0]["prompt"] == (
                    lab.MIX_MARKERS[task] + "x" if variant == "ordinary" else "x")
