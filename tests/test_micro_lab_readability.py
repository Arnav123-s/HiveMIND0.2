"""Readability measurement-only contracts; no deciding experiment."""
from collections import Counter
import random

import numpy as np
import pytest
import torch

from training.experiments import micro_lab as lab
from training.experiments import micro_lab_readability as probe


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_uncalibrated_mix_parent_digest():
    # Measured on untouched 2e5a785, Torch 2.15.0+cpu, one thread.
    result = lab.run_cell("mix5", "bin-muonbivote", 8, dim=16, seed=101,
                          held_n=8, eval_every=4, state_digest=True)
    assert result["state_digest"] == (
        "f0df9177154d644c31f3b29b63e0dbb2f198cfcb3292e1de4d992583ad20af47"
    )


def test_calibrated_mixed_batch_sample():
    rng = random.Random(101)
    inverse = {ord(v): k for k, v in lab.MIX_MARKERS.items()}
    pairs = []
    for _ in range(10):
        x, y = lab.make_batch("mix5", rng, 256, mix_mul_21=True)
        assert Counter(inverse[int(v)] for v in x[:, 0]) == lab.MIX_COUNTS
        for row, target in zip(x.tolist(), y.tolist()):
            if inverse[row[0]] == "mul":
                eq = row.index(ord("="))
                a, b = map(int, bytes(row[1:eq]).decode().split("|"))
                pairs.append((a, b))
                answer = bytes(t for t in target if t != -100 and t != lab.NL)
                assert answer.decode() == str(a * b)
    assert len(pairs) == 770
    assert all(0 <= a <= 99 and 0 <= b <= 9 for a, b in pairs)
    assert any(a >= 10 for a, b in pairs)
    assert any(a < 10 for a, b in pairs)
    assert set(b for a, b in pairs) == set(range(10))


def test_calibrated_held_and_marker_support():
    held = lab.mix_held_set(seed=777000, mul_21=True)
    assert held == lab.mix_held_set(seed=777000, mul_21=True)
    assert set(held["mul"]) == {
        (lab.MIX_MARKERS["mul"] + f"{a}|{b}", str(a * b))
        for a in range(100) for b in range(10)
    }
    assert len(held["mul"]) == 1000
    for task in lab.TASKS:
        if task != "mul":
            assert held[task] == [(lab.mix_prompt(task, p), a)
                                  for p, a in lab.held_set(task, 2048, seed=777000)]
    pairs = lab.marker_probe_pairs(mul_21=True)
    assert len(pairs) == 955
    assert set(pairs) == {(a, b) for a in range(100) for b in range(10) if b <= a}


def test_group_rates_normalization():
    # 8 groups with 2 channels each, positive fraction pattern 1, .5, 0, ...
    acts = torch.tensor([[1., 2., 1., -1., 0., -2.] + [-1.] * 10,
                         [0.] * 16, [1.] * 16])
    rates = probe.group_rates(acts).double() / probe.SCALE
    assert torch.allclose(rates.sum(-1), torch.tensor([8., 0., 8.], dtype=torch.double),
                          atol=8 / probe.SCALE, rtol=0)
    assert rates[0, 0] == pytest.approx(16 / 3, abs=1 / probe.SCALE)
    assert rates[0, 1] == pytest.approx(8 / 3, abs=1 / probe.SCALE)
    assert torch.count_nonzero(rates[0, 2:]) == 0
    assert torch.equal(rates[2], torch.ones(8, dtype=torch.double))
    with pytest.raises(ValueError):
        probe.group_rates(torch.zeros(7))


def test_shift_add_and_hard_reset():
    state = probe.ChannelSummary()
    state.reset(2, 3)
    rates = torch.ones(2, 3, 8, dtype=torch.int64) * probe.SCALE
    rates[1] = 0
    state.update(rates)
    for avg, shift in zip(state.averages, probe.SHIFTS):
        assert torch.equal(avg, rates >> shift)
    state.update(rates)
    for avg, shift in zip(state.averages, probe.SHIFTS):
        first = rates >> shift
        assert torch.equal(avg, first + ((rates - first) >> shift))
    full, instant = state.features()
    assert full.shape == (2, 120)
    assert instant.shape == (2, 24)
    assert torch.equal(full.reshape(2, 3, 5, 8)[:, :, -1],
                       (state.averages[0] - state.averages[-1]) / probe.SCALE)
    state.reset(1, 3)
    assert all(torch.count_nonzero(f) == 0 for f in state.features())
    state.update(rates[:1])
    fresh = probe.ChannelSummary()
    fresh.reset(1, 3)
    fresh.update(rates[:1])
    assert all(torch.equal(a, b) for a, b in zip(state.features(), fresh.features()))


def test_prompt_extraction_isolated_no_hooks_or_weight_changes():
    torch.manual_seed(101)
    model = lab.Tiny(d=16)
    model.requires_grad_(False).eval()
    original = {k: v.clone() for k, v in model.state_dict().items()}
    inputs = ["\x0312|9", "\x0312|9", "\x01" + "2|3"]
    tokens = torch.tensor([lab.enc(inputs[0] + "=")])
    expected = model(tokens)
    together = probe.prompt_features(model, inputs)
    separate = probe.prompt_features(model, [inputs[0]], batch_size=1)
    assert all(np.array_equal(a[:1], b) for a, b in zip(together, separate))
    assert all(np.array_equal(a[0], a[1]) for a in together)
    assert all(not block.fc2._forward_pre_hooks for block in model.blocks)
    assert model.training is False
    assert torch.equal(model(tokens), expected)
    assert all(torch.equal(v, original[k]) for k, v in model.state_dict().items())


def test_preanswer_features_match_manual_post_gelu_and_label_independent():
    torch.manual_seed(19)
    model = lab.Tiny(d=8)
    p = lab.MIX_MARKERS["add"] + "5|6"
    captured = []
    hook = model.blocks[0].fc2.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach().clone()))
    model(torch.tensor([lab.enc(p + "=")]))
    hook.remove()
    full, inst = probe.prompt_features(model, [p])
    np.testing.assert_array_equal(inst[0, :8],
                                  probe.group_rates(captured[0][0, -1]).numpy() / probe.SCALE)
    assert np.isfinite(full).all()
    held = {t: [(lab.mix_prompt(t, p), a)] for t, (p, a) in
            zip(lab.TASKS, [lab.gen_example(t, random.Random(20)) for t in lab.TASKS])}
    changed = {t: [(p, "not the same answer")] for t, [(p, a)] in held.items()}
    first, second = probe.extract(model, held), probe.extract(model, changed)
    np.testing.assert_array_equal(first.full, second.full)
    np.testing.assert_array_equal(first.instant, second.instant)
    np.testing.assert_array_equal(first.wrong, np.array([
        not lab._mix_exact_match_flags(model, held[t])[0] for t in lab.TASKS]))


def test_split_and_metrics():
    tasks = np.repeat(np.arange(5), 20)
    wrong = np.tile([0, 1], 50)
    train, test = probe.split_records(tasks, wrong)
    assert len(train) == 70 and len(test) == 30
    assert set(train).isdisjoint(test)
    assert set(train) | set(test) == set(range(100))
    assert all(np.array_equal(a, b) for a, b in
               zip((train, test), probe.split_records(tasks, wrong)))
    assert probe.macro_f1(tasks, tasks, 5) == 1.
    assert probe.macro_f1(tasks, np.zeros(100), 5) == pytest.approx(1 / 15)
    assert probe.auroc(np.array([0, 1, 0, 1]), [0., 1., 0., 1.]) == 1.
    assert probe.auroc(np.array([0, 1, 0, 1]), [.5] * 4) == .5
    assert probe.auroc(np.ones(4), [0.] * 4) is None
    features = np.column_stack((np.eye(5)[tasks], wrong))
    records = probe.Records(np.arange(100), np.arange(100), tasks, wrong,
                            features, features)
    scores = probe.fit_probes(records, train, test)
    assert scores["full"] == scores["instant"] == {"task_macro_f1": 1., "wrong_auroc": 1.}
