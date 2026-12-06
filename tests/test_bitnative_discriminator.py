from copy import deepcopy
import json

import pytest

from training.bitnative_discriminator import (
    EXPECTED, FROZEN, HOLDS_BROKEN, REVERTED, classify_loss, correctness,
    observe, restore_test, select_completions, summarize, verify_freeze,
)
from training.bitnative_stage1 import Architecture, Cell, Network
from training.bitnative_stage1_harness import Task, arithmetic_task


def tiny():
    # h0=x0, h1=x1, output initially 0; toggling the corresponding output
    # slot includes that hidden bit. Targets are XOR, so OR has collateral.
    hidden = (Cell((0, 1, 2, 3), 1),) * 2
    output = (Cell((4, 5, 6, 7), 1),)
    arch = Architecture(2, (hidden, output), (output,), ('xor',))
    examples = [((0, 0), (0,)), ((0, 1), (1,)), ((1, 0), (1,)), ((1, 1), (0,))]
    task = Task('tiny', arch, [], examples)
    net = Network(arch, weights=[[1, 0, 0, 0], [0, 0, 1, 0], [0]*4, [0]*4])
    return net, task


def record(index, slot):
    return dict(example_index=index, cell=2, slot=slot, before=0, corrected=1, loss=None)


def test_known_first_losses_and_restore_at_loss_time(monkeypatch):
    net, task = tiny()
    tracked = [record(2, 0), record(1, 2)]
    net._commit(((2, 0),))
    net._commit(((2, 2),))
    assert correctness(net, task) == [True, True, True, False]

    # First update removes output's h0 weight. Second removes x1 from h1
    # but leaves the corrected output's h1 weight alone. Third restores both
    # so an epoch-only or end-of-run measurement would miss both losses.
    def training(x, y):
        edits = {0: ((2, 0),), 1: ((1, 2),), 2: ((2, 0), (1, 2))}
        if net.steps in edits:
            net._commit(edits[net.steps])
        net.steps += 1

    monkeypatch.setattr(net, 'train_example', training)
    curve = observe(net, task, tracked, seed=7, epochs=2, freeze_epochs=0)
    a, b = [t['loss'] for t in tracked]
    assert (a['classification'], a['step'], a['bit_value']) == (REVERTED, 1, 0)
    assert (b['classification'], b['step'], b['bit_value']) == (HOLDS_BROKEN, 2, 1)
    assert a['restore']['recovered'] is True
    assert a['restore']['correct_to_wrong'] == 0  # 11 was already wrong
    assert a['restore']['wrong_to_correct'] == 1  # 10 recovers
    assert b['restore']['recovered'] is False
    assert b['restore']['correct_to_wrong'] == b['restore']['wrong_to_correct'] == 0
    assert correctness(net, task) == [True, True, True, False]
    assert curve[-1]['steps'] == 8
    assert curve[-1]['cumulative_losses'] == 2
    result = summarize(tracked)
    assert result['losses'] == result['restore_tested'] == 2
    assert result['restore_recovery_rate'] == .5
    assert result['mean_correct_to_wrong'] == 0
    assert result['mean_wrong_to_correct'] == .5
    assert result['by_class'][REVERTED]['losses'] == result['by_class'][HOLDS_BROKEN]['losses'] == 1


def test_restore_counts_collateral_in_both_directions():
    net, task = tiny()
    result = restore_test(net, task, record(2, 0))
    assert result == dict(recovered=True, correct_to_wrong=1, wrong_to_correct=1,
                          exact_before=2, exact_after=2)


def test_restore_is_nonmutating_and_reverted_need_not_recover():
    net, task = tiny()
    t = record(2, 0)
    # Both the corrected bit and its upstream source are now absent.
    net.weights[0][0] = 0
    before = deepcopy(vars(net))
    assert classify_loss(net.weights[2][0], 1) == REVERTED
    assert restore_test(net, task, t)['recovered'] is False
    assert vars(net) == before


def test_selection_and_normal_training_deterministic():
    def run():
        net, task = tiny()
        initial = correctness(net, task)
        tracked, setup = select_completions(net, task, seed=17)
        assert len(tracked) == 2
        assert len({t['example_index'] for t in tracked}) == len(tracked)
        for t in tracked:
            assert not initial[t['example_index']]
            assert correctness(net, task)[t['example_index']]
            assert net.weights[t['cell']][t['slot']] == t['corrected']
        curve = observe(net, task, tracked, seed=17, epochs=4, freeze_epochs=0)
        return tracked, setup, curve, net.weights, net.votes, net.trackers
    assert run() == run()


def test_summary_counts_untested_losses_and_censored_examples():
    rows = [dict(loss=dict(classification=REVERTED, restore=None)) for _ in range(40)]
    rows += [dict(loss=dict(classification=HOLDS_BROKEN, restore=None)), dict(loss=None)]
    counts = summarize(rows)
    assert counts['tracked'] == 42
    assert counts['losses'] == 41
    assert counts['no_observed_loss'] == 1
    assert counts['by_class'][REVERTED]['losses'] == 40
    assert counts['by_class'][HOLDS_BROKEN]['losses'] == 1
    assert counts['restore_tested'] == 0
    assert counts['restore_recovery_rate'] is None


@pytest.mark.parametrize('seed', EXPECTED)
def test_saved_frozen_control_scores(seed):
    saved = next(s for s in json.loads(FROZEN.read_text())['states'] if s['seed'] == seed)
    task = arithmetic_task(5, 'add')
    net = Network(task.arch, weights=saved['weights'])
    net.trackers = saved['trackers']
    net.unsolved = saved['unsolved']
    net.steps = saved['steps']
    assert verify_freeze(net, task, seed, saved) == EXPECTED[seed]
    net.weights[0][0] ^= 1
    with pytest.raises(AssertionError, match='frozen control mismatch'):
        verify_freeze(net, task, seed, saved)


def test_observation_does_not_change_control_updates():
    from random import Random
    from training.bitnative_stage1_harness import bit_predictions

    net, task = tiny()
    tracked, _ = select_completions(net, task, seed=17)
    control = deepcopy(net)
    observe(net, task, tracked, seed=17, epochs=5, freeze_epochs=2)
    rng = Random(17)
    train, _ = task.partition(17)
    for epoch in range(7):
        order = train.copy()
        rng.shuffle(order)
        if epoch < 2:
            continue
        for i in order:
            control.train_example(*task.examples[i])
        preds = bit_predictions(control, task, train)
        control.unsolved = [any(p[o] != task.examples[i][1][o] for i, p in zip(train, preds))
                            for o in range(len(task.arch.names))]
    for key in ('weights', 'votes', 'steps', 'trackers', 'unsolved', 'flips', 'flip_events', 'vote_account'):
        assert getattr(net, key) == getattr(control, key)
