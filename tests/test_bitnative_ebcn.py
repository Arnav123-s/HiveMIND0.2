from copy import deepcopy
from types import SimpleNamespace

from training.bitnative_ebcn import nominate
from training.bitnative_stage1 import Architecture, Network
from training.bitnative_stage1_harness import ebcn_recall, run_arm, Task


TARGETS = {
    (0, 0, 0): (1, 0), (0, 0, 1): (1, 1),
    (0, 1, 0): (1, 1), (0, 1, 1): (1, 0),
    (1, 0, 0): (1, 0), (1, 0, 1): (1, 1),
    (1, 1, 0): (1, 1), (1, 1, 1): (1, 0),
}


def miniature(ebcn=False):
    # Test-only two-input threshold-one cells, outside production Cell's
    # intentionally restricted fan-in/threshold family.
    def cell(a, b):
        return SimpleNamespace(sources=(2*a, 2*b), theta=1)

    hidden = (cell(0, 1), cell(1, 2), cell(0, 2))
    output = (cell(3, 4), cell(4, 5))
    arch = Architecture(3, (hidden, output), (output,), ('y0', 'y1'))
    return Network(arch, weights=[[0, 1], [1, 1], [0, 0],
                                  [1, 1], [1, 0], [0, 0], [0, 0]], ebcn=ebcn)


def test_worked_example():
    net = miniature()
    x = (1, 0, 0)
    s = net.forward(x)
    assert s.activations[:8] == [1, 0, 0, 0, 0, 0, 0, 0]
    assert nominate(net, s, TARGETS[x]) == (0, 0)
    # The miniature has no training readouts; disable its fixture taps for
    # the independent exact utility check, not for nomination.
    net.unsolved = [False, False]
    assert [(j, i) for j, i, delta in net.single_toggle_deltas(
        net.forward(x), TARGETS[x], net.priorities) if delta > 0] == [(0, 0)]
    assert net.predict(net.partial(net.forward(x), ((0, 0),))) == TARGETS[x]
    solved = (0, 0, 1)
    assert net.predict(net.forward(solved)) == TARGETS[solved]
    assert nominate(net, net.forward(solved), TARGETS[solved]) is None


def test_taps_and_example_history_do_not_enter_nomination():
    net = miniature()
    before = deepcopy(vars(net))
    first = {x: nominate(net, net.forward(x), y) for x, y in TARGETS.items()}
    assert vars(net) == before
    net.unsolved = [False, False]
    net.weights[-2:] = [[1, 1], [1, 1]]
    net.trackers = [8, 8]
    net.votes = [[127]*len(w) for w in net.weights]
    assert {x: nominate(net, net.forward(x), TARGETS[x])
            for x in reversed(TARGETS)} == first


def semantic_state(net):
    # Legacy partial/branching lookups lazily insert empty child sets.
    # They do not alter topology or any trainer state.
    state = deepcopy(vars(net))
    state['children'] = {i: children for i, children in state['children'].items() if children}
    return state


def test_frozen_recall_counts_opportunities_not_examples():
    net = miniature()
    net.unsolved = [False, False]
    before = semantic_state(net)
    result = ebcn_recall(net, [((1, 0, 0), (1, 0)), ((0, 0, 1), (1, 1))])
    assert result['exact'] == result['wrong_examples'] == 1
    assert result['legal'] == 10
    assert result['beneficial'] == result['beneficial_comp'] == 1
    assert result['hits'] == result['hits_comp'] == 1
    assert result['Recall_all'] == result['Recall_comp'] == 1
    assert result['no_nomination_rate'] == 0
    assert [l['hits'] for l in result['recall_by_layer']] == [1, 0, 0]
    assert semantic_state(net) == before


def test_single_flip_consumption_bypasses_legacy_nomination(monkeypatch):
    net = miniature(ebcn=True)
    def forbidden(*args, **kwargs):
        raise AssertionError('legacy votes or verification on EBCN path')
    for method in ('_propagate', '_next_votes', 'plan', '_verified', 'partial'):
        monkeypatch.setattr(net, method, forbidden)
    before = deepcopy(net.weights)
    net.train_example((1, 0, 0), (1, 0))
    assert [(j, i) for j, row in enumerate(before) for i, w in enumerate(row)
            if w != net.weights[j][i]] == [(0, 0)]
    assert net.flips == [1, 0, 0]
    assert net.steps == 1
    assert net.trackers == [0, 0]
    assert all(v == 0 for row in net.votes for v in row)
    before = deepcopy(net.weights)
    net.train_example((0, 0, 1), (1, 1))
    assert net.weights == before
    assert net.steps == 2


def test_freeze_matches_normal_control(monkeypatch):
    # Use identical real control training paths, comparing the final network
    # (including counters and eligibility), with pure curve reporting skipped.
    from training import bitnative_stage1_harness as h
    arch = miniature().arch
    task = Task('fixture', arch, [], list(TARGETS.items()))
    nets = []
    class Captured(Network):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            nets.append(self)
    monkeypatch.setattr(h, 'Network', Captured)
    monkeypatch.setattr(h, 'solved', lambda *args: False)
    monkeypatch.setattr(h, 'emit', lambda *args: None)
    run_arm(task, 202, 3, 'bit', 1, 2)
    frozen = run_arm(task, 202, 3, 'bit', 1, 2, freeze=True)
    assert frozen is nets[-1]
    assert semantic_state(nets[0]) == semantic_state(frozen)


def test_rank_by_upstream_margin_before_slot():
    net = miniature()
    net.weights[0] = [1, 1]  # h0 has margin 1 on 110
    net.weights[1] = [1, 0]  # h1 has margin 0
    net.weights[3] = [0, 0]  # both y0 input slots pass
    x = (1, 1, 0)
    s = net.forward(x)
    assert s.margins[:4] == [1, 0, -1, -1]
    assert nominate(net, s, (1, 1)) == (3, 1)


def test_fanout_rank_then_unit_and_slot():
    net = miniature()
    # Both h0 and h1 are off, each can be turned on via x1.
    # y0 wrong and both listeners sensitive; y1 correct and insensitive.
    net.weights[:5] = [[0, 0], [0, 0], [0, 0], [1, 1], [0, 0]]
    s = net.forward((1, 1, 0))
    # h0 has one main child, h1 two. h0 wins, then raw input slots tie.
    assert nominate(net, s, (1, 0)) == (0, 0)
    # Tap edges must not enter fanout: h0 would have 3 children vs h1's 2
    # if both training-only listeners were counted.
    taps = (SimpleNamespace(sources=(6, 10), theta=1),)*2
    arch = Architecture(3, net.arch.layers, (taps,), net.arch.names)
    more_taps = Network(arch, weights=net.weights)
    assert nominate(more_taps, more_taps.forward((1, 1, 0)), (1, 0)) == (0, 0)
    # Equal main fanout now: y1 reads only h2, so h0 wins by unit ID.
    output = (arch.layers[-1][0], SimpleNamespace(sources=(10, 11), theta=1))
    arch = Architecture(3, (arch.layers[0], output), arch.taps, arch.names)
    tied = Network(arch, weights=net.weights)
    assert nominate(tied, tied.forward((1, 1, 0)), (1, 0)) == (0, 0)


def test_hard_gates_and_multi_error_credit():
    net = miniature()
    # Both outputs are wrong and sensitive to h1, the only unit with
    # credit == blast == H. h1 can be activated from raw x1.
    net.weights[:5] = [[0, 0], [0, 0], [0, 0], [1, 1], [1, 1]]
    s = net.forward((0, 1, 0))
    assert nominate(net, s, (1, 1)) == (1, 0)
    # Remove one of the two sensitive paths; no other unit has full H.
    net.weights[4][0] = 0
    assert nominate(net, net.forward((0, 1, 0)), (1, 1)) is None


def test_recall_denominator_counts_all_beneficial_and_completion_edits():
    net = miniature()
    net.unsolved = [False, False]
    net.weights[0] = [1, 1]
    net.weights[1] = [1, 0]
    net.weights[3] = [0, 0]
    result = ebcn_recall(net, [((1, 1, 0), (1, 1))])
    # Both y0 switches independently complete the example; the numerator
    # is exactly one, even though the example has two completion edits.
    output = result['recall_by_layer'][1]
    assert output['beneficial_comp'] == 2
    assert output['hits_comp'] == 1
    assert result['Recall_comp'] == 0.5
    assert result['Recall_all'] == 1 / result['beneficial']
