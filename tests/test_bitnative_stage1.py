from collections import Counter
from copy import deepcopy
from itertools import product

import pytest
import torch

from training.bitnative_stage1 import (
    Architecture, Cell, Network, boundary, clipped, error, protected, rail, score,
)
from training.bitnative_stage1_harness import (
    FloatControl, arithmetic_task, bit_predictions, bits, carry_chain, cube_edges,
    edge_score, metrics, parity_task,
)


@pytest.fixture(autouse=True)
def isolate_torch_globals():
    state, threads = torch.random.get_rng_state(), torch.get_num_threads()
    yield
    torch.random.set_rng_state(state)
    torch.set_num_threads(threads)


def small_arch():
    return Architecture(4, (
        (Cell((0, 1, 2, 4), 1), Cell((0, 2, 4, 6), 3), Cell((0, 2, 4, 6, 1, 3), 2)),
        (Cell((8, 10, 12, 13), 1),),
    ), ((Cell((8, 10, 12, 13), 1),),), ('out',))


def test_hand_computed_dual_rail_forward_and_raw_margins():
    net = Network(small_arch(), weights=[[1, 0, 1, 0], [1]*4, [1,1,1,0,0,0], [1,1,0,1], [0,1,1,0]])
    s = net.forward((1, 0, 1, 0))
    # hidden counts: 1, 2, 2; main count 1; tap count 1
    assert s.margins == [0, -1, 0, 0, 0]
    assert s.activations == [1,0,1,0,1,0,1,1,1]
    assert [rail(s.activations, r) for r in (8,9,10,11,12,13)] == [1,0,0,1,1,0]
    assert all(map(boundary, s.margins))
    s = net.forward((1, 1, 1, 1))
    assert s.margins[:3] == [1, 1, 1]
    assert not any(map(boundary, s.margins[:3]))
    assert protected(2, 1) and protected(-2, 0)
    assert error(2, 1, 4) == error(-2, 0, 4) == 0
    assert error(0, 1, 4) == 4 and error(-1, 0, 2) == -2
    assert score(-1, 1) < score(0, 1) < score(2, 1) == score(3, 1)
    assert score(0, 0) < score(-1, 0) < score(-2, 0)


@pytest.mark.parametrize('n, threshold, expected, shortcut', [(4,2,32,12), (6,3,192,60)])
def test_parity_edge_scorer(n, threshold, expected, shortcut):
    e = cube_edges(n)
    assert len(set(e)) == expected and all(x < y and (x^y).bit_count() == 1 for x,y in e)
    true = [v.bit_count() % 2 for v in range(1<<n)]
    false = [int(v.bit_count() >= threshold) for v in range(1<<n)]
    assert edge_score(true,n) == (expected, expected)
    assert edge_score(false,n) == (shortcut, expected)
    if n == 6:
        assert sum(a == b for a,b in zip(true,false)) == 42


def test_partial_forward_matches_full_single_and_multi_edits():
    net = Network(small_arch(), seed=101)
    for x in product((0,1), repeat=4):
        s = net.forward(x)
        edits = [(j,i) for j,w in enumerate(net.weights) for i in range(len(w))]
        for group in [*((e,) for e in edits), ((0,0),(1,2),(3,1),(4,2))]:
            old = deepcopy(net.weights)
            local = net.partial(s, group)
            assert net.weights == old
            for j,i in group:
                net.weights[j][i] ^= 1
            assert local == net.forward(x)
            net.weights = old
        for i in range(4):
            xs = list(x)
            xs[i] ^= 1
            assert net.partial(s, intervention=i) == net.forward(xs)


def test_counter_flip_bookkeeping_and_frozen_measurements():
    t = parity_task(4)
    net = Network(t.arch, seed=202)
    before = deepcopy(net.weights)
    hamming = Counter()
    for _ in range(5):
        for x,y in t.examples:
            net.train_example(x,y)
            for j,(a,b) in enumerate(zip(before,net.weights)):
                hamming[net.layer_of[j]] += sum(x != y for x,y in zip(a,b))
            before = deepcopy(net.weights)
    assert sum(net.flips) > 0
    assert net.flips == [hamming[i] for i in range(len(net.groups))]
    assert sum(net.flips) == sum(n*count for n,count in net.flip_events.items())
    assert sum(map(sum,net.votes)) == sum(net.vote_account.values())
    assert all(type(v) is int and -128 <= v <= 127 for row in net.votes for v in row)
    frozen = deepcopy((net.weights,net.votes,net.trackers,net.flips,net.vote_account,net.steps))
    counts = net.audit(t.examples[:2])
    assert sum(c['legal'] for c in counts) == 2*sum(map(len, net.weights))
    assert all(0 <= c['verified'] <= c['nominated'] <= c['beneficial'] <= c['legal'] for c in counts)
    lam = net.branching(t.examples[:2])
    assert lam['parity']['interventions'] > 0
    assert frozen == (net.weights,net.votes,net.trackers,net.flips,net.vote_account,net.steps)


def test_activity_gated_leak_and_inactive_taps():
    net = Network(small_arch(), seed=101)
    net.votes = [[3]*len(w) for w in net.weights]
    net.unsolved = [False]
    s = net.forward((1,0,1,0))
    votes, account = net._next_votes(s, [0]*len(net.cells))
    for j,c in enumerate(net.cells):
        assert votes[j] == [3-int(net._enabled(j) and rail(s.activations,r)) for r in c.sources]
    assert sum(map(sum,votes)) - sum(map(sum,net.votes)) == account['leak']
    assert net.predict(s,True) == net.predict(s,False)
    assert net.plan(s,(1,),[1])[0][-1] == 0


def test_nonstrict_neutral_degree_locked_swap():
    # On all-active input, changing one included rail for another leaves raw
    # count unchanged; a strict verifier would refuse this legal swap.
    c = Cell((0,2,4,6),1)
    out = Cell((8,10,12,14),3)
    arch = Architecture(4, ((c,c,c,c),(out,)), ((out,),), ('out',))
    net = Network(arch, weights=[[1]*4 for _ in range(4)]+[[1,0,0,0],[1,0,0,0]],
                  vote_threshold=1,degree_locked=True)
    x,y = (1,1,1,1),(1,)
    before = net.forward(x)
    old = deepcopy(net.weights)
    net.train_example(x,y)
    assert net.utility(net.forward(x),y,[1]) == net.utility(before,y,[1])
    assert net.weights != old
    assert list(map(sum,net.weights)) == list(map(sum,old))
    assert net.flip_events[2] >= 1
    assert sum(c['legal'] for c in net.audit([(x,y)])) == 0


def test_nomination_boundary_top_k_and_bus():
    t = parity_task(4)
    net = Network(t.arch,seed=303)
    for x,y in t.examples:
        state = net.forward(x)
        signals, candidates, selected = net.plan(state,y,net.priorities)
        for group in net.main_groups[:-1]:
            assert sum(j in selected for j in group) <= net.k
            for j in group:
                if signals[j]:
                    assert state.margins[j] == (-1 if signals[j] > 0 else 0)
                    assert abs(signals[j]) == 1
    assert clipped(31,2) == 1 and clipped(31,4) == 7 and clipped(31,8) == 31
    assert clipped(-31,2) == -1 and clipped(-31,4) == -8 and clipped(-31,8) == -31


@pytest.mark.parametrize('task', [parity_task(4), parity_task(6), arithmetic_task(4,'add'),
    arithmetic_task(4,'sub'), arithmetic_task(5,'add'), arithmetic_task(5,'add',True), arithmetic_task(4,'mul')], ids=lambda t:t.name)
def test_hand_wired_certificate_and_float_size(task):
    if task.parity_bits == 4:
        assert tuple(map(len,task.arch.layers)) == (16,1)
    if task.parity_bits == 6:
        assert len(task.arch.layers) == 6
    net = Network(task.arch,weights=task.wired)
    ids = list(range(len(task.examples)))
    result = metrics(task,ids,bit_predictions(net,task,ids))
    assert result['exact'] == result['total']
    assert sum(map(len,net.weights)) == sum(p.numel() for p in FloatControl(task.arch,101).params)
    if task.name == 'mul4':
        assert [result['per_bit'][f'mul_bit{i}']['always_zero'] for i in (3,4,5)] == [136/256,156/256,168/256]
    if task.split:
        train,test = task.partition(101)
        assert len(train) == 768 and len(test) == 256 and not set(train)&set(test)
    if task.chains is not None:
        assert sum(c['total'] for c in result['carry_chain'].values()) == len(ids)
        assert carry_chain(31,1,5) == 5 and carry_chain(1,0,5) == 0
        assert carry_chain(31,31,5) == 1  # repeated generates are not propagation


def test_direct_shared_output_signal_and_tap_protection():
    c = Cell((0,2,4,6),1)
    out = Cell((8,10,12,14),1)
    arch = Architecture(4, ((c,c,c,c),(out,)), ((out,),), ('out',))
    net = Network(arch, weights=[[1]*4 for _ in range(4)]+[[1,1,1,1],[0,0,0,0]])
    state = net.forward((1,1,1,1))
    assert state.margins[-2:] == [3,-1]
    assert net._propagate(state,(1,),[4])[-2:] == [0,0]  # protected main sends no error
    net.weights[-2] = [0,0,0,0]
    state = net.forward((1,1,1,1))
    assert net._propagate(state,(1,),[4])[-2:] == [4,4]
    net.trackers = [0]
    assert net.priorities == [1]
    net.trackers = [2]
    assert net.priorities == [2]
    net.trackers = [4]
    assert net.priorities == [4]


def test_frozen_recall_includes_every_legal_toggle():
    c = Cell((0,2,4,6),1)
    out = Cell((8,10,12,14),1)
    arch = Architecture(4, ((c,c,c,c),(out,)), ((out,),), ('out',))
    net = Network(arch, weights=[[1]*4 for _ in range(4)]+[[0]*4,[0]*4],vote_threshold=1)
    result = net.audit([((1,1,1,1),(1,))])
    assert result == [dict(legal=16, beneficial=0, nominated=0, verified=0),
                      dict(legal=4, beneficial=4, nominated=4, verified=4),
                      dict(legal=4, beneficial=4, nominated=4, verified=4)]


def test_ladder_order_and_bus_only_ablation(monkeypatch,tmp_path):
    from training import bitnative_stage1_harness as h
    calls = []
    def fake_arm(**kwargs):
        calls.append(kwargs)
        return [{'tap_off': {'accuracy': 0}}]
    monkeypatch.setattr(h, 'run_arm',fake_arm)
    monkeypatch.setattr(h, 'capacity',lambda task: {'task':task.name})
    monkeypatch.setattr(h, 'verdict',lambda task,b,f: {'task':task.name,'passed':False,'kill':True})
    monkeypatch.setattr(h, 'emit',lambda rec: None)
    h.main(['--epochs','1','--output',str(tmp_path/'ladder.json')])
    order = ['add5','parity4','add4','sub4','add5_split','mul4','parity6']
    assert list(dict.fromkeys(k['task'].name for k in calls)) == order
    for task in order:
        subset = [k for k in calls if k['task'].name == task]
        base = [k for k in subset if k['arm']=='bit' and 'bus_bits' not in k]
        assert [k['seed'] for k in base] == list(h.SEEDS)
        assert [k['seed'] for k in subset if k['arm']=='float'] == list(h.SEEDS)
        for bus in (4,8):
            wider = [k for k in subset if k.get('bus_bits')==bus]
            if task in ('add5','parity4'):
                assert not wider
            else:
                assert len(wider) == len(base)
                assert [{k:v for k,v in x.items() if k!='bus_bits'} for x in wider] == base


def test_interventional_branching_known_copy_cone():
    c = Cell((0,2,4,6),1)
    out = Cell((8,10,12,13),1)
    arch = Architecture(4, ((c,c,c),(out,)), ((out,),), ('out',))
    net = Network(arch, weights=[[1,0,0,0]]*3 + [[1,0,0,0],[0,0,0,0]])
    # Four input + three hidden ancestors. Swapping input0 flips all three
    # hidden cells; swapping hidden0 flips output. All other swaps do not
    # affect any immediate child in the inference cone.
    assert net.branching([((0,0,0,0),(0,))]) == {'out':{'flips':4,'interventions':7}}


def test_integer_trainer_has_no_float_literals_or_true_division():
    import ast
    from pathlib import Path
    from training import bitnative_stage1 as trainer
    tree = ast.parse(Path(trainer.__file__).read_text())
    assert not any(isinstance(node,ast.Constant) and isinstance(node.value,float) for node in ast.walk(tree))
    assert not any(isinstance(node,ast.Div) for node in ast.walk(tree))
