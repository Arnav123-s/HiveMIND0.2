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


@pytest.mark.parametrize('theta', [2, 4])
def test_repair_band_raw_margin_gate_including_direct_heads(theta):
    from training.bitnative_stage1 import NOM_BAND, nomination_eligible
    c = Cell((0,2,4,6),1)
    out = Cell((8,10,12,14,16,18),theta)
    arch = Architecture(4, ((c,)*6,(out,)), ((out,),), ('out',))
    for count in range(7):
        net = Network(arch, weights=[[1]*4]*6+[[1]*count+[0]*(6-count)]*2,
                      nom_band=NOM_BAND)
        state = net.forward((1,1,1,1))
        m = count-theta
        target = (int(m < 0),)  # wrong, hence not protected
        q = 1 if target[0] else -1
        assert state.margins[-2:] == [m,m]
        assert nomination_eligible(m,q,NOM_BAND) == (-2 <= m <= 2)
        assert nomination_eligible(m,-q,NOM_BAND) == (-2 <= m <= 2)
        assert net._propagate(state,target,[1])[-2:] == ([q,q] if abs(m)<=2 else [0,0])


@pytest.mark.parametrize('count, expected', [(0,0), (1,1), (2,1)])
def test_repair_band_hidden_parent_gate(count, expected):
    c = Cell((0,2,4,6),3)
    out = Cell((8,10,12,14),1)
    arch = Architecture(4, ((c,)*4,(out,)), ((out,),), ('out',))
    weights = [[1]*count+[0]*(4-count)]*4+[[1]*4]*2
    net = Network(arch, weights=weights, nom_band=2)
    state = net.forward((1,1,1,1))
    assert state.margins == [count-3]*4+[-1,-1]
    assert net._propagate(state,(1,),[1])[:4] == [expected]*4
    legacy = Network(arch, weights=weights)
    assert legacy._propagate(state,(1,),[1])[:4] == [int(count==2)]*4


def test_repair_band_child_passes_near_boundary_not_saturated():
    # Two active included rails would change the margin of a wrong direct
    # head by +1 if an off parent turned on; m=-2 passes evidence only in R1.
    c = Cell((0,2,4,6),1)
    out = Cell((8,10,12,14),3)
    arch = Architecture(4, ((c,)*4,(out,)), ((out,),), ('out',))
    weights = [[1,0,0,0], [0]*4, [0]*4, [0]*4]+[[1]*4]*2
    net = Network(arch, weights=weights, nom_band=2)
    x = (1,1,1,1)
    s = net.forward(x)
    assert s.margins == [0,-1,-1,-1,-2,-2]
    assert net._propagate(s,(1,),[1])[1:4] == [1]*3
    legacy = Network(arch, weights=weights)
    assert legacy._propagate(s,(1,),[1])[1:4] == [0]*3
    net.weights[0] = [0]*4
    s = net.forward(x)
    assert s.margins[-2:] == [-3,-3]
    assert net._propagate(s,(1,),[1]) == [0]*6


def test_repair_accumulates_across_examples_and_bypasses_top_k_and_verifier(monkeypatch):
    c = Cell((0,2,4,6),1)
    out = Cell((8,10,12,14),1)
    arch = Architecture(4, ((c,)*4,(out,)), ((out,),), ('out',))
    net = Network(arch, weights=[[0]*4]*4+[[1]*4]*2, k=2,
                  vote_threshold=2, nom_band=2, nom_accumulate=True)
    x,y = (1,1,1,1),(1,)
    def no_check(*args, **kwargs):
        pytest.fail('training must not gate accumulated proposals on partial forwards')
    monkeypatch.setattr(net, '_verified', no_check)
    monkeypatch.setattr(net, 'partial', no_check)
    before = deepcopy(net.weights)
    net.train_example(x,y)
    assert net.weights == before
    assert net.votes[:4] == [[1]*4]*4
    x2 = (1,1,1,0)
    signals,candidates,selected = net.plan(net.forward(x2),y,net.priorities)
    assert selected == [0,1,2,3]  # exceeds K, all threshold-ready singles
    assert all(candidates[j] == [(0,),(1,),(2,)] for j in selected)
    net.train_example(x2,y)
    assert net.weights[:4] == [[1,1,1,0]]*4
    assert net.votes[:4] == [[0,0,0,1]]*4  # inactive last rail retains its vote
    assert net.flips == [12,0,0]
    assert net.flip_events == {1:12}
    assert sum(map(sum,net.votes)) == sum(net.vote_account.values())
    assert net.steps == 2


def repair_injection_fixture(heads):
    # Four constant-on units from both complementary rails of two input bits.
    # All 256 distinct eight-bit examples yield the same hand-computed deltas.
    c = Cell((0,1,2,3),1)
    out = Cell((16,18,20,22),1)
    arch = Architecture(8, ((c,)*4,(out,)*heads), ((out,)*heads,),
                        tuple('out'+str(i) for i in range(heads)))
    probe = [(bits(v,8), (1,)*heads) for v in range(256)]
    return arch, probe


def test_repair_injection_strict_positive_frozen_scores_and_bookkeeping():
    from training.bitnative_stage1_harness import inject_audit_toggles
    arch,probe = repair_injection_fixture(2)
    net = Network(arch, weights=[[1]*4]*4+[[1,0,0,0],[1]*4]*2)
    # Prior training flip and nonzero counters exercise the existing ledger.
    net._commit(((0,0),))
    net.votes = [[1]*len(w) for w in net.weights]
    net.vote_account['evidence'] += sum(map(sum,net.votes))
    before = deepcopy(net.weights)
    previous = sum(net.flips)
    log = inject_audit_toggles(net,probe)
    # Heads at m=0: three additions each increase score by 1 per row.
    # Removing their included rail is harmful; saturated m=3 removals
    # and hidden toggles are neutral (the constant-on cells stay on).
    expected = [(j,i) for j in (4,6) for i in (1,2,3)]
    assert log['legal'] == 32
    assert log['count'] == log['beneficial'] == len(expected)
    assert log['mean_delta_u'] == 256
    assert [(e['cell'],e['weight'],e['delta_u']) for e in log['edits']] == [
        (j,i,256) for j,i in expected]
    changed = [(j,i) for j,w in enumerate(before) for i,b in enumerate(w) if b!=net.weights[j][i]]
    assert changed == expected
    assert sum(net.flips) == previous+log['count'] == sum(k*v for k,v in net.flip_events.items())
    assert sum(map(sum,net.votes)) == sum(net.vote_account.values())
    assert net.steps == 0
    locked = Network(arch,weights=before,degree_locked=True)
    assert inject_audit_toggles(locked,probe) == dict(count=0,mean_delta_u=None,legal=0,beneficial=0,edits=[])


def test_repair_injection_ranked_cap():
    from training.bitnative_stage1_harness import inject_audit_toggles
    arch,probe = repair_injection_fixture(17)
    # Head 4 at m=0 has three +1/row toggles; later heads at m=-1
    # each have four +6/row toggles and must outrank it.
    net = Network(arch,weights=[[1]*4]*4+[[1,0,0,0]]+[[0]*4]*33)
    log = inject_audit_toggles(net,probe)
    assert log['beneficial'] == 135
    assert log['count'] == 64 and log['mean_delta_u'] == 6*256
    assert [(e['cell'],e['weight']) for e in log['edits']] == [
        (j,i) for j in range(5,21) for i in range(4)]
    assert sum(net.flips) == net.flip_events[1] == log['count']


def test_repair_harness_injection_schedule_and_fixed_probe(monkeypatch):
    from training import bitnative_stage1_harness as h
    arch,probe = repair_injection_fixture(1)
    task = h.Task('schedule_fixture',arch,[],probe)
    calls = []
    def inject(net, examples):
        calls.append(tuple(examples))
        net._commit(((0,0),))
        return dict(count=1,mean_delta_u=1,legal=1,beneficial=1,
                    edits=[dict(cell=0,weight=0,delta_u=1)])
    monkeypatch.setattr(h,'inject_audit_toggles',inject)
    def train(net, x, y):
        net.steps += 1
        if net.steps % len(probe) == 0:
            net._commit(((0,1),))
    monkeypatch.setattr(h.Network,'train_example',train)
    monkeypatch.setattr(h.Network,'audit',lambda *args: [])
    monkeypatch.setattr(h.Network,'branching',lambda *args: {})
    monkeypatch.setattr(h,'solved',lambda *args: False)
    monkeypatch.setattr(h,'emit',lambda *args: None)
    records = h.run_arm(task,101,50,'bit',10,4,nom_band=2,nom_accumulate=True,audit_inject=True)
    assert [r['epoch'] for r in records if 'audit_injection' in r] == [25,50]
    assert len(calls)==2 and calls[0]==calls[1] and set(calls[0])==set(probe)
    assert records[24]['injected_flips']==0
    for epoch,count in [(25,1),(49,1),(50,2)]:
        r = records[epoch]
        assert r['injected_flips']==count
        assert r['training_flips']==epoch
        assert sum(r['flips_by_layer'])==sum(k*v for k,v in r['flip_events'].items())==epoch+count
    assert records[25]['audit_injection']['probe_indices']==records[50]['audit_injection']['probe_indices']
