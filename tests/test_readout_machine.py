import random
import pytest
from training.experiments.readout_trial.machine import Machine, Word, Miss, choose_word, consolidate
from training.experiments.readout_trial.readout import Arm
from training.experiments.readout_trial.stream import Input, Switch, Stream, Event

def switches(n, start=0):
    return tuple(Switch.single(i) for i in range(start,start+n))

def test_word_append_only_and_seal():
    w = Word(0, False, 0)
    for s in switches(64): w.append(s)
    w.seal(17)
    assert w.threshold == 17 and w.sealed
    with pytest.raises(ValueError): w.append(Switch.single(100))
    with pytest.raises(ValueError): w.seal(11)

def test_placement_half_and_cross_multiplication():
    ws = [Word(0,False,0), Word(0,False,0)]
    for w,n in zip(ws,[4,8]):
        for s in switches(n): w.append(s)
    x = Input(0, frozenset(range(4)), frozenset(range(4,8)))
    assert choose_word(ws, x, Switch.single(100))[0] is ws[0]
    x = Input(0, frozenset(), frozenset(range(8)))
    assert choose_word(ws, x, Switch.single(100))[0] is None

def test_fanout_refusal_and_fallback():
    w = Word(0,False,0)
    s = Switch.single(1)
    w.append(s); w.append(s)
    assert not w.accepts(s)
    chosen, attempts, refused = choose_word([w], Input(0,frozenset({1})), s)
    assert (chosen, attempts, refused) == (None,1,1)

def test_consolidation_overlap_dedup_cap_donors_unchanged():
    donors = [Word(0,False,0),Word(0,False,0)]
    for w in donors:
        for s in switches(64): w.append(s)
        w.seal(13)
    masks = {0:(1<<60)-1,1:(1<<60)-1}
    x = Input(0,frozenset(range(64)))
    result = consolidate(donors, x, [Miss(x,masks)])
    assert len(result) == len(set(result)) == 48
    assert all(w.sealed and len(w.switches)==64 for w in donors)
    assert consolidate(donors,x,[Miss(x,{0:15})]) == ()

@pytest.mark.parametrize("arm", list(Arm))
def test_observer_monotonicity_and_frozen_seal(arm):
    stream = Stream(1)
    x = Input(12, frozenset(range(64)))
    machine = Machine(arm,stream,probes=[x])
    machine.learn(Event(0,0,x,switches(64)),check_miss=False)
    assert machine.append_checks == 64 and machine.seal_checks == 1
    assert machine.falls == (1 if arm == Arm.FLAT else 0) and machine.scores(x)[0] > 0
    assert machine.probe_scores[0][0].score == machine.scores(x)[0]

def test_buffer_max_32_and_only_misses():
    m=Machine(Arm.CMEM,Stream(1))
    x=Input(0)
    for _ in range(40): m.learn(Event(0,0,x,()))
    assert len(m.misses[0])==32

def test_flat_open_base_threshold_and_seal_can_drop_but_cmem_cannot():
    x = Input(12, frozenset(range(64)))
    for arm in Arm:
        m = Machine(arm, Stream(2), probes=[x])
        m.learn(Event(0,0,x,switches(63)),check_miss=False)
        assert m.scores(x)[0] == (52 if arm == Arm.FLAT else 0)
        assert m.probe_scores[0][0].score == m.scores(x)[0]
        m.learn(Event(0,0,x,switches(1,63)),check_miss=False)
        assert m.falls == (1 if arm == Arm.FLAT else 0)
        assert m.probe_scores[0][0].score == m.scores(x)[0]

def test_inhibitory_seals_are_measured_but_not_affirmative_falls():
    x = Input(12, frozenset(range(64)))
    m = Machine(Arm.CMEM, Stream(2), probes=[x])
    m.learn(Event(0,0,x,switches(64),True),check_miss=False)
    assert m.falls == 0 and m.inhibitory_falls == 1 and m.seal_checks == 1
    assert m.probe_scores[0][0].score == m.scores(x)[0] < 0

def test_rank_before_refusal_counts_only_attempted_candidates():
    best, lower = Word(0,False,0), Word(0,False,0)
    for s in switches(4): best.append(s)
    for _ in range(2): lower.append(Switch.single(100))
    x = Input(0, frozenset({0,1,2,3,100}))
    assert choose_word([lower,best],x,Switch.single(100)) == (best,1,0)

def test_buffer_keeps_input_and_masks():
    m = Machine(Arm.CMEM,Stream(3))
    x = Input(17)
    m.learn(Event(0,0,x,()))
    assert m.misses[0][0].x == x and m.misses[0][0].masks == {}

@pytest.mark.parametrize("arm", list(Arm))
def test_incremental_monitor_matches_full_rescore_after_each_append(arm):
    stream = Stream(17)
    probes = [Input(0,frozenset(range(40))), Input(1,frozenset(range(20,80)))]
    machine = Machine(arm,stream,probes)
    for i in range(130):
        x = Input(2,frozenset(range(130)))
        machine.learn(Event(1,0,x,(Switch.single(i),)),check_miss=False)
        for probe, states in zip(probes,machine.probe_scores):
            assert [state.score for state in states] == machine.scores(probe)

def test_fanout_candidate_and_proposal_denominators_are_distinct():
    m = Machine(Arm.CMEM, Stream(1))
    x = Input(1, frozenset({1}))
    s = Switch.single(1)
    m.learn(Event(0,0,x,(s,s,s)),check_miss=False)
    # First proposal opens a word; second fits it; third is refused there
    # and opens a fresh word. No proposal is dropped.
    assert (m.attempts,m.refused) == (2,1)
    assert (m.positive_proposals,m.proposals_with_refusal) == (3,1)
    assert sum(len(w.switches) for w in m.words[0]) == 3
