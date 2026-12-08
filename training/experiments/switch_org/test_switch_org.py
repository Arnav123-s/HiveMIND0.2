"""Focused tests; no network, other runtimes, or production training."""
import json

import numpy as np
import pytest
import torch

from .data import PHASES, Split, fingerprint, generate, pack, rule_layout, selector_for
from .machine import (ARMS, Machine, Switch, bank_ids, mask_for, matches, missing_raw_wires,
                      proposal_layout, proposals, winner)
from .report import assess, make_report
from .run import Config, consecutive_mastery, mastery_record, run_one


@pytest.fixture(autouse=True)
def single_thread():
    torch.set_num_threads(1)


def test_paired_data_mixtures_and_distinct_splits():
    data = generate(11)
    assert fingerprint(data) == fingerprint(generate(11))
    assert fingerprint(data) != fingerprint(generate(23))
    for p in PHASES:
        assert [len(data[p][s].x) for s in ("train", "guard", "test")] == [1000, 100, 200]
        for name in ("train", "guard", "test"):
            split = data[p][name]
            assert split.kind.sum() == round(len(split.x)*{"A":0,"B":.3,"C":.5}[p])
            assert set(split.y) == set(range(4))
        assert not set(data[p]["train"].x) & set(data[p]["test"].x)
        assert not set(data[p]["guard"].x) & set(data[p]["test"].x)


def test_exact_match_64th_wire_and_additive_votes():
    x = np.zeros((3, 64), dtype=np.uint8)
    x[0, [0, 63]] = 1
    x[1, 0] = 1
    x[2, 63] = 1
    m = mask_for([0,63])
    packed = pack(x)
    assert matches(torch.tensor(packed), torch.tensor([m]), torch.tensor([m])).flatten().tolist() == [True,False,False]
    machine = Machine("stack", packed, [2,1,0], [1,2], "cpu")
    s = Switch(m,m,2,0,"A")
    machine.append(s)
    machine.append(Switch(m,m,1,4,"C"))
    assert machine.votes.tolist() == [[0,1,1,0],[0,0,0,0],[0,0,0,0]]
    assert winner(machine.votes).tolist() == [1,0,0]
    assert machine.switches[0] == s


def test_guard_rejects_only_current_correct_answer_changes():
    machine = Machine("random", [0, 0, 2], [1, 0, 0], [4,5], "cpu")
    # Candidate watching wire zero matches both target and protected guard.
    candidate, rejected = machine.choose([1], 0, torch.tensor([0]), torch.tensor([1]), 0)
    assert candidate is None and rejected == 1
    # If guard is not currently correct, it isn't protected.
    machine = Machine("random", [0, 0, 2], [1, 2, 0], [4,5], "cpu")
    candidate, rejected = machine.choose([1], 0, torch.tensor([0]), torch.tensor([1]), 0)
    assert candidate is not None and rejected == 0
    machine.append(Switch(*candidate, "A"))
    assert winner(machine.votes).tolist() == [1,1,1]


def test_columns_gate_and_wire_exclusion():
    machine = Machine("columns", [0,1,2,3,4], [1]*5, [0,1], "cpu")
    assert bank_ids(machine.x, [0,1]).tolist() == [0,1,2,3,0]
    machine.append(Switch(4,0,1,1,"A"))
    assert machine.votes[:,1].tolist() == [0,1,0,0,0]
    masks, _ = proposals("columns",11,0,0,100,200,0,[0,1])
    assert all(m & 3 == 0 for m in masks)


def width(m):
    return (m & ((1<<64)-1)).bit_count()


def test_schedule_reverse_and_fixed_baseline():
    def sizes(arm, i):
        return [width(m) for m in proposals(arm,11,0,i,100,300,0,[0,1])[0]]
    assert set(sizes("pyramid",0)) == {2,4,6}
    assert np.mean(sizes("pyramid",0)) < np.mean(sizes("pyramid",99))
    assert np.mean(sizes("pyramid_reverse",0)) > np.mean(sizes("pyramid_reverse",99))
    assert set(sizes("random",0)) == {4}
    assert set(sizes("random",99)) == {4}


def test_checkpoint_resume_and_guard_invariants(tmp_path):
    cfg = Config(train=30, heldout=30, budget=50, candidates=12, log_every=10)
    for arm in ARMS:
        full = run_one(tmp_path/"full",arm,11,cfg,"cpu")
        part = run_one(tmp_path/"resumed",arm,11,cfg,"cpu",stop_after=37)
        assert not part["complete"]
        resumed = run_one(tmp_path/"resumed",arm,11,cfg,"cpu")
        assert full == resumed
        assert len(full["switches"]) <= cfg.budget
        assert full["switches"][:len(part["switches"])] == part["switches"]
        data = generate(11,cfg.train,cfg.heldout)
        guard_x = np.concatenate([data[p]["guard"].x for p in PHASES])
        guard_y = np.concatenate([data[p]["guard"].y for p in PHASES])
        selector = selector_for(11)
        machine = Machine(arm,guard_x,guard_y,selector,"cpu")
        for ss in full["switches"]:
            s = Switch(**ss)
            n = (PHASES.index(s.phase)+1)*(cfg.heldout//3)
            before = winner(machine.votes)[:n] == machine.y[:n]
            machine.append(s)
            after = winner(machine.votes)[:n] == machine.y[:n]
            assert after[before].all()
        assert len(full["logs"]) == 9
        assert all(r["guard_rejected"] <= r["guard_attempted"] for r in full["logs"])
    report = make_report(tmp_path/"full")
    assert "no kill verdicts" in report.read_text()
    assert (tmp_path/"full"/"metrics.csv").exists()
    assert "C composition diagnostic" in report.read_text()
    assert "Phases mastered" in report.read_text()
    assert "Raw-wire recoverability audit" in report.read_text()
    assert "equal retention with faster learning" in report.read_text()
    assert "| columns | 11 | FAIL | A:0" in report.read_text()
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        run_one(tmp_path/"full","random",11,Config(train=31,heldout=30),"cpu")


def test_stack_strict_freeze(monkeypatch, tmp_path):
    from . import run

    def flat(seed, n_train, n_holdout):
        def split(n):
            return Split(np.zeros(n,dtype=np.int64),np.zeros(n,dtype=np.int64),np.arange(n)%2,
                         np.where(np.arange(n)%2, (np.arange(n)//2)%2, -1))
        return {p:{"train":split(n_train),"guard":split(n_holdout//3),
                   "test":split(n_holdout-n_holdout//3)} for p in PHASES}
    monkeypatch.setattr(run,"generate",flat)
    state = run_one(tmp_path,"stack",11,Config(train=60,heldout=30,log_every=10,plateau=1),"cpu")
    assert state["frozen"] == [0,1,2,3,4]
    assert state["layer"] == 5
    assert not state["switches"]
    assert state["first90"]["A"]["phase_switches"] == 0
    assert state["phases_mastered"] == 3
    assert state["raw_wire_first_failure"]["layer"] == 5
    assert state["raw_wire_first_failure"]["missing_wires"] == list(range(64))
    assert not state["raw_wire_first_failure"]["budget_exhausted"]


def test_kill_lines_with_complete_synthetic_results():
    def result(arm):
        costs = {"pyramid":100,"columns":150,"stack":110,"random":200,"pyramid_reverse":100}
        n = costs[arm]
        ret = {"pyramid":.9,"columns":.7,"stack":.8,"random":.6,"pyramid_reverse":.9}[arm]
        gap = 20 if arm=="pyramid" else 5
        row = {"gap_pp":gap,"phase":"A","examples":50,"a_accuracy":ret,
               "bank_attempted":[10]*4,"bank_rejected":[7]*4}
        return {"first90":{p:{"phase_switches":n} for p in ("A","B","C","C-disjoint","C-compositional")},
                "logs":[row],"phases":{"B":row,"C":row}}
    grid = {a:[result(a) for _ in range(5)] for a in ARMS}
    statuses = [s for _,s,_ in assess(grid)]
    assert statuses == ["KILL","KILL","KILL","KILL","CLEAR","KILL","CLEAR","CLEAR"]


@pytest.mark.parametrize("seed", [11,23,37,53,71])
def test_composition_source_domains(seed):
    data = generate(seed)
    selector = selector_for(seed)
    _, motifs, patterns = rule_layout(seed)
    assert not set(selector) & set(motifs.ravel())
    for name in ("train", "guard", "test"):
        a = data["A"][name]
        b = data["B"][name]
        c = data["C"][name]
        a_domains = bank_ids(a.x, selector)
        b_domains = bank_ids(b.x, selector)
        # Each base motif really occurs in its two permitted source banks;
        # this isn't an arbitrary after-the-fact label on C examples.
        for ingredient in range(4):
            assert set(a_domains[a.y==ingredient]) == {ingredient, (ingredient+1)%4}
            base_label = (b.y-b.kind)%4
            assert set(b_domains[base_label==ingredient]) == {ingredient, (ingredient+1)%4}
        assert (c.composition[c.kind==0] == -1).all()
        assert abs((c.composition==0).sum() - (c.composition==1).sum()) <= 1
        assert set(c.y[c.composition==0]) == set(range(4))
        assert set(c.y[c.composition==1]) == set(range(4))
        banks = bank_ids(c.x, selector)
        for i in np.flatnonzero(c.kind==1):
            left = (c.y[i]-2)%4
            right = (left+1)%4
            actual = {m for m, wires in enumerate(motifs[:4])
                      if all(((int(c.x[i]) >> int(w)) & 1) == v
                             for w,v in zip(wires, patterns[m]))}
            assert actual == {left,right}
            left_domains = set(a_domains[a.y==left])
            right_domains = set(a_domains[a.y==right])
            if c.composition[i] == 0:
                assert banks[i] in left_domains & right_domains
            else:
                assert banks[i] in left_domains ^ right_domains


@pytest.mark.parametrize("arm", [
    "pyramid", "pyramid_reverse", "random",
    pytest.param("columns", marks=pytest.mark.xfail(
        strict=True, reason="selector wires are permanently excluded from vote proposals")),
    pytest.param("stack", marks=pytest.mark.xfail(
        strict=True, reason="after final layer freezes, no legal proposal exists even below budget")),
])
def test_every_raw_wire_recoverable_at_every_stream_point(arm):
    """Exhaust structural states, not just the finite randomly sampled masks."""
    for seed in (11,23,37,53,71):
        selector = selector_for(seed)
        for phase in PHASES:
            for example in range(1000):
                for layer in (range(6) if arm=="stack" else (0,)):
                    missing = missing_raw_wires(arm, example, 1000, layer, selector)
                    assert not missing, (arm, phase, example, layer, missing)


def test_raw_wire_failures_are_exact_and_not_just_sampling():
    selector = selector_for(11)
    for arm in ARMS:
        for e in (0,333,666,999):
            for layer in range(6) if arm=="stack" else (0,):
                expected = (sorted(selector) if arm=="columns" else list(range(64))
                            if arm=="stack" and layer==5 else [])
                assert missing_raw_wires(arm,e,1000,layer,selector) == expected
                widths, _, eligible = proposal_layout(arm,e,1000,layer,selector)
                if not widths:
                    assert proposals(arm,11,0,e,1000,32,layer,selector)[0] == []
                    continue
                # Put each eligible wire first in a valid permutation to construct
                # a witness mask. All such permutations have positive probability.
                for wire in eligible:
                    mask = mask_for([wire]+[w for w in eligible if w!=wire][:widths[0]-1])
                    assert width(mask) == widths[0]
                    assert mask & (1<<wire)


def test_phase_mastery_joint_end_retention_and_first_failure():
    first = dict.fromkeys(PHASES, {"phase_switches":1})
    m = {}
    m["A"] = mastery_record("A", first, {"heldout":.95,"prior_phase_accuracy":{}}, m)
    m["B"] = mastery_record("B", first, {"heldout":.92,"prior_phase_accuracy":{"A":.855}}, m)
    assert m["B"]["joint_success"]  # exactly 90% of A's own reference
    m["C"] = mastery_record("C", first, {"heldout":.94,"prior_phase_accuracy":{"A":.86,"B":.82}}, m)
    assert not m["C"]["joint_success"]  # B drops below .9*.92
    assert consecutive_mastery(m) == 2
    m["B"] = mastery_record("B", first, {"heldout":.89,"prior_phase_accuracy":{"A":.95}}, m)
    assert m["B"]["reached90"] and not m["B"]["joint_success"]  # transient crossing
    m["C"] = mastery_record("C", first, {"heldout":.94,"prior_phase_accuracy":{"A":.95,"B":.89}}, m)
    assert m["C"]["joint_success"] and consecutive_mastery(m)==1
    assert consecutive_mastery({"A":{"joint_success":False},"B":{"joint_success":True}})==0


def test_equal_retention_and_speed_beats_baseline():
    def result(arm, seed, retention):
        n = 90+seed if arm=="pyramid" else 100
        row = {"gap_pp":5,"phase":"A","examples":50,"a_accuracy":retention,
               "bank_attempted":[10]*4,"bank_rejected":[0]*4}
        return {"first90":{p:{"phase_switches":n} for p in ("A","B","C","C-disjoint","C-compositional")},
                "logs":[row],"phases":{"B":row,"C":row}}
    grid = {a:[result(a,s,.9) for s in range(5)] for a in ARMS}
    assert assess(grid)[-1][1] == "CLEAR"  # speed beyond spread, retention exactly equal
    grid["pyramid"] = [result("pyramid",s,.89) for s in range(5)]
    assert assess(grid)[-1][1] == "KILL"  # faster but lower retention is not equality
