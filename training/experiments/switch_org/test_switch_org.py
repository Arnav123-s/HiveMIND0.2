"""Focused tests; no network, other runtimes, or production training."""
import json

import numpy as np
import pytest
import torch

from .data import PHASES, Split, fingerprint, generate, pack
from .machine import ARMS, Machine, Switch, bank_ids, mask_for, matches, proposals, winner
from .report import assess, make_report
from .run import Config, run_one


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
        selector = np.random.default_rng(np.random.SeedSequence([11,333])).choice(64,2,replace=False).tolist()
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
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        run_one(tmp_path/"full","random",11,Config(train=31,heldout=30),"cpu")


def test_stack_strict_freeze(monkeypatch, tmp_path):
    from . import run

    def flat(seed, n_train, n_holdout):
        def split(n):
            return Split(np.zeros(n,dtype=np.int64),np.zeros(n,dtype=np.int64),np.arange(n)%2)
        return {p:{"train":split(n_train),"guard":split(n_holdout//3),
                   "test":split(n_holdout-n_holdout//3)} for p in PHASES}
    monkeypatch.setattr(run,"generate",flat)
    state = run_one(tmp_path,"stack",11,Config(train=60,heldout=30,log_every=10,plateau=1),"cpu")
    assert state["frozen"] == [0,1,2,3,4]
    assert state["layer"] == 5
    assert not state["switches"]
    assert state["first90"]["A"]["phase_switches"] == 0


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
