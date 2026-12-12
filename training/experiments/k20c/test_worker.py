"""Exercise the real update rule and the two-lane packing without a screen."""
import os

import pytest
import torch

from training.experiments.k20b import data, lanes, pilot
from training.experiments.k20b.model import start, update
from training.experiments.k20c import worker


@pytest.mark.skipif(not os.environ.get("K13_ARCHIVE"), reason="K13_ARCHIVE required for full preflight")
def test_frozen_zero_updates_full_run():
    # Training only. No pilot/screen scoring. Independently account for every
    # trainer flip from the backbone alone, even if a head bit were to revert.
    train, _ = data.load_data(os.environ["K13_ARCHIVE"], pilot=True)
    model, tr = start(pilot.PILOT_SEED, True)
    initial = tr.bits[-1].clone()
    trace = worker.SwitchTrace(model, tr, frozen=True)
    backbone_flips = 0
    for role in "AB":
        for w in train[role][:pilot.UPDATES]:
            before = [bits.clone() for bits in tr.bits[:-1]]
            update(model, tr, w, tr.step_n)
            trace.observe(tr)
            assert torch.equal(initial, tr.bits[-1])
            backbone_flips += sum(int(torch.count_nonzero(a != b))
                                  for a, b in zip(before, tr.bits[:-1], strict=True))
            assert tr.flips == backbone_flips
    receipt = trace.receipt(tr)
    assert tr.step_n == tr.opt.steps == worker.STEPS == 256
    assert receipt["head_updates"] == 0
    assert receipt["head_updates_by_step"] == [0] * 256
    assert receipt["initial_head_bits"] == receipt["final_head_bits"]
    assert min(receipt["alpha_changed"], receipt["beta_changed"], backbone_flips) > 0
    print(f"Frozen switches: 0 updates in 256 steps, {backbone_flips} backbone flips")


def test_intermediate_movement_raises_immediately():
    model, tr = start(17, True)
    trace = worker.SwitchTrace(model, tr, frozen=True)
    tr.bits[-1][0, 1] ^= 1
    with pytest.raises(RuntimeError, match="frozen switches"):
        trace.observe(tr)


def test_schedule_exact_coverage():
    local = list(worker.schedule(True))
    assert local == [(0, [(977, "bare"), (977, "trained")]), (0, [(977, "frozen")])]
    schedule = list(worker.schedule(False))
    assert len(schedule) == 48 and all(len(jobs) == 2 for _, jobs in schedule)
    assert sorted(job for _, jobs in schedule for job in jobs) == [
        (22001 + i*10, arm) for i in range(32) for arm in worker.ARMS]
    assert all(jobs[0][0] == jobs[1][0] for _, jobs in schedule if jobs[0][1] == "bare")


class Peer:
    def __init__(self):
        self.waits = 0

    def wait(self):
        self.waits += 1


def test_pilot_passive_peer():
    peer = Peer()
    args = dict(jobs=[(977, "frozen")], pilot=True)
    assert worker.worker(977, True, peer, args) == {"arm": "idle"}
    assert peer.waits == 387
    with pytest.raises(ValueError, match="incomplete"):
        worker.worker(22001, True, peer, dict(jobs=[(22001, "frozen")], pilot=False))


def test_two_physical_cores_with_smt(monkeypatch):
    topology = {i: dict(physical_core=[0, i % 2], l2=str(i % 2)) for i in range(4)}
    monkeypatch.setattr(lanes, "_cores", lambda: topology)
    assert lanes.choose_cpus() == (0, 1)
