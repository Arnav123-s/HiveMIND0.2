"""Exercise the real update rule and two-lane packing without a screen."""
import os
from types import SimpleNamespace

import pytest
import torch

from training.experiments.k20b import lanes, pilot
from training.experiments.k20b.measure import digest
from training.experiments.k20b.model import start, update
from training.experiments.k20c import audit, panels, worker


@torch.no_grad()
def test_fixed_self_match_copies_following_value():
    # A repeated four-byte history must point at the following byte of
    # the first occurrence, via the actual reader rather than a mock.
    x = torch.tensor([[1, 2, 3, 4, 5, 9, 1, 2, 3, 4]])
    for seed in (17, 977):
        model, tr = start(seed, True)
        trace = worker.SwitchTrace(model, tr, fixed=True)
        assert torch.equal(trace.initial, torch.eye(128, dtype=torch.uint8))
        q, v = model.features(x)
        assert torch.equal(q[0, -1], q[0, 3])
        scores = q[0, :-1] @ q[0, -1]
        assert scores.argmax().item() == 3
        assert scores[3].item() == pytest.approx(1.)
        assert v[0, 4].norm() > 0
        torch.testing.assert_close(model.read(x)[0, -1], v[0, 4], atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not os.environ.get("K13_ARCHIVE"), reason="K13_ARCHIVE required for full preflight")
def test_fixed_zero_updates_full_run():
    # Training only. Reconcile every flip and check the installed matrix,
    # both physical row parameters and Adam exclusion independently.
    train, _ = panels.load_data(os.environ["K13_ARCHIVE"], pilot.PILOT_SEED)
    model, tr = start(pilot.PILOT_SEED, True)
    _, matched = start(pilot.PILOT_SEED, True)
    trace = worker.SwitchTrace(model, tr, fixed=True)
    initial = torch.eye(128, dtype=torch.uint8)
    alpha, beta = matched.alpha[-1].detach().clone(), matched.beta[-1].detach().clone()
    weight = alpha[:, None] * initial + beta[:, None]
    assert torch.equal(tr.bits[-1], initial)
    assert torch.equal(model.memory.weight, weight)
    assert all(p is not tr.alpha[-1] and p is not tr.beta[-1]
               for group in tr.opt.param_groups for p in group["params"])
    backbone_flips = 0
    for role in "AB":
        for w in train[role][:pilot.UPDATES]:
            before = [bits.clone() for bits in tr.bits[:-1]]
            update(model, tr, w, tr.step_n)
            trace.observe(tr)
            assert tr.eta_mult[-1] == 0 and torch.equal(initial, tr.bits[-1])
            assert torch.equal(tr.alpha[-1], alpha) and torch.equal(tr.beta[-1], beta)
            assert torch.equal(model.memory.weight, weight)
            backbone_flips += sum(int(torch.count_nonzero(a != b))
                                  for a, b in zip(before, tr.bits[:-1], strict=True))
            assert tr.flips == backbone_flips
    receipt = trace.receipt(tr)
    assert tr.step_n == tr.opt.steps == worker.STEPS == 256 and backbone_flips > 0
    assert receipt["head_updates"] == receipt["scale_updates"] == 0
    assert receipt["head_updates_by_step"] == [0] * 256
    assert receipt["scale_updates_by_step"] == [[0, 0]] * 256
    assert receipt["initial_head_bits"] == receipt["final_head_bits"] == worker.FIXED_BITS
    assert receipt["initial_scales"] == receipt["final_scales"] == digest(alpha, beta)
    assert receipt["alpha_changed"] == receipt["beta_changed"] == 0
    print(f"Fixed head, 256 steps, 0 switches, 0 alpha, 0 beta, {backbone_flips} backbone flips")


@pytest.mark.parametrize("field", ["bits", "alpha", "beta"])
@torch.no_grad()
def test_intermediate_movement_raises_immediately(field):
    model, tr = start(17, True)
    trace = worker.SwitchTrace(model, tr, fixed=True)
    getattr(tr, field)[-1].view(-1)[1] += 1
    with pytest.raises(RuntimeError, match="fixed"):
        trace.observe(tr)


def test_no_diagnostic_passes_in_screen(monkeypatch):
    held = {role: torch.zeros(96, 513, dtype=torch.long) for role in "ABC"}
    calls = []
    model = SimpleNamespace(span=None)

    def record(m, rows):
        assert m is model
        calls.append((m.span, len(rows)))
        return [3.]*len(rows)

    monkeypatch.setattr(pilot, "score", record)
    monkeypatch.setattr(pilot, "intervene", lambda *_: pytest.fail("unexpected intervention"))
    monkeypatch.setattr(worker, "FarShuffle", lambda *_: pytest.fail("unexpected shuffle"))
    for arm, expected in (("bare", [(None, 192)]),
                          ("fixed", [(0, 96), (None, 192)]),
                          ("trained", [(0, 96), (None, 192), (128, 192)])):
        calls.clear()
        result = dict(a_after_b=[3.]*96, pilot=False)
        worker.score_final(model, arm, held, result)
        assert calls == expected and model.span is None
        assert ("distant_off" in result) == (arm == "trained")
        assert "shuffled" not in result and "ablation" not in result


def test_failed_score_restores_span(monkeypatch):
    model = SimpleNamespace(span=None)
    monkeypatch.setattr(pilot, "score", lambda *_: 1/0)
    with pytest.raises(ZeroDivisionError):
        worker.score_span(model, [], 0)
    assert model.span is None


def test_posthoc_audit(tmp_path, monkeypatch):
    # A tiny synthetic checkpoint avoids any real held-out scoring.
    batch = torch.arange(1026).view(2, 513) % 251
    held = {role: batch for role in "ABC"}
    monkeypatch.setattr(panels, "load_data", lambda *_: ({"A": [batch]}, held))
    model, tr = start(17, True)
    trace = worker.SwitchTrace(model, tr, fixed=True)
    arm = dict(seed=17, arm="fixed", pilot=False, final_bits=digest(*tr.bits),
               panels=digest(*held.values()), a_after_b=pilot.score(model, batch), **trace.receipt(tr))
    worker.score_final(model, "fixed", held, arm)
    arm["snapshot"] = audit.save(tmp_path, arm, tr, trace.initial)
    d = audit.replay(tmp_path, arm, None)["ablation"]
    assert d["trained"] == arm["b_c"] == d["reset"]
    assert all(len(d[k]) == 4 for k in ("off", "trained_near", "trained_far_shuffle", "rotated",
                                        "rotated_near", "reset_near", "reset_far_shuffle"))
    arm["snapshot"] = "0"*64
    with pytest.raises(ValueError, match="snapshot"):
        audit.replay(tmp_path, arm, None)


def test_schedule_exact_coverage():
    local = list(worker.schedule(True))
    assert local == [(0, [(977, "bare"), (977, "trained")]), (0, [(977, "fixed")])]
    schedule = list(worker.schedule(False))
    assert len(schedule) == 48 and all(len(jobs) == 2 for _, jobs in schedule)
    assert sorted(job for _, jobs in schedule for job in jobs) == [
        (23001 + i*10, arm) for i in range(32) for arm in worker.ARMS]
    assert all(jobs[0][0] == jobs[1][0] for _, jobs in schedule if jobs[0][1] == "bare")
    assert set(panels.SEEDS).isdisjoint((*pilot.SEEDS, pilot.PILOT_SEED))


class Peer:
    def __init__(self):
        self.waits = 0

    def wait(self):
        self.waits += 1


def test_pilot_passive_peer():
    peer = Peer()
    args = dict(jobs=[(977, "fixed")], pilot=True)
    assert worker.worker(977, True, peer, args) == {"arm": "idle"}
    assert peer.waits == 387
    with pytest.raises(ValueError, match="incomplete"):
        worker.worker(23001, True, peer, dict(jobs=[(23001, "fixed")], pilot=False))


def test_two_physical_cores_with_smt(monkeypatch):
    topology = {i: dict(physical_core=[0, i % 2], l2=str(i % 2)) for i in range(4)}
    monkeypatch.setattr(lanes, "_cores", lambda: topology)
    assert lanes.choose_cpus() == (0, 1)
