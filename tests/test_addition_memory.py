"""Pre-run invariants of the isolated binary-stream experiment."""
from dataclasses import replace
import random

import numpy as np
import pytest

from training.experiments import addition_memory as m


def state():
    return m.PredictionState(), m.TrainingState(m.Ledger(5))


def test_dose_telemetry_flipped_and_threshold_noop():
    p, t = state()
    new, log = m.update(p, t, 3, 1, 0)
    assert log["outcome"] == "flipped"
    assert log["requested_dose"] == log["realised_net_votes"] == 1
    assert m.predict(3, new) == 1
    unchanged, noop = m.update(new, t, 3, 1, 0)
    assert unchanged == new
    assert noop["outcome"] == "threshold_noop"
    assert noop["requested_dose"] == noop["realised_net_votes"] == 0


def test_aborted_cap_commits_zero_even_after_trial_mute():
    p, t = state()
    switches = tuple(m.Switch(i, m.pattern(3, 3), 1) for i in range(3))
    p = m.PredictionState(frozen=switches[:1], provisional=switches[1:])
    t.next_id = 3
    t.ledger.append(3, 1, 3, 0)
    t.ledger.append(7, -1, 3, 0)
    before = t.ledger.margin[:2].copy()
    new, log = m.update(p, t, 3, -1, 0, cap=2)
    assert log["outcome"] == "cap_exceeded"
    assert log["requested_dose"] == 4
    assert log["realised_net_votes"] == 0
    assert new == p and not new.mutes and not t.pool and t.next_id == 3
    assert np.array_equal(t.ledger.margin[:2], before)


def test_guard_rejection_and_quarantine():
    p, t = state()
    # A zero-score negative is correct under the tie convention and protected.
    t.ledger.append(3, -1, 0, 0)
    for expected in ("headroom_rejected", "headroom_rejected", "quarantined"):
        unchanged, log = m.update(p, t, 3, 1, 1)
        assert unchanged == p
        assert log["outcome"] == expected
        assert log["realised_net_votes"] == 0
    assert t.ledger.margin[0] == 0


def test_threshold_nonfiring_trial_is_atomic(monkeypatch):
    p, t = state()
    # A deliberately non-firing candidate exercises the defensive no-op path.
    monkeypatch.setattr(m, "tighten", lambda *args: (m.pattern(3, 0), 0))
    new, log = m.update(p, t, 3, 1, 0)
    assert new == p and not t.pool
    assert log["outcome"] == "threshold_noop"
    assert log["requested_dose"] == 1 and log["realised_net_votes"] == 0


def test_pure_prediction_fuzz_training_state_mutation():
    rng = random.Random(113)
    pair = m.Link(m.pattern(3, 3))
    p = m.PredictionState(
        frozen=(m.Switch(0, m.pattern(3, 3), 1, pair),
                m.Switch(1, m.pattern(12, 4), -1)),
        provisional=(m.Switch(2, m.pattern(48, 16), 1),),
        mutes=(m.Mute(0, m.pattern(4, 4)),), links=(pair,))
    xs = [rng.getrandbits(64) for _ in range(500)] + list(range(64))
    expected = np.asarray([m.predict(x, p) for x in xs], dtype=np.int32)
    t = m.TrainingState(m.Ledger(13, 32))
    for _ in range(50):
        t.event = rng.randrange(1000)
        t.phase = rng.randrange(2)
        t.error = bool(rng.randrange(2))
        t.emotion = rng.randrange(-1000, 1000)
        t.next_id = rng.randrange(10000)
        t.pool = [m.Probation(p.provisional, rng.getrandbits(64), t.event,
                             {rng.getrandbits(64): bool(rng.randrange(2))})]
        t.ledger.append(rng.getrandbits(64), rng.choice((-1, 1)), rng.randrange(-10, 10), t.phase)
        t.ledger.margin[:] = rng.randrange(-1000, 1000)
        t.ledger.y[:] = rng.choice((-1, 1))
        t.ledger.x[:] = rng.getrandbits(64)
        t.quarantine = {rng.getrandbits(64): (rng.randrange(10), rng.randrange(10))}
        t.history_x = [rng.getrandbits(64) for _ in range(10)]
        t.history_y = [rng.choice((-1, 1)) for _ in range(10)]
        t.minted_inputs = {rng.randrange(20): rng.getrandbits(64)}
        t.frozen_count = rng.randrange(10000)
        actual = np.asarray([m.predict(x, p) for x in xs], dtype=np.int32)
        assert actual.tobytes() == expected.tobytes()
        assert m.BlindScorer(xs).scores(p).tobytes() == expected.tobytes()
    with pytest.raises(TypeError):
        m.predict(3, t)
    with pytest.raises(TypeError):
        m.predict(3, p, t)


def test_bitset_reach_headroom_and_live_margin():
    p, t = state()
    for x in range(16):
        t.ledger.append(x, (-1 if x & 1 else 1), -2 if x & 1 else 2, x % 2)
    reach = t.ledger.reach(m.pattern(5, 5))
    assert list(t.ledger.indices(reach)) == [5, 7, 13, 15]
    assert t.ledger.headroom(reach, 1) == 1
    t.ledger.delta(reach, 1)
    assert t.ledger.headroom(reach, 1) == 0


def test_retention_balances_phases_and_labels_and_preserves_packed_reach():
    l = m.Ledger(0, capacity=20)
    for x in range(80):
        y = 1 if x % 2 else -1
        l.append(x, y, y * (1 + x % 5), (x // 2) % 2)
    assert l.n == 20
    assert set(zip(l.phase[:l.n], l.y[:l.n])) == {(0, -1), (0, 1), (1, -1), (1, 1)}
    assert list(l.indices(l.reach(m.pattern(3, 3)))) == [
        i for i, x in enumerate(l.x[:l.n]) if int(x) & 3 == 3]


def test_probation_expiry_reverses_live_margin():
    p, t = state()
    p, _ = m.update(p, t, 3, 1, 0)
    assert p.provisional
    # Repeated mint input is not a fresh distinct hit.
    for _ in range(m.TTL):
        p, _ = m.update(p, t, 3, 1, 0, cap=0)
    assert not p.provisional and not p.frozen
    assert t.expired_count == 1
    assert np.all(t.ledger.margin[:t.ledger.n] == 0)


def test_determinism_and_blind_probe_accounting():
    a = m.run_arm(7, "full", events=110, heldout=100, probes=100)
    b = m.run_arm(7, "full", events=110, heldout=100, probes=100)
    assert m.canonical(a["event_log"]) == m.canonical(b["event_log"])
    assert a["event_log_sha256"] == b["event_log_sha256"]
    assert a["probe_correct_curve"][-1] == a["probe_correct_curve"][0] - a["probe_c2w"] + a["probe_w2c"]
    bank = {row["x"] for row in a["probe_bank"]}
    assert not bank.intersection(row["x"] for row in a["event_log"])
    assert len(a["b_curve"]) == 111
    assert len(a["rare_margin_trajectory"]) == 111


def test_link_gate_contrast_and_true_lift():
    _, t = state()
    # Perfect conjunction; both individual wires have precision 1/2.
    t.history_x = [0, 1, 2, 3] * 20
    t.history_y = [-1, -1, -1, 1] * 20
    assert m.link_gate(t, m.pattern(3, 3), 1)
    assert not m.link_gate(t, m.pattern(5, 1), 1)
    t.history_x = [3] * 90 + [1] * 5 + [2] * 5
    t.history_y = [1] * 90 + [-1] * 10
    assert not m.link_gate(t, m.pattern(3, 3), 1)


def test_event_receipt_replays_scores_and_blind_probe_transitions():
    r = m.run_arm(2, "full", events=120, heldout=100, probes=100)
    p = m.PredictionState()
    bank = [(int(row["x"], 16), row["label"]) for row in r["probe_bank"]]

    def switch(raw):
        link = m.Link(m.Pattern(**raw["link"]["pair"])) if raw["link"] else None
        return m.Switch(raw["id"], m.Pattern(**raw["scope"]), raw["vote"], link)

    for event in r["event_log"]:
        x = int(event["x"], 16)
        assert m.predict(x, p) == event["before"]
        old = [(m.predict(a, p) > 0) == (b == 1) for a, b in bank]
        for change in event["lifecycle"]:
            p = replace(p, provisional=tuple(s for s in p.provisional if s.id not in change["ids"]),
                        frozen=p.frozen + tuple(switch(s) for s in change["switches"]))
        assert m.predict(x, p) == event["repair_before"]
        new = tuple(switch(s) for s in event["committed_switches"])
        gates = tuple(m.Mute(g["target"], m.Pattern(**g["scope"])) for g in event["committed_mutes"])
        additions = tuple(dict.fromkeys(s.link for s in new if s.link and s.link not in p.links))
        p = replace(p, provisional=p.provisional + new, mutes=p.mutes + gates, links=p.links + additions)
        assert m.predict(x, p) == event["after"]
        assert event["realised_net_votes"] == event["label"] * (event["after"] - event["repair_before"])
        assert event["ledger_correct_to_wrong_commit"] == 0
        if event["phase"] == 1:
            now = [(m.predict(a, p) > 0) == (b == 1) for a, b in bank]
            assert sum(a and not b for a, b in zip(old, now)) == event["probe_c2w"]
            assert sum(not a and b for a, b in zip(old, now)) == event["probe_w2c"]
