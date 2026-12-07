"""Redesigned link-specific invariants, independent of the full empirical grid."""
import numpy as np
from dataclasses import replace

from training.experiments import addition_memory as m
from training.experiments import addition_memory_links as r


def sw(i, mask, value, vote=1):
    return m.Switch(i, m.pattern(mask, value), vote)


def test_exact_all_patterns_both_totals_and_suffix():
    a, b = sw(0, 1, 1), sw(1, 2, 2, -1)
    implied = sw(2, 3, 3)
    contradicted = sw(3, 1, 0)
    free = sw(4, 4, 4, -1)
    provisional = sw(5, 3, 3)
    p = m.PredictionState(frozen=(a,b,implied,contradicted,free), provisional=(provisional,))
    l = r.build_shortcut(p,a,b)
    assert l.n0 == 6 and l.tally == (1,3) and set(l.skip) == {0,1,2,3,5}
    xs = list(range(16))
    sc = r.Tallies(xs)
    np.testing.assert_array_equal(sc.score(p),sc.score(p,l))
    # Frozen migration has no effect; new votes after cutoff are evaluated.
    new = replace(p,frozen=p.frozen+(provisional,sw(6,3,3,-1)),provisional=())
    np.testing.assert_array_equal(sc.score(new),sc.score(new,l))
    # Expiry or a new gate invalidates a pre-summed tally, forcing exact fallback.
    expired = replace(p,provisional=())
    muted = replace(p,mutes=(m.Mute(a.id,m.pattern(3,3)),))
    for state in (expired,muted):
        assert not r.valid_shortcut(state,l,r.gate_map(state))
        np.testing.assert_array_equal(sc.score(state),sc.score(state,l))


def test_exact_with_baseline_mutes():
    a,b,c = sw(0,1,1),sw(1,2,2),sw(2,3,3,-1)
    p = m.PredictionState(frozen=(a,b,c),mutes=(m.Mute(c.id,m.pattern(4,4)),))
    l = r.build_shortcut(p,a,b)
    assert c.id not in l.skip
    sc = r.Tallies(range(16))
    np.testing.assert_array_equal(sc.score(p),sc.score(p,l))


def test_tie_locked_guard_preserves_strict_winner_and_correct_ties():
    pol = r.Policy("tie_locked")
    pol.links = [r.Pair(0,1,m.pattern(1,1),1)]
    xs = np.array([1,1,1],np.uint64)
    np.testing.assert_array_equal(pol.winners(xs,np.array([-1,0,1])),[-1,1,1])
    np.testing.assert_array_equal(pol.winners(xs,np.array([-1,0,1]),off=True),[-1,-1,1])
    ledger=m.Ledger(0)
    ledger.append(1,-1,-1,0)
    p=m.PredictionState()
    assert not pol.guard(p,p,ledger,ledger.margin,np.zeros_like(ledger.margin))
    ledger=m.Ledger(0)
    ledger.append(1,1,0,0)
    assert not pol.guard(p,p,ledger,ledger.margin,np.full_like(ledger.margin,-1))


def test_muting_rejects_even_wrong_recorded_positive_and_no_double_clamp(monkeypatch):
    a,b=sw(0,1,1),sw(1,2,2,-1)
    p=m.PredictionState(frozen=(a,b))
    pol=r.Policy("muting")
    l=r.Pair(0,1,m.pattern(3,3),-1)
    monkeypatch.setattr(r,"options",lambda *args:[l])
    t=m.TrainingState(m.Ledger(0))
    t.ledger.append(3,1,0,0)  # already wrong, still blocks mute
    unchanged, added=pol.repair(p,t,3,-1,1)
    assert unchanged==p and not added and pol.rejections["zero_overlap"]==1
    t=m.TrainingState(m.Ledger(0))
    t.ledger.append(3,-1,0,0)
    changed,added=pol.repair(p,t,3,-1,1)
    assert added and m.predict(3,changed)==-1
    duplicate=replace(changed,mutes=changed.mutes+changed.mutes)
    assert m.predict(3,duplicate)==-1
    assert pol.off_state(changed)==p


def test_tie_link_real_predictive_lift_and_tied_ledger_gate():
    a,b=sw(0,1,1),sw(1,2,2,-1)
    p=m.PredictionState(frozen=(a,b))
    pol=r.Policy("tie_locked")
    t=m.TrainingState(m.Ledger(0))
    # Distinct inputs, 12 co-firing positive, 12 exclusive per parent negative.
    t.history_x=[(i<<2)|bits for bits in (3,1,2) for i in range(12)]
    t.history_y=[1]*12+[-1]*24
    x=3
    assert len(r.options(p,t,x,1))==1
    t.ledger.append(x,-1,0,0)
    _,links=pol.repair(p,t,x,1,0)
    assert not links and pol.rejections["tied_ledger"]==1
    t.ledger=m.Ledger(1)
    _,links=pol.repair(p,t,x,1,0)
    assert links and pol.winner(x,p,0)==1
    assert pol.winner(x,p,-1)==-1
