"""Deep parity cannot replace exact recovery, coverage, RSS or cycle checks."""
from copy import deepcopy

import pytest

from verify_deep_adapt import assess, CYCLES


def evidence():
    def probe(n):
        return dict(head=str(n), step=8*n, cursor=1024*n, state_sha256=str(n),
                    bpb=2.+n, logits_sha256=str(n), model_sha256=str(n))

    def read(n):
        return dict(peak_rss_bytes=100, probe=probe(n))

    rows, rollbacks = [], []
    for n in range(1, CYCLES+1):
        arm = dict(**read(n), seed=1200+n, gradients=[48]*8, guarded=True,
                   local_bpb=1., train_sha256="train")
        reference = dict(**deepcopy(arm), source=dict(train_sha256="train"), state_sha256=str(n))
        rows.append(dict(session=n, learn=dict(**arm, wall_s=14.3),
                         reference=reference, reload=read(n)))
        rollbacks.insert(0, dict(session=n-1, swap=read(n-1), reopen=read(n-1)))
    return rows, read(0), rollbacks


def test_deep_thresholds_and_worst_cycle():
    rows, base, rollbacks = evidence()
    rows[0]["reload"]["peak_rss_bytes"] = 2_500_000_000
    assert assess(rows, base, rollbacks)["passed"]
    rollbacks[0]["swap"]["peak_rss_bytes"] = 2_500_000_001
    rows[1]["learn"].update(wall_s=14.31, host_noisy=True, steal_pct=6.)
    gates = assess(rows, base, rollbacks)["gates"]
    assert not gates["cycle"] and not gates["rss"]


def test_deep_gap_each_window_and_exact_restart():
    rows, base, rollbacks = evidence()
    rows[0]["learn"]["local_bpb"] += .00051
    rows[1]["reference"]["probe"]["bpb"] += .00051
    rows[2]["learn"]["guarded"] = False
    rows[0]["reload"]["probe"]["logits_sha256"] = "changed"
    rollbacks[-1]["reopen"]["probe"]["bpb"] += 1e-10
    result = assess(rows, base, rollbacks)
    assert result["reload_max_bpb_gap"] == 0 < result["rollback_max_bpb_gap"]
    assert {k for k, ok in result["gates"].items() if not ok} == {
        "single_cycle", "multi_cycle", "guarded", "reload", "rollback"}


def test_deep_incomplete_evidence_rejected():
    rows, base, rollbacks = evidence()
    with pytest.raises(ValueError, match="missing"):
        assess(rows, base, rollbacks[:-1])
    rows[0]["learn"]["gradients"][3] = 47
    with pytest.raises(ValueError, match="coverage"):
        assess(rows, base, rollbacks)
