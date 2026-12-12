"""The gate must reject even very favorable effects on a weak baseline."""
from hashlib import sha256

import pytest

from training.experiments.k27 import ARMS, SEED, replay
from training.experiments.k27.decision import decide


@pytest.fixture
def evidence(monkeypatch):
    # Only policy mechanics are needed for these artificial receipt mutations.
    monkeypatch.setattr(replay, "fingerprint", lambda row, **_: int.from_bytes(sha256(row).digest()[:8]))
    sessions = [bytes([i % 256]) * (769 if i else 1025) for i in range(400)]
    panels = [bytes([i]) * (256 * 129) for i in range(5)]
    pair = {}
    for arm in ARMS:
        policy = replay.Replay(arm, SEED)
        rows = []
        for i, s in enumerate(sessions):
            slots, old = policy.session(s, lambda _: None)
            row = dict(slots=slots, step=(i+1)*8, seen=policy.seen, replay_targets=128*len(old),
                       replay_sha=sha256(b"".join(old)).hexdigest(), cycle_ns=100_000_000,
                       train_ns=80_000_000, peak_bytes=500_000, cpu_ns=90_000_000, snapshot_bytes=1000)
            if (i+1) % 80 == 0:
                row["bpb"] = [4.0] * 5
            rows.append(row)
        rows[-1]["bpb"][0] = 4.03 if arm == "reservoir" else 3.9
        pair[arm] = dict(arm=arm, seed=SEED, initial=[8.] * 5, sessions=rows,
                         fresh_sha=sha256(b"".join(sessions)).hexdigest(),
                         panels_sha=sha256(b"".join(panels)).hexdigest(), panel_targets=32768)
    return pair, sessions, panels


@pytest.mark.parametrize("stock_final", [3.99, 4.0, 4.029999999])
def test_weak_stock_overrides_apparent_win(evidence, stock_final):
    evidence[0]["reservoir"]["sessions"][-1]["bpb"][0] = stock_final
    verdict = decide(*evidence)
    assert verdict["retention_delta_bpb"] > 0
    assert not verdict["valid"] and verdict["action"] == "DROP" and "0.030" in verdict["reason"]


@pytest.mark.parametrize("final,ms,verdict", [(3.9, 115, "KEEP"), (3.9, 116, "DROP"),
                                             (4.03, 100, "DROP"), (4.2, 90, "DROP")])
def test_exact_floor_and_latency_boundary(evidence, final, ms, verdict):
    rows = evidence[0]["simhash"]["sessions"]
    for row in rows:
        row["cycle_ns"] = ms * 1_000_000
    rows[-1]["bpb"][0] = final
    result = decide(*evidence)
    assert result["valid"] and result["action"] == verdict
    assert result["retention_delta_bpb"] == pytest.approx(4.03 - final)


def test_delta_uses_each_arms_own_acquisition(evidence):
    evidence[0]["simhash"]["sessions"][79]["bpb"][0] = 3.5
    verdict = decide(*evidence)
    assert verdict["retention_delta_bpb"] == pytest.approx(.03 - .4)
    assert verdict["action"] == "DROP"


@pytest.mark.parametrize("patch", [
    dict(replay_targets=128), dict(replay_sha="bad"), dict(slots=[0, 0]), dict(seen=1),
    dict(step=8), dict(peak_bytes=0), dict(train_ns=-1), dict(cycle_ns=float("inf")),
    dict(bpb=[float("nan")] * 5), dict(bpb=[]),
])
def test_bad_receipt_invalid(evidence, patch):
    evidence[0]["simhash"]["sessions"][-1].update(patch)
    result = decide(*evidence)
    assert not result["valid"] and result["action"] == "DROP"


@pytest.mark.parametrize("issue", ["missing", "extra", "short", "seed", "panel", "fresh", "unlearned"])
def test_unpaired_or_incomplete_invalid(evidence, issue):
    pair = evidence[0]
    stock = pair["reservoir"]
    if issue == "missing":
        del pair["reservoir"]
    elif issue == "extra":
        pair["sham"] = stock
    elif issue == "short":
        for arm in ARMS:
            del pair[arm]["sessions"][100:]
    elif issue == "seed":
        stock["seed"] += 1
    elif issue == "panel":
        stock["panels_sha"] = "bad"
    elif issue == "fresh":
        stock["fresh_sha"] = "bad"
    else:
        for arm in ARMS:
            pair[arm]["initial"][0] = 4.0
    result = decide(*evidence)
    assert not result["valid"] and result["action"] == "DROP"


def test_tail_cannot_hide_cost_in_median(evidence):
    for row in evidence[0]["simhash"]["sessions"][:150]:
        row["cycle_ns"] *= 2
    result = decide(*evidence)
    assert result["latency_ratio"] == 1
    assert result["cycle_total_ratio"] == 1.375
    assert result["action"] == "DROP"
