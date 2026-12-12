"""Admission uses actual job deltas and the same constants on every host."""
from collections import Counter
import math
from types import SimpleNamespace

import pytest

from training.experiments.k25 import ARMS, SEEDS, order, meter, __main__ as runner


def inputs():
    arms = {c: dict(meter=dict(cpu_s=40.), update_cpu_s=32., first64_cpu_s=4.) for c in ARMS}
    row = dict(timing={c: dict(AB=100, B=40, forward=100, total=110) for c in ARMS},
               peak=dict.fromkeys(ARMS, 480000000))
    return row, arms, dict(cpu_s=80., wall_s=85.), dict(cpu_s=245., wall_s=260.)


def test_orders_balance_position_and_predecessor():
    rows = [order(s) for s in SEEDS]
    assert all(Counter(r) == Counter(ARMS) for r in rows)
    assert all(sorted(Counter(col).values()) == [2, 2, 2, 3, 3] for col in zip(*rows))
    counts = Counter(r[i:i+2] for r in rows for i in range(len(ARMS) - 1))
    assert set(counts) == {c + d for c in ARMS for d in ARMS if c != d}
    assert set(counts.values()) == {2, 3}


def test_projection_includes_setup_pilot_and_every_arm():
    p = runner.project(*inputs())
    assert p["eligible"] and p["local_margin_ok"]
    assert p["measured"] == dict(cpu_s=165., wall_s=175.)
    assert p["projected"]["cpu_s"] == pytest.approx(245 + 1.1 * 12 * 165 + 1)
    assert p["projected"]["wall_s"] == pytest.approx(260 + 1.1 * 12 * 175 + 1)
    assert p["projected"]["setup"] == 245
    for c in ARMS:
        assert p["projected"]["arm_" + c] == 54
    for k, v in p["headroom"].items():
        assert v == p["caps"][k] / p["projected"][k] and v > 2.2


@pytest.mark.parametrize("key", ["cpu_s", "wall_s", "setup", *("arm_" + c for c in ARMS)])
def test_no_budget_bypass(key):
    row, arms, start, stop = inputs()
    if key.startswith("arm_"):
        arms[key[-1]]["first64_cpu_s"] = 30
    elif key == "setup":
        stop["cpu_s"] = meter.SETUP_LIMIT
        start["cpu_s"] = stop["cpu_s"] - 165
    else:
        stop[key] = 1200
    p = runner.project(row, arms, start, stop)
    assert not p["eligible"] and key in p["blocked"] and not p["local_margin_ok"]


@pytest.mark.parametrize("key", ["total", "B", "AB", "forward"])
def test_pilot_latency_limits(key):
    row, arms, start, stop = inputs()
    row["timing"]["T"][key] *= 2
    p = runner.project(row, arms, start, stop)
    assert not p["eligible"] and p["blocked"] == [f"{key} exceeds 1.15x"]


@pytest.mark.parametrize("bad", [-1., 0., math.nan, math.inf, 33.])
def test_bad_first_block(bad):
    row, arms, start, stop = inputs()
    arms["H"]["first64_cpu_s"] = bad
    with pytest.raises(ValueError):
        runner.project(row, arms, start, stop)


def test_local_pilot_never_becomes_a_screen(monkeypatch, tmp_path):
    calls = []
    args = SimpleNamespace(mode="PILOT", prior_cpu_seconds=15., prior_wall_seconds=15.,
                           archive=tmp_path / "fixture", out=tmp_path)
    row, arms, start, stop = inputs()
    times = iter([start, stop, stop])
    monkeypatch.setattr(runner, "Meter", lambda *a: SimpleNamespace(
        totals=lambda: next(times), core=1, prior=15, prior_wall=15))
    monkeypatch.setattr(runner, "preflight", lambda *a: calls.append("preflight"))
    def seed(m, archive, out, s, *, pilot):
        calls.append((s, pilot))
        return row, arms
    monkeypatch.setattr(runner, "one_seed", seed)
    report = {}
    runner.execute(args, report)
    assert calls == ["preflight", (SEEDS[0], True)] and "decision" not in report


@pytest.mark.parametrize("failure", ["skipped", "missing", "failed"])
def test_cannot_claim_partial_preflight(monkeypatch, tmp_path, failure):
    text = "tests/test_k25_bank.py::test_case PASSED\n1 passed"
    log = text.replace(" PASSED", " " + failure) if failure != "missing" else "1 passed"
    mock = SimpleNamespace(run=lambda *a, **kw: (log, {}))
    monkeypatch.setattr(runner, "TESTS", tmp_path)
    monkeypatch.setattr(runner, "EXPECTED", {"bank": 1})
    (tmp_path / "test_k25_bank.py").touch()
    with pytest.raises(ValueError, match="preflight"):
        runner.preflight(mock, "archive", tmp_path)
