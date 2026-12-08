"""Mechanics only: tiny fixtures, never run the canonical grid."""
from copy import deepcopy
from dataclasses import asdict
from itertools import product

import pytest
import torch

from training.experiments.switch_org.machine import Switch, winner
from training.experiments.switch_org.run import SEEDS
from training.experiments.scale_tests import freeze, probation, retirement, report
from training.experiments.scale_tests.run import Config, SMOKE, VERSION, run_seed


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)


def test_provisional_votes_and_independent_window():
    s = Switch(1, 1, 1, 0, "initial")
    m = probation.ProbationMachine([0, 1], [0, 1], "evidence", 3, 2, 1)
    assert m.admit(s, 0)
    assert winner(m.votes).tolist() == [0, 1]  # still provisional
    assert not m.admit(s, 0)  # pending reserves capacity
    m.observe(0, 1, 1)  # birth row cannot count
    m.observe(1, 1, 0)
    m.observe(2, 0, 1)  # no firing, no evidence
    assert len(m.pending) == 1
    m.observe(3, 1, 0)
    assert not m.pending and m.rejected == 1 and m.active == 0
    assert m.switches == [s]  # append-only history preserved
    assert winner(m.votes).tolist() == [0, 0]
    assert m.admit(s, 3)
    for t in (4, 5, 6):
        m.observe(t, 1, 1)
    assert m.graduated == 1 and m.active == 1 and not m.pending
    assert winner(m.votes).tolist() == [0, 1]


def test_sham_waits_same_window_but_ignores_evidence():
    s = Switch(1, 1, 1, 0, "initial")
    m = probation.ProbationMachine([1], [1], "sham", 3, 2, 1)
    m.admit(s, 0)
    for t in (1, 2):
        m.observe(t, 1, 0)
    assert m.graduated == 0 and len(m.pending) == 1
    m.observe(3, 1, 0)
    assert m.graduated == 1 and not m.pending and winner(m.votes).item() == 1


def test_stream_rare_rules_disappear_and_return():
    xs, phases = probation.generate(11, SMOKE.initial, SMOKE.gap, SMOKE.returns, SMOKE.retention)
    n = len(phases)
    for offset in (0, n):
        assert not any(probation.truth(int(xs[offset+i]))[0].startswith("rare")
                       for i,p in enumerate(phases) if p == "gap")
    assert {probation.truth(int(xs[i]))[0] for i,p in enumerate(phases) if p == "return"} >= set(probation.RULES[4:])
    # Overlapping rule priority is explicit and deterministic.
    assert probation.truth(0b1110) == ("overlap-b", 0)
    assert probation.truth(0b11110000) == ("rare-b", 0)


def test_freeze_exact_reachability_and_budget():
    rs = {r["configuration"]: r for r in freeze.run(11, SMOKE)}
    for v in rs.values():
        assert v["phase1_accuracy"] == 1
        assert v["raw_pair"][0] ^ v["raw_pair"][1] == 1 << v["designated"]
    assert rs["frozen_no_bypass"]["status"] == "UNREACHABLE"
    assert rs["frozen_no_bypass"]["remaining"] > 0
    assert rs["frozen_live_bypass"]["cost"] == 1
    assert rs["frozen_all_paths"]["status"] == "UNREACHABLE"
    assert rs["reachable_over_budget"]["status"] == "OVER_BUDGET"
    assert rs["reachable_over_budget"]["cost"] == 1


@pytest.mark.parametrize("margins", list(product(range(-2, 3), repeat=2)))
def test_minimal_cost_matches_small_bfs(margins):
    # Independent brute force over every possible per-step vote effect.
    for xs, wires in (([0, 1], [0, 1]), ([0, 1], [1]), ([0, 1], [0]), ([0, 1], [])):
        effects = set()
        for w in wires:
            for bit, sign in product((0,1), (-1,1)):
                effects.add(tuple(sign * int((x >> w & 1) == bit) for x in xs))
        states = {margins}
        optimal = None
        for n in range(7):
            if any(a <= 0 and b >= 1 for a,b in states):
                optimal = n
                break
            states = {(a+u,b+v) for a,b in states for u,v in effects}
        witness = freeze.separation(margins, xs, wires)
        assert (len(witness) if witness is not None else None) == optimal


def test_slots_protect_references_until_dependents_gone():
    V = retirement.Version
    W = 1 << retirement.RAW
    v = [V(Switch(1, 1, 0, 0, "initial"), True), V(Switch(W, W, 1, 0, "initial"))]
    m = retirement.Slots(v, "dependency_preserving", 4)
    assert m.dependents(0) == [1]
    assert m.recycle(2, 1, 5) == 1  # trunk still has a dependent
    assert m.dependents(0) == []
    assert m.recycle(4, 1, 6) == 0  # now can recycle
    assert len(m.live) == 2 and len(m.events) == 4
    assert m.events[0][2] == v[0]  # old version unchanged


def test_read_only_first_return_and_actual_blocking():
    vs, rare, _, _, _, _ = retirement.fixture(11, SMOKE)
    m = retirement.Slots(vs, "recent_hit", SMOKE.idle)
    before = (m.last_hit[:], m.live[:], m.events[:])
    assert m.evaluate(rare)[0] == [1]*len(rare)
    assert before == (m.last_hit, m.live, m.events)
    a,b = [retirement.run(11, SMOKE, arm) for arm in retirement.ARMS]
    assert a["trunk_recycled"] and not b["trunk_recycled"]
    assert a["accuracy"] < b["accuracy"] and a["live"] == b["live"] == SMOKE.capacity
    a,b = [retirement.run(11, SMOKE, arm, True) for arm in retirement.ARMS]
    assert a["blocked"] < b["blocked"] and b["attempts"] > 0


@pytest.fixture(scope="module")
def small_result():
    return {"version": VERSION, "config": asdict(SMOKE), "smoke": True, "seeds": [run_seed(11, SMOKE)]}


def test_paired_streams_and_report_smoke(small_result):
    assert report.validate(small_result) is False
    r = small_result["seeds"][0]
    for noise, arms in r["T1"].items():
        assert len({v["label_digest"] for v in arms.values()}) == 1
        assert arms["immediate"]["accuracy"] == arms["sham"]["accuracy"]
        assert all((v["flips"] == 0) == (noise == "0.0") for v in arms.values())
        assert all(v["appends"] == v["graduated"] + v["rejected"] + v["pending"] for v in arms.values())
    content = report.render(small_result)
    assert "SMOKE — NOT EVIDENCE" in content
    assert content.count("PENDING — NOT EVIDENCE") == 4
    assert "**KILL" not in content and "**CLEAR" not in content
    assert content.rfind("## Disclaimer") > content.find("## T3")
    bad = deepcopy(small_result)
    bad["seeds"][0]["T1"]["0.1"]["sham"]["label_digest"] = "different"
    with pytest.raises(ValueError, match="Unpaired"):
        report.validate(bad)


def test_kill_line_logic_with_fake_metrics_only(small_result):
    # No actual canonical run: replicate tiny result structure as a synthetic
    # report fixture and overwrite the relevant scores with controlled values.
    fake = {"version": VERSION, "config": asdict(Config()), "smoke": False, "seeds": []}
    for seed in SEEDS:
        row = deepcopy(small_result["seeds"][0]); row["seed"] = seed
        for noise in ("0.0", "0.1"):
            for arm in probation.ARMS:
                row["T1"][noise][arm]["accuracy"] = .5
        row["T1"]["0.1"]["evidence"]["accuracy"] = .52
        fake["seeds"].append(row)
    assert "Evidence probation: CLEAR" in report.render(fake)
    fake["seeds"][0]["T1"]["0.0"]["evidence"]["accuracy"] = .49
    assert "Evidence probation: KILL" in report.render(fake)
    fake["seeds"][0]["T1"]["0.0"]["evidence"]["accuracy"] = .5
    for row in fake["seeds"]:
        row["T1"]["0.1"]["sham"]["accuracy"] = .52
    assert "Evidence probation: KILL" in report.render(fake)
    assert "Unconditional per-wire freeze: KILL" in report.render(fake)
    assert "Recent-hit retirement: KILL" in report.render(fake)
    assert "Dependency-preserving retirement: KILL" in report.render(fake)
    assert report.interval([.01]*5) == (.01, .01)
