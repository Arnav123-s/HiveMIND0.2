"""Exercise the frozen K24 decision with complete synthetic paired screens."""
import math

import pytest

from training.experiments.k24 import stats


@pytest.fixture
def rows():
    return [dict(seed=seed, pilot=False, acquired=2000, lost=60,
                 gain_a=.05, gain_b=.05, forgetting=.030, tenfold=-.01,
                 effects=dict(stats.LINES),
                 peak=dict.fromkeys("STMRH", 400_000_000),
                 timing={c: dict(AB=2000, B=800, total=2200, forward=20) for c in "STMRH"})
            for seed in range(3101, 3113)]


def decide(rows, *, valid=True, **meter):
    job = dict(cpu_s=3000., peak_bytes=500_000_000, swap_bytes=0)
    return stats.decide(rows, job={**job, **meter}, valid=valid)


def test_locked_lines_and_inclusive_floors(rows):
    assert stats.RETENTION == dict(BA_S=.030, BA_M=.010, BA_R=.010, BA_H=.010,
                                   forgetting_S=.010, forgetting_R=.010,
                                   return32_R=.010, return32_H=.010, return32_S=.010,
                                   recovery_R=.005, recovery_H=.005, recovery_S=.005)
    assert stats.PLASTICITY == {
        f"{cell}_{metric}_{arm}": floor for arm in "SMRH" for cell in ("AA", "BB")
        for metric, floor in (("top1", -.005), ("bpb", -.020))}
    result = decide(rows)
    assert result["overall"] == "PASS" and result["tenfold_lower"] < 0
    for b in result["bounds"].values():
        assert b["upper"] == b["lower"] == b["floor"]


@pytest.mark.parametrize("line", stats.LINES)
def test_same_floor_for_pass_and_kill(rows, line):
    # One representable step below PASS must KILL given zero paired variance.
    below = math.nextafter(stats.LINES[line], -math.inf)
    for row in rows:
        row["effects"][line] = below
    result = decide(rows)
    family = "plasticity" if line in stats.PLASTICITY else "retention"
    assert result["overall"] == result[family] == "KILL"
    assert result["reasons"] == [line]


def test_only_the_kill_tail_is_corrected():
    b = stats.bounds([-1., 1.] * 6)
    assert b["se"] == pytest.approx(1 / math.sqrt(11))
    # Independent t(11) inverse survival values at .05 and .05/28.
    assert b["lower"] / b["se"] == pytest.approx(-1.795884818704044, abs=1e-12)
    assert b["upper"] / b["se"] == pytest.approx(3.688669571373638, abs=1e-12)


@pytest.mark.parametrize("line", ["return32_H", "recovery_H", "return32_S", "recovery_S"])
def test_beating_reset_alone_cannot_pass_relearning(rows, line):
    for row in rows:
        row["effects"].update(return32_R=.020, recovery_R=.010)
    assert decide(rows)["overall"] == "PASS"
    for row in rows:
        row["effects"][line] = 0.
    result = decide(rows)
    assert result["valid"] and result["overall"] == result["retention"] == "KILL"
    assert result["reasons"] == [line]


def test_forgetting_against_reset_is_gated_directly(rows):
    for row in rows:
        row["effects"].update(BA_R=.020, forgetting_R=0.)
    result = decide(rows)
    assert result["valid"] and result["overall"] == "KILL"
    assert result["reasons"] == ["forgetting_R"]


def test_uncertainty_on_b_or_reset_alone_blocks_pass(rows):
    for line in ("BB_bpb_H", "recovery_R"):
        rows[0]["effects"][line] -= .01
        result = decide(rows)
        b = result["bounds"][line]
        assert b["lower"] < b["floor"] < b["upper"]
        assert result["valid"] and result["overall"] == "INCONCLUSIVE"
        rows[0]["effects"][line] = b["floor"]


@pytest.mark.parametrize("invalid", [
    dict(acquired=127), dict(lost=59), dict(acquired=1000, lost=31), dict(lost=2001),
    dict(gain_a=.049), dict(gain_b=.049), dict(forgetting=.029), dict(pilot=True),
    dict(seed=3101), dict(effects={}), dict(tenfold=math.nan), dict(timing={}),
])
def test_invalid_last_seed_preempts_both_effect_and_cost_kills(rows, invalid):
    for row in rows:
        row["effects"]["BA_S"] = -1.
    rows[0]["peak"]["M"] = 10**10
    rows[-1].update(invalid)
    result = decide(rows)
    assert result["overall"] == "INCONCLUSIVE"
    assert not result["valid"] and not result["bounds"]


def test_integrity_and_job_invalidity(rows):
    for result in (decide(rows[:-1]), decide(rows, valid=False), decide(rows, swap_bytes=1),
                   decide(rows, cpu_s=3540), decide(rows, peak_bytes=0)):
        assert not result["valid"] and result["overall"] == "INCONCLUSIVE"


@pytest.mark.parametrize("clock", ["AB", "B", "total"])
def test_summed_training_clocks_to_one_ns(rows, clock):
    for row in rows:
        for key in ("AB", "B", "total"):
            row["timing"]["T"][key] = 115 * row["timing"]["S"][key] // 100
    assert decide(rows)["overall"] == "PASS"
    rows[0]["timing"]["T"][clock] += 1
    assert decide(rows)["overall"] == "KILL"
    rows[1]["timing"]["T"][clock] -= 1
    assert decide(rows)["overall"] == "PASS"


def test_peak_limits_and_control_charges(rows):
    peak = rows[0]["peak"]
    peak["H"] += 32 * 2**20
    assert decide(rows, peak_bytes=10**10 - 1)["overall"] == "PASS"
    assert decide(rows, peak_bytes=10**10)["cost"] == "KILL"
    peak["H"] += 1
    assert decide(rows)["cost"] == "KILL"
    peak.update(dict.fromkeys(peak, 10**10 - 1))
    assert not stats.costs(rows)[1]
    peak["T"] += 1
    assert stats.costs(rows)[1] == ["seed 3101 T memory"]
