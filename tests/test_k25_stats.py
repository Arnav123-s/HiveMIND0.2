"""Falsifiers start from raw, otherwise passing twelve-pair evidence."""
import math

import pytest

from training.experiments.k25 import ARMS, CONTROLS, PROBE, SEEDS, TARGETS, stats


def panel(bpb, n=2000):
    return dict(bpb=bpb, n=TARGETS, hits=f"{(1 << n) - 1:0{TARGETS // 4}x}",
                top1=n / TARGETS, predictions="1" * 64)


def arm(seed, c):
    t = c == "T"
    scores = dict(A0=panel(7., 0), B0=panel(7., 0), A240=panel(3.), AA=panel(3.),
                  AB=panel(4.), BA=panel(3.3 if t else 3.4, 1500), BB=panel(3.))
    scores.update({f"return{i}": panel(3.1 if t else 3.25) for i in PROBE})
    label = str(ARMS.index(c)) * 64
    seam = label if c in "SF" else "1" * 64
    return dict(seed=seed, arm=c, pid=100 + ARMS.index(c), pilot=False, torch="cpu", scores=scores,
                init="a"*64, panels="b"*64, tape="c"*64, rng="d"*64, trajectory=seam,
                seam=seam, common=seam, after=label, backbone_B=label, final=label,
                seam_keys="2"*64, final_keys="3"*64,
                retained_hash=label, final_old_hash=label, panel_hits=[100, 101],
                targets=458752, entries=200000, remaining=0 if c == "R" else 200000,
                bank_bytes=234881032, final_entries=91000 if c == "R" else 300000, changed=.99,
                flips=28, bins=[dict(tick=i, flips=1, loss=2.) for i in range(16, 449, 16)],
                meter=dict(cpu_s=10., wall_s=11., peak_bytes=400000000, swap_bytes=0),
                train_ns=[200, 100, 100], forward_ns=[50, 50], setup_ns=1)


@pytest.fixture
def pairs():
    return [{c: arm(seed, c) for c in ARMS} for seed in SEEDS]


def decide(pairs, valid=True, **changes):
    job = dict(cpu_s=800., wall_s=900., setup_s=100., peak_bytes=500000000, swap_bytes=0)
    return stats.decide(pairs, job={**job, **changes}, valid=valid)


def test_valid_complete_pairs_pass(pairs):
    result = decide(pairs)
    assert result["valid"] and result["overall"] == "PASS" and result["reasons"] == []
    assert len(result["bounds"]) == 36
    assert sum(x["kill_alpha"] for x in result["bounds"].values()) == pytest.approx(.05)
    assert {k for k, x in result["bounds"].items() if not x["kill_alpha"]} == stats.REDUNDANT
    for key in ("seam_keys", "final_keys", "after"):
        f = pairs[0]["F"]
        old, f[key] = f[key], "9" * 64
        assert not decide(pairs)["valid"]
        f[key] = old


@pytest.mark.parametrize("control", CONTROLS)
@pytest.mark.parametrize("line", ["return32", "recovery"])
def test_relearning_beating_only_some_controls_kills(pairs, control, line):
    for arms in pairs:
        p = arms[control]["scores"]
        if line == "return32":
            p["return32"] = panel(3.1)
            for i in PROBE[:-1]:
                p[f"return{i}"] = panel(3.3)
        else:
            for i in PROBE[:-1]:
                p[f"return{i}"] = panel(3.17)
    result = decide(pairs)
    assert result["overall"] == result["relearning"] == "KILL"
    assert result["reasons"] == [f"{line}_{control}"]


@pytest.mark.parametrize("control", CONTROLS)
@pytest.mark.parametrize("metric", ["bpb", "top1"])
def test_only_b_plasticity_cost_kills(pairs, control, metric):
    for arms in pairs:
        arms[control]["scores"]["BB"] = panel(2.97) if metric == "bpb" else panel(3., 2300)
    result = decide(pairs)
    assert result["overall"] == result["plasticity"] == "KILL"
    assert result["reasons"] == [f"BB_{metric}_{control}"]


@pytest.mark.parametrize("metric", ["bpb", "top1"])
def test_book_one_plasticity_also_gates(pairs, metric):
    for arms in pairs:
        arms["S"]["scores"]["AA"] = panel(2.95) if metric == "bpb" else panel(3., 2500)
    result = decide(pairs)
    assert result["overall"] == "KILL" and result["reasons"] == [f"AA_{metric}_S"]


@pytest.mark.parametrize("control", CONTROLS)
def test_no_ba_advantage_kills(pairs, control):
    for arms in pairs:
        arms[control]["scores"]["BA"]["bpb"] = 3.3
    result = decide(pairs)
    assert result["overall"] == "KILL" and f"BA_{control}" in result["reasons"]


@pytest.mark.parametrize("control", CONTROLS)
def test_two_percent_reduction_clears_absolute_but_not_relative(pairs, control):
    for arms in pairs:
        for c in CONTROLS:
            arms[c]["scores"]["BA"]["bpb"] = 5. if c == control else 5.2
            for i in PROBE:
                arms[c]["scores"][f"return{i}"]["bpb"] = 3.5
        arms["T"]["scores"]["BA"]["bpb"] = 4.96
    result = decide(pairs)
    assert result["overall"] == "KILL" and result["reasons"] == [f"relative_{control}"]


@pytest.mark.parametrize("fault", ["pilot", "seed", "arm", "panel", "tape", "seam", "trajectory",
                                   "shuffle", "nan", "weak", "acquisition", "cohort", "stale",
                                   "exposure", "timer", "peak", "bins", "inert", "rng", "intervention"])
def test_invalid_preempts_latency_and_plasticity_kills(pairs, fault):
    for arms in pairs:
        arms["T"]["forward_ns"][0] *= 4
        arms["S"]["scores"]["BB"] = panel(2.7)
    arms = pairs[0]
    x = arms["H"]
    if fault == "pilot":
        x["pilot"] = True
    elif fault == "seed":
        pairs[-1] = pairs[0]
    elif fault == "arm":
        del arms["R"]
    elif fault == "panel":
        del x["scores"]["return16"]
    elif fault in ("tape", "seam", "trajectory", "rng"):
        x[fault] = "9" * 64
    elif fault == "shuffle":
        x["changed"] = 0
    elif fault == "nan":
        x["scores"]["return8"]["bpb"] = math.nan
    elif fault == "weak":
        arms["S"]["scores"]["BA"]["bpb"] = 3.07
    elif fault == "acquisition":
        for p in pairs:
            p["S"]["scores"]["AB"]["bpb"] = 2.7
    elif fault == "cohort":
        arms["S"]["scores"]["BA"] = panel(3.4, 1941)  # 59/2000, >=32 but <3%
    elif fault == "stale":
        x["scores"]["AA"] = panel(3.001)
    elif fault == "exposure":
        x["targets"] -= 1
    elif fault == "timer":
        x["forward_ns"][0] = 0
    elif fault == "peak":
        x["meter"]["peak_bytes"] = -1
    elif fault == "bins":
        x["bins"][3]["loss"] += .001
    elif fault == "inert":
        x["backbone_B"] = arms["T"]["backbone_B"]
    elif fault == "intervention":
        x["after"] = x["seam"]
    result = decide(pairs)
    assert result["overall"] == "INCONCLUSIVE" and not result["valid"] and not result["bounds"]


@pytest.mark.parametrize("job", [{"valid": False}, {"wall_s": math.inf}, {"swap_bytes": 1},
                                  {"setup_s": -1}, {"cpu_s": 0}])
def test_failed_job_not_a_product_verdict(pairs, job):
    assert not decide(pairs, **job)["valid"]


@pytest.mark.parametrize("clock", ["total", "B", "AB", "forward"])
def test_latency_means_gated_and_equality_allowed(pairs, clock):
    for arms in pairs:
        arms["T"].update(train_ns=[230, 115, 115], forward_ns=[65, 50])
    assert decide(pairs)["overall"] == "PASS"
    for arms in pairs:
        if clock == "forward":
            arms["T"]["forward_ns"][0] += 1
        else:
            arms["T"]["train_ns"][{"total": 2, "B": 1, "AB": 0}[clock]] += 1
    result = decide(pairs)
    assert result["overall"] == result["cost"] == "KILL"
    assert f"{clock} exceeds 1.15x" in result["reasons"]


def test_kill_tail_only_multiplicity_and_uncertain_zone(pairs):
    assert len(stats.LINES) == 36 and stats.LOWER_T == pytest.approx(1.795884818704044)
    assert stats.PRIMARY_T == pytest.approx(2.7180791838138627)
    assert stats.UPPER_T == pytest.approx(4.59656489954665)
    for i, arms in enumerate(pairs):
        arms["S"]["scores"]["BB"]["bpb"] = 2.98 + (-.01 if i % 2 else .01)
    result = decide(pairs)
    line = result["bounds"]["BB_bpb_S"]
    assert line["floor"] == -.02
    assert (line["mean"] - line["lower"]) / line["se"] == pytest.approx(stats.LOWER_T)
    assert (line["upper"] - line["mean"]) / line["se"] == pytest.approx(stats.UPPER_T)
    assert result["valid"] and result["overall"] == "INCONCLUSIVE"


def test_noisy_zero_ba_effect_killed_at_twelve_pairs(pairs):
    # Same zero mean and sample SD = floor for every primary comparison.
    # Keep the unrelated gates satisfied so only BA can decide the outcome.
    for c in CONTROLS:
        floor = stats.LINES[f"BA_{c}"]
        for i, arms in enumerate(pairs):
            p = arms[c]["scores"]
            p["BA"]["bpb"] = 3.3 + (-1 if i % 2 else 1) * floor * math.sqrt(11/12)
        result = decide(pairs)
        bound = result["bounds"][f"BA_{c}"]
        assert bound["mean"] == pytest.approx(0, abs=1e-14)
        assert bound["se"] == pytest.approx(floor / math.sqrt(12))
        assert bound["upper"] < floor < bound["mean"] + 3.6678178112747304 * bound["se"]
        assert result["overall"] == "KILL" and result["reasons"] == [f"BA_{c}"]
        for arms in pairs:
            arms[c]["scores"]["BA"]["bpb"] = 3.4


def test_one_floor_for_pass_and_kill(pairs, monkeypatch):
    # Feed equal bounds to exercise exact equality without FP subtraction noise.
    original = stats.bounds
    for delta, expected in [(0, "PASS"), (-1e-10, "KILL")]:
        def fixed(values, **kwargs):
            result = original(values, **kwargs)
            if result["mean"] == 0:
                result.update(lower=-.005 + delta, upper=-.005 + delta)
            return result
        monkeypatch.setattr(stats, "bounds", fixed)
        assert decide(pairs)["overall"] == expected
