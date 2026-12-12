"""Only synthetic receipts are used to exercise multi-seed decisions."""
from copy import deepcopy
import math

import pytest

from training.experiments.k20b import data, lanes, pilot
from training.experiments.k20b.decision import PANELS, bounds
from training.experiments.k20b.test_decision import fake
from training.experiments.k20c import decision as d, worker


def fixtures(local=False):
    result = []
    for index, jobs in worker.schedule(local):
        r = fake(index)["resources"]
        r["workers"] = [r.pop(side) for side in lanes.ARMS]
        arms = []
        for j, (seed, arm) in enumerate(jobs):
            a = fake(0 if local else pilot.SEEDS.index(seed))["control" if arm == "bare" else "treatment"]
            del a["treated"]
            n = data.PILOT_ROWS if local else data.ROWS
            x = (index+j) % 2
            a.update(arm=arm, seed=seed, pilot=local, panels=PANELS[local], targets=2*n*256,
                     placements=[x, 1-x]*5+[x], a_after_a=[3.]*n, a_after_b=[3.]*n,
                     b_c=a["b_c"][:2*n], shuffled=a["b_c"][:2*n])
            if arm != "bare":
                diag = a["ablation"]
                for k in diag:
                    diag[k] = diag[k][:2*n]
                frozen = arm == "frozen"
                count = 0 if frozen else 2
                a.update(initial_head="a"*64, initial_head_bits="b"*64, extra_rng="c"*64,
                         head_updates_by_step=[count]+[0]*255, head_updates=count,
                         final_head_bits=("b" if frozen else "d")*64, alpha_changed=128, beta_changed=128)
                if frozen:
                    a["b_c"] = diag["reset"]
                    diag.update(changes=[0, 0], trained=a["b_c"], trained_near=diag["reset_near"],
                                trained_far_shuffle=diag["reset_far_shuffle"])
                a["shuffled"] = diag["trained_far_shuffle"]
            arms.append(a)
        if len(arms) == 1:
            arms.append(dict(arm="idle"))
        result.append(dict(arms=arms, resources=r))
    return result


def test_both_effects_and_only_final_emma_gate():
    waves = fixtures()
    for w in waves:
        for a in w["arms"]:
            if a["arm"] == "trained":
                a["a_after_a"] = [2.50]*96
    result = d.summarize(waves, [0, 1], local=False)
    assert result["verdict"] == "PASS"
    assert result["intervals"]["excess_forgetting"]["lower"] == .5
    assert result["intervals"]["shuffle_advantage"]["lower"] == pytest.approx(.05)
    for k in d.PRIMARY:
        assert result["intervals"][k]["lower"] == pytest.approx(.04)


def test_pilot_is_not_a_verdict():
    result = d.summarize(fixtures(True), [0, 1], local=True)
    assert result["verdict"] == "PILOT_ONLY" and "intervals" not in result
    assert result["bpb"]["bare"]["shuffle_cost"] == 0
    assert result["bpb"]["frozen"]["shuffle_cost"] == pytest.approx(.02)
    assert result["bpb"]["trained"]["shuffle_cost"] == pytest.approx(.07)
    assert result["frozen_updates"] == 0


@pytest.mark.parametrize("k,other", [d.PRIMARY, d.PRIMARY[::-1]])
def test_upper_below_same_line_is_kill_even_if_other_crosses(k, other):
    ci = {name: bounds([.03]*32) for name in d.PRIMARY}
    ci.update(shuffle_advantage=bounds([.001]*32), emma_penalty=bounds([.02]*32))
    timing = dict(mean_ratio=1.08, mean_of_ratios=1.08)
    assert d.rule(ci, timing) == "PASS"
    ci[other] = dict(lower=.029, upper=.03)
    assert d.rule(ci, timing) == "DROP_BOUND_CROSSES"
    ci[k] = dict(lower=.028, upper=math.nextafter(.03, 0.))
    assert d.rule(ci, timing) == "KILL"


@pytest.mark.parametrize("field,value,expected", [
    ("shuffle_advantage", 0., "DROP_ATTRIBUTION"), ("emma_penalty", .02001, "DROP_GUARD"),
    ("mean_ratio", 1.08001, "DROP_COST"), ("mean_of_ratios", 1.08001, "DROP_COST")])
def test_vetoes(field, value, expected):
    ci = {k: bounds([.04]*32) for k in (*d.PRIMARY, "shuffle_advantage")}
    ci["emma_penalty"] = bounds([.01]*32)
    timing = dict(mean_ratio=1., mean_of_ratios=1.)
    if field in timing:
        timing[field] = value
    else:
        ci[field] = bounds([value]*32)
    assert d.rule(ci, timing) == expected


def test_attribution_paired_within_seed():
    waves = fixtures()
    for i, g in enumerate(d.matched(waves, [0, 1], False)):
        for arm, shift in (("trained", .001), ("frozen", 0)):
            a = g[arm]
            a["shuffled"][:] = [a["b_c"][0] + .2*(i % 2) + shift]*192
    result = d.summarize(waves, [0, 1], local=False)
    assert result["intervals"]["shuffle_advantage"]["lower"] == pytest.approx(.001)
    for i, g in enumerate(d.matched(waves, [0, 1], False)):
        g["trained"]["shuffled"][:] = [3.102]*192
    result = d.summarize(waves, [0, 1], local=False)
    assert result["intervals"]["shuffle_advantage"]["mean"] > 0
    assert result["verdict"] == "DROP_ATTRIBUTION"


@pytest.mark.parametrize("field,bad", [
    ("arm", "trained"), ("seed", 22001), ("initial", "9"*64), ("rng", "f"*64),
    ("initial_head", "e"*64), ("final_head_bits", "a"*64), ("extra_rng", "d"*64),
    ("alpha_changed", 0), ("panels", PANELS[False]), ("batches", "0"*64),
    ("forward_ns", [1]*95), ("step_ns", [math.nan]*256), ("shuffled", [math.inf]*32)])
def test_corrupt_frozen_arm(field, bad):
    waves = fixtures(True)
    waves[1]["arms"][0][field] = bad
    with pytest.raises(ValueError):
        d.summarize(waves, [0, 1], local=True)


def test_reverted_frozen_flip_and_reset_substitution():
    waves = fixtures(True)
    frozen = waves[1]["arms"][0]
    frozen["head_updates_by_step"][43:45] = [1, 1]
    frozen["head_updates"] = 2
    with pytest.raises(ValueError, match="frozen switches"):
        d.summarize(waves, [0, 1], local=True)
    waves = fixtures(True)
    waves[1]["arms"][0]["losses"][0] = 1.
    with pytest.raises(ValueError, match="initial forward"):
        d.summarize(waves, [0, 1], local=True)


def test_complete_seeds_and_physical_accounting():
    waves = fixtures()
    for bad in (waves[:-1], waves + waves[:1], [waves[1], *waves[1:]]):
        with pytest.raises(ValueError):
            d.summarize(bad, [0, 1], local=False)
    for field, value in (("peak_bytes", lanes.RAM), ("wall_s", d.ARM_SECONDS+.01), ("swap_bytes", 1)):
        bad = deepcopy(waves[:1]) + waves[1:]
        r = bad[0]["resources"]
        r[field] = value
        if field == "peak_bytes":
            r["parent_peak_bytes"] = value-200
        with pytest.raises(ValueError):
            d.summarize(bad, [0, 1], local=False)
