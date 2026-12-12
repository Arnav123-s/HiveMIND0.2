"""Only synthetic receipts are used to exercise multi-seed decisions."""
from copy import deepcopy
import math

import pytest

from training.experiments.k20b import data, lanes
from training.experiments.k20b.decision import bounds
from training.experiments.k20b.test_decision import fake
from training.experiments.k20c import decision as d, panels, worker


def fixtures(local=False):
    result = []
    n = data.PILOT_ROWS if local else data.ROWS
    for index, jobs in worker.schedule(local):
        r = fake(index)["resources"]
        r["workers"] = [r.pop(side) for side in lanes.ARMS]
        arms = []
        for j, (seed, arm) in enumerate(jobs):
            a = fake(0 if local else panels.SEEDS.index(seed))["control" if arm == "bare" else "treatment"]
            del a["treated"]
            x = (index+j) % 2
            a.update(arm=arm, seed=seed, pilot=local, panels=panels.PANEL_HASHES[seed], targets=2*n*256,
                     placements=[x, 1-x]*5+[x], a_after_a=[3.]*n, a_after_b=[3.]*n,
                     a_after_b_off=[3.]*n, b_c=[3. if arm == "trained" else 3.04]*(2*n))
            if arm != "bare":
                del a["ablation"], a["reach"]
                fixed = arm == "fixed"
                count = 0 if fixed else 2
                a.update(initial_draw="a"*64, initial_head_bits=worker.FIXED_BITS if fixed else "b"*64,
                         extra_rng="c"*64, snapshot="e"*64, changes=[count//2]*2,
                         head_updates_by_step=[count]+[0]*255, head_updates=count,
                         final_head_bits=worker.FIXED_BITS if fixed else "d"*64,
                         initial_scales="1"*64, final_scales=("1" if fixed else "2")*64,
                         scale_updates_by_step=[[0, 0] if fixed else [128, 128]]+[[0, 0]]*255,
                         scale_updates=0 if fixed else 256,
                         alpha_changed=0 if fixed else 128, beta_changed=0 if fixed else 128)
                if not fixed:
                    a["distant_off"] = [3.05]*(2*n)
                if local:
                    a["shuffled"] = [3.06 if fixed else 3.07]*(2*n)
            arms.append(a)
        if len(arms) == 1:
            arms.append(dict(arm="idle"))
        result.append(dict(arms=arms, resources=r))
    return result


def screen_summary(waves):
    return d.summarize(waves, [0, 1], local=False)


def test_both_primary_gains_required():
    assert d.PRIMARY == ("gain_vs_bare", "gain_vs_fixed")
    for arm in ("bare", "fixed"):
        waves = fixtures()
        for g in d.matched(waves, [0, 1], False):
            g[arm]["b_c"] = [3.029]*192
        assert screen_summary(waves)["verdict"] == "KILL"


def test_pilot_is_not_a_verdict():
    result = d.summarize(fixtures(True), [0, 1], local=True)
    assert result["verdict"] == "PILOT_ONLY" and "intervals" not in result
    assert result["bpb"]["bare"]["shuffle_cost"] == 0
    assert result["bpb"]["fixed"]["shuffle_cost"] == pytest.approx(.02)
    assert result["bpb"]["trained"]["shuffle_cost"] == pytest.approx(.07)
    assert result["fixed_updates"] == result["fixed_scale_updates"] == 0
    assert result["contrasts"]["distant_off_cost"] == pytest.approx(.05)


def boundary():
    ci = {name: bounds([.03]*32) for name in d.PRIMARY}
    ci.update(distant_off_cost=bounds([.015]*32), emma_penalty_off=bounds([.02]*32))
    return ci, dict(mean_ratio=1.08, mean_of_ratios=1.08), dict(mean_ratio=1.08)


@pytest.mark.parametrize("k,other", [d.PRIMARY, d.PRIMARY[::-1]])
def test_upper_below_same_line_is_kill_even_if_other_crosses(k, other):
    ci, step, forward = boundary()
    assert d.rule(ci, step, forward) == "PASS"
    ci[other] = dict(lower=math.nextafter(.03, 0.), upper=.03)
    assert d.rule(ci, step, forward) == "DROP_BOUND_CROSSES"
    ci[k] = dict(lower=.028, upper=math.nextafter(.03, 0.))
    assert d.rule(ci, step, forward) == "KILL"


@pytest.mark.parametrize("field,value,expected", [
    ("distant_off_cost", math.nextafter(.015, 0.), "DROP_ATTRIBUTION"),
    ("emma_penalty_off", math.nextafter(.020, 1.), "DROP_GUARD"),
    ("mean_ratio", 1.08001, "DROP_COST"), ("mean_of_ratios", 1.08001, "DROP_COST")])
def test_vetoes(field, value, expected):
    ci, step, forward = boundary()
    if field in step:
        step[field] = value
    else:
        ci[field] = bounds([value]*32)
    assert d.rule(ci, step, forward) == expected


def test_distant_off_gate():
    waves = fixtures()
    for i, g in enumerate(d.matched(waves, [0, 1], False)):
        a = g["trained"]
        # A large shuffle effect cannot rescue a weak causal contribution.
        a["shuffled"] = [4.]*192
        a["distant_off"] = [3.001 if i % 2 else 3.031]*192
    result = screen_summary(waves)
    cost = result["intervals"]["distant_off_cost"]
    assert cost["lower"] < .015 < cost["mean"]
    assert result["verdict"] == "DROP_ATTRIBUTION"


def test_within_seed_cost_and_diagnostic_shuffle():
    waves = fixtures()
    for i, g in enumerate(d.matched(waves, [0, 1], False)):
        for a in g.values():
            a["b_c"] = [a["b_c"][0] + i]*192
        g["trained"]["distant_off"] = [3.016 + i]*192
        g["trained"]["shuffled"] = [2. + i]*192
    result = screen_summary(waves)
    assert result["intervals"]["distant_off_cost"]["lower"] == pytest.approx(.016)
    assert result["verdict"] == "PASS"


def test_head_off_emma_guard():
    waves = fixtures()
    for i, g in enumerate(d.matched(waves, [0, 1], False)):
        a = g["trained"]
        a["a_after_b"] = [2.90]*96
        a["a_after_b_off"] = [3. if i % 2 else 3.038]*96
    result = screen_summary(waves)
    assert result["intervals"]["emma_penalty_on"]["upper"] < 0.
    off = result["intervals"]["emma_penalty_off"]
    assert off["mean"] < .020 < off["upper"]
    assert result["verdict"] == "DROP_GUARD"
    # Head-on is diagnostic in the other direction, too.
    for g in d.matched(waves, [0, 1], False):
        g["trained"].update(a_after_b=[3.50]*96, a_after_b_off=[3.]*96)
    result = screen_summary(waves)
    assert result["intervals"]["excess_forgetting"]["lower"] == .5
    assert result["verdict"] == "PASS"


def test_forward_latency_gate():
    for local in (False, True):
        waves = fixtures(local)
        for g in d.matched(waves, [0, 1], local):
            g["trained"]["forward_ns"] = [108]*96
        result = d.summarize(waves, [0, 1], local=local)
        if local:
            assert result["pilot_cost_and_loss"]
        else:
            assert result["verdict"] == "PASS"
        waves[0]["arms"][1]["forward_ns"][-1] += 1
        result = d.summarize(waves, [0, 1], local=local)
        assert result["step"]["trained_vs_bare"]["mean_ratio"] == 1.
        if local:
            assert not result["pilot_cost_and_loss"]
        else:
            assert result["verdict"] == "DROP_COST"


@pytest.mark.parametrize("field,bad", [
    ("arm", "trained"), ("seed", 23001), ("initial", "9"*64), ("rng", "f"*64),
    ("initial_draw", "e"*64), ("final_head_bits", "a"*64), ("extra_rng", "d"*64),
    ("alpha_changed", 1), ("beta_changed", 1), ("final_scales", "a"*64),
    ("panels", panels.PANEL_HASHES[23001]), ("batches", "0"*64),
    ("forward_ns", [1]*95), ("step_ns", [math.nan]*256), ("shuffled", [math.inf]*32)])
def test_corrupt_fixed_arm(field, bad):
    waves = fixtures(True)
    waves[1]["arms"][0][field] = bad
    with pytest.raises(ValueError):
        d.summarize(waves, [0, 1], local=True)


def test_reverted_fixed_flip_and_scale_changes():
    for field in ("head", "scale"):
        waves = fixtures(True)
        fixed = waves[1]["arms"][0]
        fixed[field+"_updates_by_step"][43:45] = [1, 1] if field == "head" else [[0, 1], [0, 1]]
        fixed[field+"_updates"] = 2
        with pytest.raises(ValueError, match="fixed"):
            d.summarize(waves, [0, 1], local=True)


def test_unmatched_scales_and_replaced_table():
    waves = fixtures(True)
    fixed = waves[1]["arms"][0]
    fixed["initial_scales"] = fixed["final_scales"] = "8"*64
    with pytest.raises(ValueError, match="unmatched initial_scales"):
        d.summarize(waves, [0, 1], local=True)
    fixed["initial_head_bits"] = fixed["final_head_bits"] = "9"*64
    with pytest.raises(ValueError, match="match table"):
        d.summarize(waves, [0, 1], local=True)


def test_reject_repeated_panel():
    waves = fixtures()
    first, second, *_ = d.matched(waves, [0, 1], False)
    for arm in second.values():
        arm["panels"] = first["bare"]["panels"]
    with pytest.raises(ValueError, match="data"):
        screen_summary(waves)


def test_complete_seeds_and_physical_accounting():
    waves = fixtures()
    for bad in (waves[:-1], waves + waves[:1], [waves[1], *waves[1:]]):
        with pytest.raises(ValueError):
            screen_summary(bad)
    for field, value in (("peak_bytes", lanes.RAM), ("wall_s", d.ARM_SECONDS+.01), ("swap_bytes", 1)):
        bad = deepcopy(waves[:1]) + waves[1:]
        r = bad[0]["resources"]
        r[field] = value
        if field == "peak_bytes":
            r["parent_peak_bytes"] = value-200
        with pytest.raises(ValueError):
            screen_summary(bad)
