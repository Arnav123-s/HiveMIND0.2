import math

import pytest

from training.experiments.k20b import decision as d


def fake(index):
    seed = d.SEEDS[index]
    pair = dict(resources=dict(peak_bytes=300, parent_peak_bytes=100, swap_bytes=0,
                               cpu_s=1., wall_s=1., polls=1))
    for side, name in enumerate(d.ARMS):
        x = (index + side) % 2
        pair["resources"][name] = dict(physical_core=[0, x], lane=x, waits=387, cpu=x,
                                       peak_bytes=100, cpu_s=.4, swap_bytes=0)
        pair[name] = dict(seed=seed, treated=bool(side), eval_cpu_s=.1, initial=f"{seed:064x}", rng="1"*64,
                          pilot=False, batches=d.BATCHES, panels=d.PANELS[False], targets=49152,
                          capacity=(48+side)*128**2, final_bits="2"*64,
                          clocks=dict(adam=256, step_n=256, flips=123),
                          step_ns=[100]*256, forward_ns=[100]*96, losses=[2.]*256,
                          placements=[x, 1-x]*5+[x], a_after_a=[3.]*96, a_after_b=[3.]*96,
                          b_c=[3. if side else 3.04]*192)
    pair["treatment"]["reach"] = [dict(size=n*128**2, changed=12, delta_norm=.5)
                                  for n in (3, 1, 4, 4, 1)]
    pair["treatment"]["ablation"] = dict(changes=[1, 1], trained=[3.]*192, trained_near=[3.05]*192,
        reset=[3.04]*192, reset_near=[3.06]*192, rotated=[3.04]*192, rotated_near=[3.06]*192,
        trained_far_shuffle=[3.07]*192, reset_far_shuffle=[3.06]*192, off=[3.05]*192)
    return pair


def test_32_paired_protocol_and_vetoes():
    pairs = [fake(i) for i in range(32)]
    def run():
        return d.summarize(pairs, [0, 1])["verdict"]
    assert run() == "PASS"
    for p in pairs:
        p["control"]["b_c"] = [3.02]*192
    assert run() == "KILL"
    for p in pairs:
        p["control"]["b_c"] = [3.04]*192
        p["treatment"]["a_after_a"] = [2.97]*96
    assert run() == "DROP_GUARD"  # excess forgetting even when final penalty is zero
    for p in pairs:
        p["treatment"]["a_after_a"] = [3.]*96
        p["treatment"]["ablation"]["rotated_near"] = [3.11]*192
    assert run() == "DROP_ATTRIBUTION"
    for p in pairs:
        p["treatment"]["step_ns"][-1] = 4000
    assert run() == "DROP_COST"
    assert d.costs(pairs, "step_ns")["median_ratio"] == 1.
    for bad in (pairs[:-1], pairs + [pairs[0]], [pairs[1], *pairs[1:]]):
        with pytest.raises(ValueError):
            d.summarize(bad, [0, 1])


def test_one_threshold_and_boundaries():
    z = dict(gain=d.bounds([.03]*32), final=d.bounds([.02]*32), excess=d.bounds([.02]*32))
    timing = dict(mean_ratio=1.08, mean_of_ratios=1.08)
    assert d.rule(z, timing) == "PASS"
    z["gain"] = dict(lower=.01, upper=.03)
    assert d.rule(z, timing) == "DROP_BOUND_CROSSES"
    z["gain"]["upper"] = math.nextafter(.03, 0.)
    assert d.rule(z, timing) == "KILL"
    with pytest.raises(ValueError):
        d.bounds([math.nan]*32)


@pytest.mark.parametrize("key,bad", [
    ("pilot", True), ("initial", "x"*64), ("rng", "a"*64), ("batches", "1"*64),
    ("panels", d.PANELS[True]), ("b_c", [math.nan]*192), ("a_after_b", [math.inf]*96),
    ("step_ns", [1]*255), ("placements", [1]*11), ("seed", 977), ("losses", [0]*256)])
def test_invalid_rows(key, bad):
    p = fake(0)
    p["control"][key] = bad
    with pytest.raises(ValueError):
        d.validate(p, [0, 1], 0)


def test_barrier_and_memory_validation():
    for key, bad in (("waits", 386), ("physical_core", [0, 1]), ("peak_bytes", 0), ("swap_bytes", 1)):
        p = fake(0)
        p["resources"]["control"][key] = bad
        with pytest.raises(ValueError):
            d.validate(p, [0, 1], 0)
