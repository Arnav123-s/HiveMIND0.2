from copy import deepcopy

import pytest

from training.experiments.k20c import run
from training.experiments.k20c.test_decision import fixtures


def test_xeon_margin_uses_one_slowdown_and_all_96_arms():
    waves = fixtures(True)
    pair, frozen = waves
    pair["resources"].update(wall_s=55., cpu_s=100.)
    frozen["resources"].update(wall_s=50., cpu_s=49.)
    pair["arms"][0]["eval_cpu_s"] = 2.
    pair["arms"][1]["eval_cpu_s"] = 4.
    frozen["arms"][0]["eval_cpu_s"] = 4.
    slow = run.projection(waves, 2)
    assert slow["wall_s"] == 60 + 2*1.25*(32*(55+30) + 16*(50+40))
    assert slow["cpu_s"] == 60 + 2*1.25*(32*(100+30) + 32*(49+20))
    assert slow["arm_s"] == 2*1.25*90
    for k in slow:
        assert slow[k] < run.LIMITS[k]
    # Double raw times on a simulated 2.20 GHz target, including extra panel CPU.
    slower = deepcopy(waves)
    for wave in slower:
        for k in ("wall_s", "cpu_s"):
            wave["resources"][k] *= 2
        for a in wave["arms"]:
            if "eval_cpu_s" in a:
                a["eval_cpu_s"] *= 2
    assert run.projection(slower) == slow


def admitted():
    return dict(host=dict(processor="AMD EPYC"), pilot=dict(pilot_cost_and_loss=True),
                scale=dict(step=dict(mean_ratio=1.08, mean_of_ratios=1.08)),
                projected=dict(run.LIMITS), projected_2x=dict(run.LIMITS))


@pytest.mark.parametrize("k", ["wall_s", "cpu_s", "arm_s"])
def test_admission_enforces_each_absolute_limit(k):
    result = admitted()
    run.admit(result)
    result["projected_2x"][k] += 1
    with pytest.raises(ValueError, match=k):
        run.admit(result)
    result["host"] = dict(processor="Intel Xeon 2.20GHz")
    run.admit(result)
    result["projected"][k] += 1
    with pytest.raises(ValueError, match=k):
        run.admit(result)


def test_cost_cannot_be_waived():
    result = admitted()
    result["pilot"]["pilot_cost_and_loss"] = False
    with pytest.raises(ValueError, match="pilot"):
        run.admit(result)
    result = admitted()
    result["scale"]["step"]["mean_ratio"] = 1.081
    with pytest.raises(ValueError, match="scale"):
        run.admit(result)


def test_screen_requires_enclosing_clocks():
    summary = dict(wall_s=30., cpu_s=55.)
    run.check_totals(summary, dict(wall_s=32., cpu_s=55.2))
    for k in summary:
        for invalid in (summary[k]-1, run.LIMITS[k]+1):
            with pytest.raises(ValueError, match=k):
                run.check_totals(summary, {**summary, k: invalid})


def test_reject_changed_plan_even_if_rehashed(tmp_path):
    plan = dict(protocol=run.protocol(), host={})
    plan["protocol"]["threshold"] = .02
    run.put(tmp_path, "plan", plan, run.key(plan))
    with pytest.raises(ValueError, match="protocol"):
        run.read_plan(tmp_path)


def test_preflight_must_include_real_freeze_test_and_no_skips(tmp_path):
    path = tmp_path / "preflight.xml"
    for test in ("", '<testcase name="test_frozen_zero_updates_full_run"><skipped/></testcase>'):
        path.write_text('<testsuite><testcase classname="k20b"/>' + test + '</testsuite>')
        with pytest.raises(ValueError, match="preflight"):
            run.check_tests(tmp_path)


def test_verify_synthetic_receipts_offline(tmp_path):
    result = admitted()
    root = tmp_path / "screen"
    root.mkdir()
    plan = dict(host=dict(cpus=[0, 1]), build="a"*64)
    result["plan"] = plan["build"]
    for name in ("pilot", "preflight"):
        run.put(tmp_path, name, {}, result["plan"])
        plan[name] = run.key({})
    p = run.key(plan)
    run.put(root, "plan", plan, p)
    for i, w in enumerate(fixtures()):
        run.put(root, f"wave-{i:02d}", w, p)
    run.put(root, "totals", dict(wall_s=50., cpu_s=52.), p)
    assert run.verify_screen(tmp_path, result)["screen"]["verdict"] == "PASS"
    (root / "wave-27.json").rename(root / "wave-48.json")
    with pytest.raises(ValueError, match="wave receipts"):
        run.verify_screen(tmp_path, result)
