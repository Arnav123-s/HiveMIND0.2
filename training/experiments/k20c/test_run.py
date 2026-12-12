import ast
import inspect

import pytest

from training.experiments.k20c import run
from training.experiments.k20c.test_decision import fixtures


def test_uniform_margin_includes_setup():
    waves = fixtures(True)
    pair, fixed = waves
    pair["resources"].update(wall_s=55., cpu_s=100.)
    fixed["resources"].update(wall_s=50., cpu_s=49.)
    pair["arms"][0]["eval_cpu_s"] = 2.
    pair["arms"][1]["eval_cpu_s"] = 4.
    fixed["arms"][0]["eval_cpu_s"] = 4.
    setup = run.setup_time(dict(wall_s=105., cpu_s=149.), dict(wall_s=111., cpu_s=152.))
    local = run.projection(waves, setup)
    # Two fixed workers, with peer contention floor and serial extra wall.
    assert local["wall_s"] == 60 + 1.25*(32*(55+30) + 16*(55+40))
    assert local["cpu_s"] == 60 + 1.25*(32*(100+30) + 16*(100+40))
    assert local["arm_s"] == 1.25*95 and local["setup_s"] == 1.25*6
    assert run.HOST_MARGIN >= 2.2
    assert set(local) == set(run.LIMITS) == {"cpu_s", "wall_s", "arm_s", "setup_s"}
    for k, value in run.stressed(local).items():
        assert value == run.HOST_MARGIN * local[k] <= run.LIMITS[k]
    fixed["resources"].update(wall_s=60., cpu_s=58.)
    slower = run.projection(waves, setup)
    assert slower["cpu_s"] == local["cpu_s"] + 1.25*16*16
    assert slower["wall_s"] == local["wall_s"] + 1.25*16*5
    assert slower["arm_s"] == 1.25*100


def admitted():
    # Pin the stressed boundaries independently of the admission code.
    limits = dict(wall_s=21_600, cpu_s=run.CPU_SECONDS, arm_s=450, setup_s=run.SETUP_SECONDS)
    return dict(pilot=dict(pilot_cost_and_loss=True),
                scale=dict(step=dict(mean_ratio=1.08, mean_of_ratios=1.08),
                           forward=dict(mean_ratio=1.08)),
                projected={k: limit / run.HOST_MARGIN for k, limit in limits.items()})


def test_admission_independent_of_host():
    # Admission must work with no machine fields. Disallow CPU-name probes
    # and literal vendor tests in the entire projection/admission path.
    for fn in (run.admit, run.projection, run.stressed):
        tree = ast.parse(inspect.getsource(fn))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not any(s in node.value.lower() for s in ("epyc", "xeon", "processor", "host"))
            if isinstance(node, ast.Name):
                assert node.id not in ("host", "platform", "socket", "os")
    run.admit(admitted())
    for name in ("AMD EPYC", "Intel Xeon 2.20GHz", "unknown", ""):
        result = dict(admitted(), host=dict(processor=name))
        run.admit(result)
        result["projected"]["wall_s"] += 1.
        with pytest.raises(ValueError, match="wall_s"):
            run.admit(result)


@pytest.mark.parametrize("k", ["wall_s", "cpu_s", "arm_s", "setup_s"])
def test_admission_enforces_each_absolute_limit(k):
    result = admitted()
    run.admit(result)
    result["projected"][k] += .001
    assert result["projected"][k] < run.LIMITS[k]
    with pytest.raises(ValueError, match=k):
        run.admit(result)


def test_cost_cannot_be_waived():
    result = admitted()
    result["pilot"]["pilot_cost_and_loss"] = False
    with pytest.raises(ValueError, match="pilot"):
        run.admit(result)
    for k in ("step", "forward"):
        result = admitted()
        result["scale"][k]["mean_ratio"] = 1.081
        with pytest.raises(ValueError, match="scale"):
            run.admit(result)


def test_scale_probe_checks_forward(tmp_path, monkeypatch):
    machine = dict(cpus=[0, 1])
    folder = tmp_path / "scale"
    folder.mkdir()
    plan = dict(sources=run.base.source_hashes(), archive=run.data.SHA256, **machine)
    for name in ("plan", "scale", "native"):
        run.put(folder, name, plan if name == "plan" else {}, run.key(plan))
    scale = admitted()["scale"]
    monkeypatch.setattr(run.base, "verify_scale", lambda *_: scale)
    run.scale_check(tmp_path, machine)
    scale["forward"]["mean_ratio"] = 1.08001
    with pytest.raises(ValueError, match="scale overhead"):
        run.scale_check(tmp_path, machine)


def test_screen_requires_enclosing_clocks():
    summary = dict(wall_s=30., cpu_s=55.)
    run.check_totals(summary, dict(wall_s=32., cpu_s=55.2))
    with pytest.raises(ValueError, match="setup"):
        run.check_totals(summary, dict(wall_s=90.01, cpu_s=55.2))
    for k in summary:
        for invalid in (summary[k]-1, run.LIVE_LIMITS[k]+1):
            with pytest.raises(ValueError, match=k):
                run.check_totals(summary, {**summary, k: invalid})


def test_reject_changed_plan_even_if_rehashed(tmp_path):
    plan = dict(protocol=run.protocol(), host={})
    plan["protocol"]["threshold"] = .02
    run.put(tmp_path, "plan", plan, run.key(plan))
    with pytest.raises(ValueError, match="protocol"):
        run.read_plan(tmp_path)


def test_preflight_must_include_every_protocol_assertion_and_no_skips(tmp_path):
    path = tmp_path / "preflight.xml"
    base = '<testcase classname="k20b"/>'*49 + '<testcase classname="k20c"/>'*60
    cases = {name: f'<testcase classname="k20c" name="{name}"/>' for name in run.REQUIRED_TESTS}
    def write(body):
        path.write_text("<testsuite>" + base + body + "</testsuite>")
    all_cases = "".join(cases.values())
    write(all_cases)
    run.check_tests(tmp_path)
    for case in cases.values():
        write(all_cases.replace(case, ""))
        with pytest.raises(ValueError, match="preflight"):
            run.check_tests(tmp_path)
    write(all_cases + "<testcase><skipped/></testcase>")
    with pytest.raises(ValueError, match="preflight"):
        run.check_tests(tmp_path)


def test_verify_synthetic_receipts_offline(tmp_path):
    result = admitted()
    root = tmp_path / "screen"
    root.mkdir()
    plan = dict(host=dict(cpus=[0, 1]), build="a"*64)
    result["plan"] = plan["build"]
    for name in ("pilot", "preflight", "pilot-totals"):
        run.put(tmp_path, name, {}, result["plan"])
        plan["timing" if name == "pilot-totals" else name] = run.key({})
    p = run.key(plan)
    run.put(root, "plan", plan, p)
    for i, w in enumerate(fixtures()):
        run.put(root, f"wave-{i:02d}", w, p)
    run.put(root, "totals", dict(wall_s=50., cpu_s=52.), p)
    assert run.verify_screen(tmp_path, result)["screen"]["verdict"] == "PASS"
    (root / "wave-27.json").rename(root / "wave-48.json")
    with pytest.raises(ValueError, match="wave receipts"):
        run.verify_screen(tmp_path, result)
