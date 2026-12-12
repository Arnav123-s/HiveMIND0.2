import json

import pytest

from training.experiments.k20b import run


def test_receipt_binding_and_one_write(tmp_path):
    p = run.key(dict(seed=977))
    raw = dict(step_ns=[12, 13])
    run.put(tmp_path, "pilot", raw, p)
    assert run.get(tmp_path, "pilot", p) == raw
    with pytest.raises(FileExistsError):
        run.put(tmp_path, "pilot", raw, p)
    with pytest.raises(ValueError):
        run.get(tmp_path, "pilot", run.key(dict(seed=978)))
    name = tmp_path / "pilot.json"
    item = json.loads(name.read_bytes())
    (tmp_path / "scale.json").write_bytes(name.read_bytes())
    with pytest.raises(ValueError):
        run.get(tmp_path, "scale", p)
    item["body"]["step_ns"].pop()
    name.write_text(json.dumps(item))
    with pytest.raises(ValueError):
        run.get(tmp_path, "pilot", p)
    with pytest.raises(ValueError):
        run.key(dict(cost=float("nan")))


def test_screen_admission_is_strict():
    result = dict(scale=dict(step=dict(mean_ratio=1.08, mean_of_ratios=1.08)),
                  pilot=dict(pilot_cost_and_loss=True),
                  projected=dict(cpu_s=run.LIMIT_CPU, wall_s=run.LIMIT_WALL))
    run.admit(result)
    result["projected"]["cpu_s"] += 1
    with pytest.raises(ValueError, match="projection"):
        run.admit(result)
    result["projected"]["cpu_s"] -= 1
    result["scale"]["step"]["mean_of_ratios"] += .001
    with pytest.raises(ValueError, match="scale"):
        run.admit(result)
