"""Run-wide binary telemetry, independent of the training update path."""
import json

import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("trainer,flags", [
    ("bin-routeA", {"votes": 1}),
    ("bin-bivote", {"tau": 8}),
    ("bin-pwm", {"tau": 8, "flip_schedule": "redblack"}),
])
def test_diagnostics_do_not_change_training(monkeypatch, trainer, flags):
    snapshots = []
    original = lab.Vote if trainer == "bin-routeA" else lab.BiVote

    class Capture(original):
        def finish(self, model, *args, **kwargs):
            super().finish(model, *args, **kwargs)
            tensors = [*model.parameters(), *self.state, torch.get_rng_state()]
            if isinstance(self, lab.BiVote):
                tensors += [*self.evid, self.rng.get_state()]
            else:
                tensors += self.count
            snapshots.append(tuple(t.detach().numpy().tobytes() for t in tensors))

    monkeypatch.setattr(lab, original.__name__, Capture)

    def run(**kwargs):
        snapshots.clear()
        result = lab.run_cell("add", trainer, 8, dim=8, bs=4, held_n=4,
                              eval_every=4, **flags, **kwargs)
        result.pop("wall_s")
        return result, snapshots.copy()

    default, default_bits = run()
    off, off_bits = run(diagnostics=False)
    on, on_bits = run(diagnostics=True)
    assert "diagnostics" not in default
    assert default == off
    assert default_bits == off_bits == on_bits
    diag = on.pop("diagnostics")
    assert on == off
    assert 0 < diag["multi_flip_collision_rate"] <= 1
    assert diag["multi_flip_row_events"] > 0
    assert diag["correlation_shock_ratio"] > 0
    stats = diag["flips_per_row_per_step"]
    assert 0 <= stats["p50"] <= stats["p90"] <= stats["max"]
    assert 0 < stats["mean"] <= stats["max"]
    json.dumps(diag, allow_nan=False)


def test_known_signed_shocks_and_histogram():
    layer = lab.QLinear(2, 3)
    diag = lab._FlipDiagnostics([layer])
    diag.active = True
    layer(torch.tensor([[1., 1.], [-1., -1.]]))
    diag.active = False
    # Evaluation/phase refreshes must not contaminate the moment.
    layer(torch.tensor([[100., -100.]]))
    before = torch.zeros(3, 2)
    after = torch.tensor([[1., 1.], [1., 0.], [0., 0.]])
    diag.record([before], [after])
    diag.active = True
    layer(torch.tensor([[1., -1.], [-1., 1.]]))
    diag.active = False
    # EMA correlation now 0.96; opposite-direction shock = 0.04.
    before = torch.tensor([[0., 1.], [0., 0.], [0., 0.]])
    after = torch.tensor([[1., 0.], [0., 0.], [0., 0.]])
    diag.record([before], [after])
    result = diag.result()
    assert result["multi_flip_collision_rate"] == 4 / 5
    assert result["multi_flip_row_events"] == 2
    assert result["correlation_shock_ratio"] == pytest.approx((2 + 0.04) / 2)
    assert result["flips_per_row_per_step"] == {
        "mean": 5 / 6, "p50": 0.5, "p90": 2., "max": 2,
    }


def test_no_multi_flip_events():
    result = lab.run_cell("add", "bin-bivote", 2, dim=8, bs=4, held_n=4,
                          freeze_from=1, diagnostics=True)["diagnostics"]
    assert result == {
        "multi_flip_collision_rate": 0.0,
        "flips_per_row_per_step": {"mean": 0.0, "p50": 0.0, "p90": 0.0, "max": 0},
        "correlation_shock_ratio": None,
        "multi_flip_row_events": 0,
    }
