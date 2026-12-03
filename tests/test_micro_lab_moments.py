"""Opt-in flip diagnostics, using only short deterministic unit fixtures."""
import json

import pytest
import torch

from training.experiments import micro_lab as lab


def test_telemetry_summary():
    t = lab.FlipTelemetry()
    t.start(3.)
    old = torch.tensor([[0., 1.], [2., 3.]])
    t.record(0, torch.tensor([True, False]), old, old * torch.tensor([2., 1.]))
    t.start(2.)
    t.record(0, torch.tensor([False, True]), old, old * torch.tensor([1., 3.]))
    s = t.summary()
    assert s["steps"][0]["layers"][0]["flipped_rows"] == [0]
    assert s["steps"][0]["layers"][0]["mean_jump"] == [1., 0.]
    assert s["steps"][0]["next_loss_change"] == -1.
    assert s["steps"][1]["next_loss_change"] is None
    assert s["flipped"]["mean_variance_jump"] == 5.5
    assert s["unflipped"]["mean_variance_jump"] == 0.
    assert s["flipped"]["mean_loss_change"] == s["unflipped"]["mean_loss_change"] == -1.
    json.dumps(s, allow_nan=False)


def test_telemetry_is_observational(monkeypatch):
    torch.set_num_threads(1)
    snapshots = []

    class Capture(lab.BiVote):
        def finish(self, model, **kwargs):
            super().finish(model, **kwargs)
            tensors = [*model.parameters(), *self.state, *self.evid,
                       *self.log_a, *self.beta, self.rng.get_state()]
            snapshots.append(tuple(t.detach().numpy().tobytes() for t in tensors))

    monkeypatch.setattr(lab, "BiVote", Capture)
    kwargs = dict(task="add", trainer="bin-muonbivote", steps=3,
                  bs=4, dim=16, tau=8, held_n=4, seed=12)
    baseline = lab.run_cell(**kwargs)
    expected = snapshots.copy()
    for enabled in (False, True):
        snapshots.clear()
        result = lab.run_cell(**kwargs, flip_telemetry=enabled)
        assert snapshots == expected
        if enabled:
            telemetry = result.pop("flip_telemetry")
            assert len(telemetry["steps"]) == 3
            assert telemetry["flipped"]["row_count"] > 0
            assert telemetry["unflipped"]["mean_variance_jump"] == 0.
            json.dumps(telemetry, allow_nan=False)
        assert {k: v for k, v in result.items() if k != "wall_s"} == {
            k: v for k, v in baseline.items() if k != "wall_s"}
