"""Exact step-boundary fork regression tests."""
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
    ("bin-muonbivote", {"margin_gate": True}),
    ("bin-routeA", {}),
    ("ste", {}),
    ("bin-pwm", {"lowbit_dw": 1, "flip_schedule": "random50"}),
])
def test_checkpoint_exact(tmp_path, trainer, flags):
    kwargs = dict(task="add", trainer=trainer, steps=9, bs=8, dim=16,
                  seed=101, held_n=16, eval_every=4, state_digest=True,
                  flip_telemetry=True, **flags)
    path = tmp_path / "fork.pt"
    full = lab.run_cell(**kwargs)
    part = lab.run_cell(**kwargs, checkpoint_path=path, checkpoint_step=5,
                        stop_at_checkpoint=True)
    assert part["steps"] == 5
    resumed = lab.run_cell(**kwargs, resume_from=path)
    assert {k: v for k, v in full.items() if k != "wall_s"} == {
        k: v for k, v in resumed.items() if k != "wall_s"}
    if flags.get("margin_gate"):
        off = lab.run_cell(**{**kwargs, "margin_gate": False}, resume_from=path)
        assert off["steps"] == 9
        assert len(off["margin_history"]) == 5
        assert off["gamma"] == 0.95
        assert off["state_digest"] != full["state_digest"]
        assert lab.run_cell(**kwargs, resume_from=path)["state_digest"] == full["state_digest"]


def test_checkpoint_validation(tmp_path):
    kwargs = dict(task="add", trainer="ste", steps=4, bs=4, dim=16, held_n=8)
    path = tmp_path / "fork.pt"
    with pytest.raises(ValueError, match="together"):
        lab.run_cell(**kwargs, checkpoint_path=path)
    lab.run_cell(**kwargs, checkpoint_path=path, checkpoint_step=2)
    with pytest.raises(ValueError, match="configuration"):
        lab.run_cell(**{**kwargs, "dim": 32}, resume_from=path)
