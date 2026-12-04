"""Window telemetry observes binary transitions without changing training."""
import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_inclusive_window_and_shares():
    model = lab.Tiny(d=4, layers=1, heads=1)
    tr = lab.Vote(model, "binary", votes=1, gate=False,
                  flip_telemetry_window=(2, 4))
    for step in range(1, 6):
        tr.begin()
        for i, m in enumerate(tr.layers):
            grad = torch.zeros_like(m.weight)
            # First weight flips every step, second only on step 3.
            grad.flatten()[0] = 2 * tr.state[i].flatten()[0] - 1
            if step == 3:
                grad.flatten()[1] = 2 * tr.state[i].flatten()[1] - 1
            m.weight.grad = grad
        tr.finish(model)
    for counts in tr._window_flip_counts:
        assert counts.dtype == torch.int32
        assert counts.flatten()[:2].tolist() == [3, 1]
        assert counts.flatten()[2:].count_nonzero() == 0
    summary = tr.flip_telemetry_summary()
    assert summary["total_window_flips"] == 4 * len(tr.layers)
    assert summary["thrasher_flip_share"] == 0.75
    assert summary["mover_flip_share"] == 0.25
    assert sum(summary["weight_class_shares"].values()) == pytest.approx(1)
    assert summary["per_layer_window_flips"] == [4] * len(tr.layers)


@pytest.mark.parametrize("trainer,flags", [
    ("bin-routeA", {}),
    ("bin-muonbivote", {}),
    ("bin-bivote", {"flip_schedule": "random50"}),
    ("bin-bivote", {"kawasaki": True}),
])
def test_opt_in_and_resume(tmp_path, trainer, flags):
    kwargs = dict(task="add", trainer=trainer, seed=101, steps=8, bs=4,
                  dim=16, held_n=8, eval_every=4, state_digest=True, **flags)
    off = lab.run_cell(**kwargs)
    on = lab.run_cell(**kwargs, flip_telemetry_window=(2, 7))
    assert "flip_telemetry" not in off
    assert {k: v for k, v in on.items() if k not in
            ("wall_s", "state_digest", "flip_telemetry")} == {
                k: v for k, v in off.items() if k not in ("wall_s", "state_digest")}
    telemetry = on["flip_telemetry"]
    assert sum(telemetry["per_layer_window_flips"]) == telemetry["total_window_flips"]
    assert sum(telemetry["weight_class_shares"].values()) == pytest.approx(1)
    path = tmp_path / "fork.pt"
    lab.run_cell(**kwargs, flip_telemetry_window=(2, 7),
                 checkpoint_path=path, checkpoint_step=4, stop_at_checkpoint=True)
    resumed = lab.run_cell(**kwargs, flip_telemetry_window=(2, 7), resume_from=path)
    assert {k: v for k, v in resumed.items() if k != "wall_s"} == {
        k: v for k, v in on.items() if k != "wall_s"}


def test_empty_window():
    tr = lab.BiVote(lab.Tiny(d=4, layers=1, heads=1), flip_telemetry_window=(2, 4))
    result = tr.flip_telemetry_summary()
    assert result["total_window_flips"] == 0
    assert result["thrasher_flip_share"] == result["mover_flip_share"] == 0
    assert result["locked_weight_share"] == 1
    assert result["weight_class_shares"] == {"thrashers": 0, "movers": 0, "locked": 1}


@pytest.mark.parametrize("window", [(0, 2), (3, 2), (1.5, 2), [1, 2]])
def test_invalid_window(window):
    with pytest.raises(ValueError, match="flip_telemetry_window"):
        lab.run_cell("add", "bin-bivote", steps=2, flip_telemetry_window=window)


def test_swap_events_count_even_if_bit_flips_twice():
    model = lab.Tiny(d=4, layers=1, heads=1)
    tr = lab.BiVote(model, kawasaki=True, tau=50, gamma=1,
                    eta0=0, eta_min=0, flip_telemetry_window=(1, 1))
    tr.state[0].zero_()
    tr.evid[0].zero_()
    tr.evid[0][0, 0] = 60
    # Force a swap immediately reversing the ordinary flip in column zero.
    def masks(st, e, threshold):
        up = torch.zeros_like(st, dtype=torch.bool)
        dn = torch.zeros_like(st, dtype=torch.bool)
        up[0, 1] = dn[0, 0] = True
        return up, dn
    tr._kawasaki_masks = masks
    tr.layers[0].weight.grad = torch.zeros_like(tr.layers[0].weight)
    tr.finish(model)
    assert tr._window_flip_counts[0][0, :2].tolist() == [2, 1]
    assert tr.flip_telemetry_summary()["total_window_flips"] == 3
