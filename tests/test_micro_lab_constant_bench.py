"""Build-only tests for the original constant exit actuator and locked bench."""
from collections import Counter
import random

import pytest
import torch

from training.experiments import micro_lab as lab


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_plain_parent_digest():
    # Measured at 5291ed9 with Torch 2.15.0+cpu, full marker probe.
    kw = dict(task="mix5", trainer="bin-muonbivote", steps=4, dim=64,
              seed=101, held_n=8, eval_every=2, state_digest=True)
    result = lab.run_cell(**kw, arm="PLAIN")
    assert result["state_digest"] == "b886ec2283b87a8099b7b406e6893a56c749bbbfb85feef5f725b0ccc3b7e0cd"
    assert "constant_gains" not in result and "arm" not in result


def test_constant_actuator():
    torch.manual_seed(101)
    model = lab.Tiny()
    initial = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    rng = torch.get_rng_state()
    x = torch.tensor([[1, 49, 61], [2, 50, 61]])
    expected = model(x)
    model.enable_constant_gains()
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in initial.items())
    assert torch.equal(model(x), expected)
    assert len(model.qlinears()) == 12
    assert sum(p.numel() for p in model.dose_head.parameters()) == 260
    with torch.no_grad():
        model.dose_head.bias.copy_(torch.tensor([-1., -.1, .2, 1.]))
    table = model.doses(model.tok(x[:, 0]))
    assert table.dtype == torch.float32
    torch.testing.assert_close(table, torch.tensor([[.5, .9, 1.2, 1.5]]).expand(2, 4))
    h = torch.randn(2, 3, 64)
    block = model.blocks[0]
    gains = table.repeat_interleave(16, dim=-1)[:, None, :]
    torch.testing.assert_close(block(h, doses=table), h + (block(h) - h) * gains,
                               atol=1e-6, rtol=1e-5)
    assert torch.equal(table, model.doses(torch.randn_like(model.tok(x[:, 0]))))


def test_locked_profile():
    rng = random.Random(101)
    rows = list(lab.mix_examples(rng, 256, locked=True))
    markers = {m: t for t, m in lab.MIX_MARKERS.items()}
    assert Counter(markers[p[0]] for p, _ in rows) == lab.LOCKED_MIX_COUNTS
    for p, answer in rows:
        if p[0] == lab.MIX_MARKERS["mul"]:
            a, b = map(int, p[1:].split("|"))
            assert 10 <= a <= 99 and 0 <= b <= 9 and str(a*b) == answer
    held = lab.mix_held_set(2048, locked=True)
    assert len(held["mul"]) == 900
    assert len(set(held["mul"])) == 900
    assert set(lab.marker_probe_pairs(locked=True)) == {
        (a, b) for a in range(10, 100) for b in range(10)}
    assert all(len(held[t]) == 2048 for t in lab.TASKS if t != "mul")


def test_constant_pairing_and_resume(monkeypatch, tmp_path):
    original = lab.BiVote
    batch = lab.make_batch
    snapshots, streams = [], []
    class Capture(original):
        def __init__(self, model, **kwargs):
            super().__init__(model, **kwargs)
            snapshots.append((
                {n: p.detach().numpy().tobytes() for n, p in model.named_parameters()
                 if not n.startswith("dose_head.")},
                [t.numpy().tobytes() for t in self.state + self.evid],
                self.rng.get_state().numpy().tobytes(),
                torch.get_rng_state().numpy().tobytes()))
    def capture_batch(*args, **kwargs):
        x, y = batch(*args, **kwargs)
        streams.append((x.numpy().tobytes(), y.numpy().tobytes()))
        return x, y
    probe = lab.marker_probe_pairs(8, locked=True)
    monkeypatch.setattr(lab, "marker_probe_pairs", lambda **kw: probe)
    monkeypatch.setattr(lab, "BiVote", Capture)
    monkeypatch.setattr(lab, "make_batch", capture_batch)
    kw = dict(task="mix5", trainer="bin-muonbivote", steps=2, seed=202,
              held_n=8, eval_every=1, mix_profile="locked", state_digest=True)
    plain = lab.run_cell(**kw)
    plain_stream = streams.copy()
    streams.clear()
    constant = lab.run_cell(**kw, arm="CONSTANT")
    assert snapshots[0] == snapshots[1]
    assert plain_stream == streams
    assert constant["arm"] == "CONSTANT"
    assert set(plain) <= set(constant)
    assert constant["constant_gains"] != [1.] * 4
    assert all(.5 <= gain <= 1.5 for gain in constant["constant_gains"])
    path = tmp_path / "constant.pt"
    lab.run_cell(**kw, arm="CONSTANT", checkpoint_path=path, checkpoint_step=1,
                 stop_at_checkpoint=True)
    resumed = lab.run_cell(**kw, arm="CONSTANT", resume_from=path)
    assert {k:v for k,v in resumed.items() if k != "wall_s"} == {
        k:v for k,v in constant.items() if k != "wall_s"}
    with pytest.raises(ValueError, match="configuration mismatch"):
        lab.run_cell(**kw, resume_from=path)
