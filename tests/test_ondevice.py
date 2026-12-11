"""Fast S-W8 invariants. Run bench_device.py separately for the trained P3b gates."""
import hashlib
import math
from pathlib import Path
import sys

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training" / "experiments"), str(ROOT / "bench" / "cpu")]
import ondevice as device
import bench_device as bench
from checkpoint_inputs import p3b_inputs
from p3_engine import ExportError, _last_block

train = device.train


@pytest.fixture
def pair():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        def make(control):
            torch.manual_seed(7)
            model = train.Tiny(layers=3, dim=32)
            u = device.LastBlock(model, 7, control=control)
            with torch.no_grad():
                for b, a, offset in zip(u.bits, u.alpha, u.beta):
                    b.random_(2)
                    a.mul_(torch.empty_like(a).uniform_(0.7, 1.2))
                    offset.mul_(0.8)
                u.install()
            return model, u
        yield make(True), make(False)
    finally:
        torch.set_num_threads(old)


def test_eight_step_equivalence_and_no_votes(pair, monkeypatch):
    (ref, voter), (model, fast) = pair
    assert not fast.evid and len(voter.evid) == 4
    assert all(torch.count_nonzero(t) == 0 for t in voter.evid)
    assert fast.opt.param_groups[0]["lr"] == 0.00025
    assert sum(p.numel() for p in device.overlay(fast).values()) == 22 * 32
    for g, a0 in zip(fast.opt.param_groups[1:], fast.alpha_0, strict=True):
        assert g["lr"] == 0.25 * 0.015 * a0[0].item()
    frozen = [p for p in model.parameters() if not p.requires_grad]
    assert {n for n, p in model.named_parameters() if p.requires_grad} == {
        "blocks.2." + n for n, _ in model.blocks[2].named_parameters()}
    original = bench.digest(frozen + fast.bits)
    data = bytes(range(256))*4 + b"x"
    records = []

    def trace(m, u):
        assert not u.flips
        moments = [u.opt.state[p][k] for g in u.opt.param_groups for p in g["params"]
                   for k in ("step", "exp_avg", "exp_avg_sq")]
        records.append((bench.digest(m.parameters()), bench.digest(device.overlay(u).values()),
                        bench.digest(moments), bench.digest(u.bits)))

    losses = device.adapt(ref, voter, data, observe=trace)
    monkeypatch.setattr(train, "ns3", lambda *a: pytest.fail("shortcut voted"))
    assert device.adapt(model, fast, data, observe=trace) == losses
    assert records[:8] == records[8:] and records[0][1] != records[7][1]
    assert bench.digest(frozen + fast.bits) == original and all(p.grad is None for p in frozen)
    assert all(p.weight.grad is not None for p in model.qlinears()[-4:])
    with pytest.raises(ValueError, match="eight fresh"):
        fast.finish(done=1.)


def test_bound_and_schedule_guard(pair):
    (_, control), (_, fast) = pair
    increments = [math.ceil(3*(3 - 1.5*(i+1)/8)*1.05**max(0, i-2)) for i in range(8)]
    assert increments == [9, 8, 8, 8, 7, 7, 7, 6]
    assert sum(increments) < control.tau
    for u in (control, fast):
        u.margin_scale = 1.
        with pytest.raises(ValueError):
            u.finish(done=0.125)
        u.eta0 = 12
        with pytest.raises(ValueError):
            u.finish()


def test_zero_supervision_and_nonfinite_guard(pair, monkeypatch):
    _, (model, fast) = pair
    monkeypatch.setattr(train, "chunked_margin_gated_loss",
                        lambda *args: (torch.tensor(float("nan")), 1., 1.))
    with pytest.raises(FloatingPointError):
        device.adapt(model, fast, bytes(1025))
    assert fast.step_n == 0


def test_fresh_windows_and_holdout_exclusion(tmp_path):
    r = (ROOT / "README.md").read_bytes()
    assert hashlib.sha256(r).hexdigest() == bench.README_SHA
    for seed, offset in bench.WINDOWS:
        x, y = device.windows(r[offset:offset+1025])
        a, b = device.windows(r[offset+1024:offset+2049])
        assert x.shape == y.shape == a.shape == b.shape == (8, 128)
        assert torch.equal(y[:-1, -1], x[1:, 0])
        assert y[-1, -1] == a[0, 0] and b[0, 0] == r[offset+1025]
    with pytest.raises(ValueError):
        device.windows(b"x" * 1024)
    held = tmp_path / "p3b_eval_slice.bin"
    held.write_bytes(r[:4096])
    with pytest.raises(ValueError, match="holdout"):
        device.run(tmp_path, held, tmp_path / "bad.npz", threads=1)
    (tmp_path / "p3b_hashes.txt").write_text("wrong")
    with pytest.raises(ValueError, match="hash list"):
        p3b_inputs(tmp_path)


def test_overlay_roundtrip_rejects_mismatch_or_bad_values(tmp_path):
    layers = [(None, torch.ones(4), torch.zeros(4)) for _ in range(48)]
    shared = {f"blocks.11.ln{i}.{p}": torch.zeros(4) for i in (1, 2) for p in ("weight", "bias")}
    arrays = {k: np.ones(4, np.float32) for k in shared}
    for i in range(44, 48):
        arrays[f"alpha_{i}"] = np.full(4, 1.5, np.float32)
        arrays[f"beta_{i}"] = np.full(4, -0.5, np.float32)
    path = tmp_path / "overlay.npz"
    def write():
        np.savez(path, packed_sha256="base", base_sha256=device.P3B_HASHES, **arrays)
    write()
    _last_block(path, layers, shared, "base")
    assert layers[43][1][0] == 1 and layers[44][1][0] == 1.5
    assert layers[47][2][0] == -0.5 and all(torch.all(v == 1) for v in shared.values())
    with pytest.raises(ExportError):
        _last_block(path, layers, shared, "other")
    arrays["alpha_44"][1] = np.nan
    write()
    with pytest.raises(ExportError):
        _last_block(path, layers, shared, "base")
    del arrays["alpha_44"]
    write()
    with pytest.raises(ExportError):
        _last_block(path, layers, shared, "base")


def test_cold_and_cross_domain_failures_are_independent():
    assert bench.cold_gate([2., 2.001, 2.002, 2.004])["passed"]
    assert not bench.cold_gate([2., 2.002, 2.003, 2.004])["passed"]
    assert not bench.cold_gate([2., 2.002, 2.003, 1.99])["passed"]
    assert bench.cold_gate([2., 2., 2., 2.])["passed"]
    names = list(bench.TOPICS) + list(bench.FORMATS)
    assert len(names) >= 10 and len(set(bench.TOPICS.values())) == len(bench.TOPICS)
    s = np.full((9, len(names)+1), 2.)
    s[-1, 2] += .006
    report = bench.drift_report(s, names)
    assert report["gates"]["domain_mean"] and not report["gates"]["domain_max"]
    s[-1, 1:] += .007
    assert not bench.drift_report(s, names)["gates"]["domain_mean"]
