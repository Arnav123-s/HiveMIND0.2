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
def pair(request):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        def make(control):
            torch.manual_seed(7)
            model = train.Tiny(layers=3, dim=32)
            cls = getattr(request, "param", device.LastBlock)
            u = cls(model, 7, control=control)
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


@pytest.mark.parametrize("pair", [device.AnchoredLastBlock], indirect=True)
def test_rescue_keeps_row_means_and_norm_biases_during_exact_replay(pair):
    data = bytes(range(256)) * 4 + b"x"
    traces = []
    for model, u in pair:
        assert all(not p.requires_grad for norm in (u.model.ln1, u.model.ln2)
                   for p in norm.parameters())
        frozen = [p for p in model.parameters() if not p.requires_grad]
        original = bench.digest(frozen + u.bits)
        before = bench.digest(device.overlay(u).values())
        qkv = bench.digest([u.alpha[0], u.beta[0], u.layers[0].weight])
        means = [q.weight.detach().double().mean(1) for q in u.layers]
        trace = []

        def observe(m, update):
            assert update.flips == 0 and bench.digest(frozen + update.bits) == original
            assert all(p.grad is None for p in frozen)
            assert bench.digest([update.alpha[0], update.beta[0], update.layers[0].weight]) == qkv
            for layer, mean in zip(update.layers, means, strict=True):
                torch.testing.assert_close(layer.weight.double().mean(1), mean, atol=5e-8, rtol=0.)
            moments = [update.opt.state[p][key] for group in update.opt.param_groups
                       for p in group["params"] for key in ("step", "exp_avg", "exp_avg_sq")]
            assert all(step.item() == update.step_n for step in moments[::3])
            assert all(avg.count_nonzero() > 0 for avg in moments[1::3])
            trace.append((bench.digest(device.overlay(update).values()), bench.digest(moments)))

        losses = device.adapt(model, u, data, observe=observe)
        assert [state for state, _ in trace[:2]] == [before, before]
        assert len({before, *(state for state, _ in trace[2:])}) == 7
        assert len(set(moments for _, moments in trace)) == 8
        traces.append((losses, trace))
    assert traces[0] == traces[1]


@pytest.mark.parametrize("pair", [device.AnchoredLastBlock], indirect=True)
def test_rescue_differentiates_the_constrained_rows(pair):
    _, (_, u) = pair
    # Vary the density within a matrix, including the zero-contrast extremes.
    bits = u.bits[1]
    bits[0].zero_()
    bits[1].fill_(1)
    gradient = torch.randn_like(u.layers[1].weight)
    u.begin()
    u._row_gradients(1, gradient)
    centered = bits.float() - bits.float().mean(1, keepdim=True)
    expected = (centered * gradient).sum(1)
    torch.testing.assert_close(u.alpha[1].grad, expected)
    assert u.beta[1].grad is None


@pytest.mark.parametrize("pair", [device.AnchoredLastBlock], indirect=True)
def test_rescue_clamps_scale_before_reconstructing_offset(pair, monkeypatch):
    _, (_, u) = pair
    a, b = u.alpha[1], u.beta[1]
    with torch.no_grad():
        b[0] = a[0]
        b[1] = -2 * a[1]
    u.begin()
    u.step_n = 3
    p, a_base, b_base = u.anchors[0]
    monkeypatch.setattr(u.opt, "step", lambda: a.fill_(-1.))
    u._adam_install()
    assert (a >= train.LOCKED["alpha_clamp"][0] * u.alpha_0[1]).all()
    assert (b >= -2 * a).all() and (b <= a).all()
    torch.testing.assert_close(a * p + b, a_base * p + b_base, atol=1e-7, rtol=0.)


def test_suite_summaries_cover_every_seed_and_both_processes():
    names = [*bench.TOPICS, *bench.FORMATS]
    rows = np.zeros((9, 16))
    rows[2, 1] = .004
    rows[8, 1:3] = .005, .005001
    results = {seed: bench.drift_report(rows, names) for seed, _ in bench.WINDOWS}
    summary = bench.domain_summary(results)
    assert summary["across_45_comparisons"]["above_limit"] == 3
    for row in summary["per_seed"].values():
        assert row["first_max_breach"] == 8
        assert set(row["cold_domain_failures"]) == {names[0]}
    timings = {"7": {"pairs": [{"w8": {"peak_rss_bytes": 5},
                                "control": {"peak_rss_bytes": 2_000_000_000}}]}}
    rss = bench.peak_summary(timings, {"peak_rss_bytes": 10}, 15)
    assert rss["peak_rss_bytes"] == 2_000_000_000 and not rss["passed"]
