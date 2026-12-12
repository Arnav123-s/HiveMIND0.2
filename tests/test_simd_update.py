"""S-W10 regression tests. Build libhm_cpu.so with make -C bench/cpu check-engine."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
CPU = ROOT / "bench/cpu"
sys.path[:0] = [str(ROOT / "training/experiments"), str(CPU)]
import bench_device as bench
import ondevice as device
from update_kernels import UpdateKernels
from bench_simd_update import summarize


@pytest.fixture(scope="module", autouse=True)
def library():
    subprocess.run(["make", "-C", str(CPU), "libhm_cpu.so"], check=True)
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_opt_in(tmp_path):
    with pytest.raises(ValueError, match="anchored"):
        device.load(tmp_path, simd="auto")
    with pytest.raises(ValueError, match="without voting"):
        device.load(tmp_path, rescue=True, control=True, simd="auto")


@pytest.mark.parametrize("backend", ["scalar", "auto"])
def test_dirty_rows_and_bad_inputs(backend):
    kernels = UpdateKernels(backend)
    for width in (1, 17, 768, 3072):
        b = torch.randint(2, (37, width), dtype=torch.uint8)
        b[0].zero_()
        b[1].fill_(1)
        a, bias = torch.randn(2, 37)
        bias[0] = -0.
        g = torch.randn(37, width)
        out = torch.empty_like(g)
        kernels.install(b, a, bias, out)
        expected = a[:, None] * b + bias[:, None]
        assert bench.digest([out]) == bench.digest([expected])
        assert bench.digest([kernels.masked_sum(b, g)]) == bench.digest([(g*b).sum(1)])
    with pytest.raises(ValueError):
        kernels.install(b, a.half(), bias, out)
    with pytest.raises(ValueError):
        kernels.masked_sum(b, g.T)


def trajectory(backend, *, mismatch=False):
    torch.manual_seed(21)
    # A probe block, a second frozen block and the active block.
    model = device.train.Tiny(layers=3)
    kernels = UpdateKernels(backend) if backend else None
    u = device.AnchoredLastBlock(model, 7, kernels=kernels)
    if mismatch:
        kernels.fast_prefix = True
        kernels.frozen_mm = lambda layer, x: x.new_zeros(8, 128, layer.weight.size(0))
    for i, layer in enumerate(model.qlinears()[:-4]):
        n, k = layer.weight.shape
        bits = torch.randint(2, (n, k), dtype=torch.uint8)
        a = torch.rand(n) / (k**0.5)
        b = -a / 2
        if kernels:
            raw = np.packbits(bits.numpy(), axis=1)
            # A failed probe must restore every deferred matrix before
            # the first loss. The step digest below includes those weights.
            defer = mismatch and i >= 4
            if defer:
                layer.weight.fill_(float("nan"))
            kernels.install_frozen(layer, raw, a, b, defer=defer)
            if defer:
                assert layer.weight.isnan().all()
        else:
            layer.weight.copy_(a[:, None] * bits + b[:, None])
    for bits in u.bits:
        bits.random_(2)
    u.install()
    steps = []

    def observe(m, update):
        moments = [t for state in update.opt.state.values() for t in state.values()]
        steps.append((update.margin_scale, update.flips,
                      bench.digest([*m.parameters(), *device.overlay(update).values(),
                                    *moments, *update.bits, *(q.weight.grad for q in update.layers)])))

    data = bytes(range(256))*4 + b"x"
    losses = device.adapt(model, u, data, observe=observe)
    assert len(steps) == 8
    if mismatch:
        assert not kernels.fast_prefix
    return losses, steps


def test_exact_forward_backward_and_blas_fallback():
    ref = trajectory(None)
    assert trajectory("scalar") == ref
    assert trajectory("auto") == ref
    assert trajectory("auto", mismatch=True) == ref


def test_packed_prefix_all_shapes():
    kernels = UpdateKernels("auto")
    if kernels.backend != "avx512":
        pytest.skip("AVX-512 prefix kernel unavailable")
    torch.manual_seed(77)
    kernels.fast_prefix = True
    for n, k in [(2304, 768), (768, 768), (3072, 768), (768, 3072)]:
        layer = device.train.QLinear(k, n).requires_grad_(False)
        bits = torch.randint(2, (n, k), dtype=torch.uint8)
        a = torch.rand(n)
        bias = torch.randn(n)
        raw = np.packbits(bits.numpy(), axis=1)
        kernels.install_frozen(layer, raw, a, bias)
        x = torch.randn(8, 128, k)
        reference = kernels.mm(x.view(-1, k), layer.weight.T)
        assert bench.digest([kernels.frozen_mm(layer, x)]) == bench.digest([reference])
        scored = kernels.packed_mm(x.view(2, 512, k), raw, a, bias)
        assert scored.shape == (2, 512, n) and bench.digest([scored]) == bench.digest([reference])
        with pytest.raises(ValueError):
            kernels.packed_mm(x[:1], raw, a, bias)
        layer.weight.zero_()
        assert kernels.frozen_mm(layer, x).count_nonzero() == 0


@pytest.mark.parametrize("n,k", [(2304, 768), (768, 768), (3072, 768), (768, 3072)])
def test_single_window_matches_full_fp32_packing(n, k):
    kernels = UpdateKernels("auto")
    if kernels.backend != "avx512":
        pytest.skip("AVX-512 prefix kernel unavailable")
    torch.manual_seed(23)
    bits = torch.randint(2, (n, k), dtype=torch.uint8)
    alpha, beta = torch.rand(n), torch.randn(n)
    packed = np.packbits(bits.numpy(), axis=1), alpha, beta
    layer = device._FrozenLinear(k, n, packed, torch.empty(n*k))
    x = torch.randn(1, 128, k)
    w = layer.materialize()
    # 1,024 rows still go through the original complete FP32 transpose.
    full = x[0].repeat(8, 1)
    expected = kernels.mm(full, w.T)[:128].view(torch.int32)
    kernels.scratch = None
    assert torch.equal(kernels.frozen_mm(layer, x)[0].view(torch.int32), expected)
    assert torch.equal(kernels.mm(x[0], w.T).view(torch.int32), expected)
    assert kernels.scratch is None
    # Re-read live trainable rows on every call, including a changed panel.
    w[-1, -1] += 1.
    changed = kernels.mm(x[0], w.T).view(torch.int32)
    assert not torch.equal(changed, expected)
    assert torch.equal(changed, kernels.mm(full, w.T)[:128].view(torch.int32))


def test_single_window_falls_back_on_projection_mismatch(monkeypatch):
    kernels = UpdateKernels("auto")
    kernels.fast_prefix = True
    n = k = 768
    packed = np.full((n, k//8), 255, np.uint8), torch.ones(n), torch.zeros(n)
    layer = device._FrozenLinear(k, n, packed, torch.empty(n*k))
    x = torch.ones(1, 128, k)
    monkeypatch.setattr(kernels, "frozen_mm", lambda layer, x: torch.zeros_like(x))
    assert torch.equal(kernels.project(layer, x), layer(x))
    assert not kernels.fast_prefix


def test_backward_rejects_wrong_reduction(monkeypatch):
    kernels = UpdateKernels("auto")
    a, b = torch.randn(12, 7), torch.randn(7, 11)
    monkeypatch.setattr(kernels, "mm", lambda x, y: torch.zeros(12, 11))
    assert torch.equal(kernels.backward_mm(a, b), a @ b)
    monkeypatch.setattr(kernels, "mm", lambda *a: pytest.fail("retried incompatible shape"))
    assert torch.equal(kernels.backward_mm(a, b), a @ b)


def test_wall_gate_counts_loading_and_saving():
    def run(wall, updates):
        return dict(wall_s=wall, updates_s=updates, load_s=wall-updates-.01, save_s=.01,
                    process_wall_s=wall+1, peak_rss_bytes=500)

    rows = [dict(w8b=run(1., .9), w10=run(.51, .3)) for _ in range(5)]
    assert not summarize(rows)["wall_passed"]
    for row in rows[:3]:
        row["w10"] = run(.5, .3)
    assert summarize(rows)["wall_passed"]
