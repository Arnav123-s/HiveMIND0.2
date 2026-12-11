"""S-W10 regression tests. Build libhm_cpu.so with make -C bench/cpu check-engine."""
from pathlib import Path
import subprocess
import sys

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
    # One real-shape frozen block and one active block. No external checkpoint.
    model = device.train.Tiny(layers=2)
    kernels = UpdateKernels(backend) if backend else None
    u = device.AnchoredLastBlock(model, 7, kernels=kernels)
    for bits in u.bits:
        bits.random_(2)
    u.install()
    if mismatch:
        kernels.fast_prefix = True
        kernels.mm = lambda a, b: a.new_zeros(a.size(0), b.size(1))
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
