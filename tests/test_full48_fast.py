"""S-W17 FP32 dispatch, QR lifetime and exact restart equivalence."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
CPU = ROOT / "bench/cpu"
sys.path[:0] = [str(ROOT / "training/experiments"), str(CPU)]
import full48
import ondevice
import subspace_ns3 as sub
import update_kernels as native
import update_store


@pytest.fixture(scope="module", autouse=True)
def library():
    subprocess.run(["make", "-C", str(CPU), "libhm_cpu.so"], check=True)
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def kernels():
    k = native.UpdateKernels("auto")
    if not k.fast_prefix:
        pytest.skip("needs AVX-512 and MKL")
    k.check_forward = True
    return k


@pytest.mark.parametrize("n,k", native.P3.shapes[:4])
def test_forward_and_both_gradients(kernels, n, k):
    torch.manual_seed(27)
    layer = ondevice.train.QLinear(k, n)
    project = sub.Projections(kernels)
    for _ in range(2):  # first use and cached dispatch
        x = torch.randn(1, 128, k, requires_grad=True)
        dy = torch.randn(1, 128, n)
        rng = torch.get_rng_state()
        layer.weight.grad = None
        out = project(layer, x)
        out.backward(dy)
        assert native._identical(out[0], x[0] @ layer.weight.T)
        assert native._identical(x.grad[0], dy[0] @ layer.weight)
        assert native._identical(layer.weight.grad, dy[0].T @ x[0])
        project.vote(layer, layer.weight.grad)
        assert torch.equal(rng, torch.get_rng_state())
    assert len(kernels.verified) + len(kernels.disabled) == 3


@pytest.mark.parametrize("transpose", [False, True])
def test_nonuniform_panels_and_short_tail(kernels, transpose):
    # These synthetic cuts differ from the original 192-term order.
    x, w = torch.ones(128, 768), torch.zeros(768, 768)
    if transpose:
        w = w.T
    ends = np.array([256, 512, 736, 768], dtype=np.int32)
    for col, j in enumerate([192, 256, 512, 736]):
        w[j-1:j+2, col] = torch.tensor([2.**28, -2.**28, 1.])
    out = kernels._ordered_mm(x, w, ends)
    assert torch.equal(out[:, :4], torch.tensor([1., 0., 0., 0.]).expand(128, 4))
    assert out.is_contiguous()
    for invalid in ([256, 256, 768], [0, 768], [256, 769], []):
        with pytest.raises(RuntimeError, match="failed"):
            kernels._ordered_mm(x, w, np.array(invalid, dtype=np.int32))


def test_mismatch_on_real_input_disables_only_that_layout(kernels, monkeypatch):
    a = torch.randn(128, 768)
    b = torch.randn(768, 768)
    attempts = []

    def wrong(x, w, ends):
        attempts.append(x is a)
        result = x @ w
        if x is a:
            result.view(torch.int32)[0, 0] ^= 1
        return result

    monkeypatch.setattr(kernels, "_ordered_mm", wrong)
    for _ in range(2):
        assert native._identical(kernels.backward_mm(a, b), a @ b)
    assert attempts == [False, True]
    assert len(kernels.disabled) == 1 and not kernels.orders
    kernels.backward_mm(a, b.T)
    assert attempts == [False, True, False, True]


def test_bad_probe_and_zero_gradient_cannot_enable_dispatch(kernels, monkeypatch):
    a = torch.zeros(128, 768)
    b = torch.randn(768, 768)
    assert not kernels.backward_mm(a, b).count_nonzero()
    assert not kernels.orders and not kernels.verified
    monkeypatch.setattr(kernels, "_ordered_mm", lambda x, w, ends: torch.zeros_like(a))
    a.normal_()
    assert native._identical(kernels.backward_mm(a, b.T), a @ b.T)
    assert not kernels.orders and kernels.disabled
    assert not native._identical(torch.tensor([0.]), torch.tensor([-0.]))


@pytest.mark.parametrize("n,k", native.P3.shapes[:4])
def test_reused_qr_matches_allocating_rx(n, k):
    torch.manual_seed(3)
    cache = {}
    previous = None
    for rank in (128, 35, 0, 128):
        x, dy = torch.randn(128, k), torch.randn(128, n)
        dy[rank:] = 0
        dy[:, :16] = 0
        dy[:, 16:24] *= 1e-10
        expected = sub.subspace_ns3(x, dy)
        actual = sub.subspace_ns3(x, dy, scratch=cache)
        assert native._identical(actual, expected)
        assert actual.stride() == expected.stride()
        buffers = vars(next(iter(cache.values())))
        current = {name: buf.data_ptr() for name, buf in buffers.items()}
        if previous is not None:
            assert current == previous
        previous = current
        for buf in buffers.values():
            buf.fill_(float("nan"))  # every byte used next time must be overwritten
    assert len(cache) == 1


def test_eight_updates_and_snapshot_match_allocating_path(tmp_path, monkeypatch):
    data = bytes(range(256))*4 + b"X"

    def run(name):
        torch.manual_seed(17)
        model = ondevice.train.Tiny(layers=2, dim=16)
        u = ondevice.FullModel(model, 7, native.UpdateKernels("scalar"))
        u.restore_base([(np.packbits((q.weight.detach().numpy() > 0), axis=1), a, -.5*a)
                        for q, a in zip(u.layers, u.alpha_0)])
        states = []
        for step in range(1, 9):
            full48.train_steps(u, data, stop=step)
            states.append(update_store.fingerprint(u))
        return states, update_store.save(tmp_path / name, u, data)

    monkeypatch.delenv("HM_FULL48_FAST", raising=False)
    actual = run("fast.npz")
    monkeypatch.setenv("HM_FULL48_FAST", "0")
    assert run("original.npz") == actual
