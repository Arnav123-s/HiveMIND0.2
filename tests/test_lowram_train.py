"""S-W15. Exercise all 48 projections at small width without an external export."""
import os
from pathlib import Path
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training/experiments"), str(ROOT / "bench/cpu")]
import bench_device as bench
import ondevice as device


@pytest.fixture
def checkpoint(monkeypatch):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    tiny = device.train.Tiny
    model = tiny(dim=32)
    shared = {k: v for k, v in model.state_dict().items() if v.ndim == 1 or k == "tok.weight"}
    layers = []
    for q in model.qlinears():
        n, k = q.weight.shape
        a = (torch.rand(n)+1) / k**.5
        bits = torch.randint(2, (n, k), dtype=torch.uint8)
        layers.append((np.packbits(bits.numpy(), axis=1), a, -a/2))
    monkeypatch.setattr(device, "load_p3b", lambda *args, **kw: (layers, shared, {"packed_sha256": "1" * 64}))
    monkeypatch.setattr(device.train, "Tiny", lambda **kw: tiny(dim=32, **kw))
    yield layers
    torch.set_num_threads(previous)


def test_prefix_storage_and_borrowed_weights(checkpoint):
    dense, _, _ = device.load(".", rescue=True)
    model, _, _ = device.load(".", rescue=True, low_ram=True)
    frozen = model.qlinears()[:-4]
    assert len(frozen) == 44 and all(q.weight.is_meta for q in frozen)
    assert len({q.workspace.data_ptr() for q in frozen}) == 1
    assert frozen[0].workspace.numel() == 4 * 32**2
    for q, ref in zip(frozen, dense.qlinears()[:-4], strict=True):
        assert bench.digest([q.materialize()]) == bench.digest([ref.weight])
    assert all(q.weight.requires_grad and not q.weight.is_meta for q in model.qlinears()[-4:])
    with pytest.raises(RuntimeError, match="backward"):
        frozen[0](torch.zeros(1, 32, requires_grad=True))
    with pytest.raises(ValueError, match="anchored"):
        device.load(".", low_ram=True)


@pytest.mark.parametrize("control", [False, True])
def test_streamed_fallback_and_voting_match_stock_adam(checkpoint, control):
    def run(low_ram):
        model, u, _ = device.load(".", rescue=True, control=control, low_ram=low_ram)
        trace = []

        def observe(m, u):
            state = [v for p in u.opt.state.values() for v in p.values()]
            trace.append((u.step_n, u.flips, u.margin_scale, bench.digest([
                *device.overlay(u).values(), *state, *u.bits, *u.evid,
                *(q.weight for q in u.layers), *(q.weight.grad for q in u.layers)])))

        losses = device.adapt(model, u, bytes(range(256))*4 + b"x", observe=observe)
        assert len(trace) == 8
        return losses, trace

    assert run(True) == run(False)


@pytest.mark.skipif(not os.getenv("P3B"), reason="requires authenticated P3b export")
def test_full_probe_rejection_replays_every_step(monkeypatch, tmp_path):
    from update_kernels import UpdateKernels

    export = Path(os.environ["P3B"])
    seed, offset = bench.WINDOWS[0]
    _, expected = bench.replay(export, seed, offset, False, tmp_path, rescue=True, simd="scalar",
                               low_ram=True)
    if not UpdateKernels("auto").fast_prefix:
        pytest.skip("requires AVX-512 prefix")
    calls = []

    def mismatch(self, layer, x):
        calls.append(layer)
        return x.new_zeros(8, 128, layer.weight.size(0))

    monkeypatch.setattr(UpdateKernels, "frozen_mm", mismatch)
    dest = tmp_path / "fallback"
    dest.mkdir()
    _, actual = bench.replay(export, seed, offset, False, dest, rescue=True, simd="auto",
                             low_ram=True)
    assert len(calls) == 1 and actual == expected


def test_malformed_packed_prefix_is_rejected(checkpoint):
    raw, a, b = checkpoint[0]
    checkpoint[0] = raw[:, ::-1], a, b
    with pytest.raises(ValueError, match="invalid packed projection"):
        device.load(".", rescue=True, low_ram=True)


def test_persistent_streaming_resume_and_rollback_match_eager(checkpoint, tmp_path):
    from update_store import UpdateStore

    (tmp_path / "p3b_eval_slice.bin").write_bytes(bytes(2048))
    data = bytes(range(256)) * 4 + b"x"
    probe = torch.arange(32)[None]

    def run(name, **options):
        def reopen():
            return UpdateStore(tmp_path, tmp_path / name, **options)

        store = reopen()
        assert all(q.weight.is_meta == options.get("low_ram", True)
                   for q in store.model.qlinears()[:-4])
        losses = store.advance(data)
        first = store.save()
        losses += store.advance(data[::-1], replay=True, stop=4)
        store.save()
        store = reopen()
        losses += store.advance(data[::-1], replay=True)
        final = store.save()
        with torch.no_grad():
            logits = bench.digest([store.model(probe)])
            store.rollback(first)
            restored = bench.digest([store.model(probe)])
        return losses, first, final, logits, restored

    assert run("streamed") == run("dense", low_ram=False)
