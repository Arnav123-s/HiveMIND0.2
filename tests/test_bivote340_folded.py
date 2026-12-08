"""Exact algebra, integer arithmetic, dispatch, replay and paired timing."""
from fractions import Fraction as Q
import copy

import numpy as np
import pytest
import torch

from training.experiments import train as CH
from training.experiments.bivote340 import folded, prescreen, run


@pytest.mark.parametrize("values,norm", [
    ([[1, 2, 2], [4, 0, 0]], 5),
    ([[3, 4, 0], [0, 0, 0]], 5),
    ([[0, 0, 0], [0, 0, 0]], 0),
])
def test_pruned_matches_unpruned_and_full_exactly(values, norm):
    x = np.array(values, dtype=object)
    x = np.vectorize(Q, otypes=[object])(x) / (Q(norm) + Q(1, 10**8))
    g0 = x @ x.T
    eye = np.eye(x.shape[0], dtype=int).astype(object)
    a, b, c = map(Q, ("3.4445", "-4.7750", "2.0315"))

    def multiplier(g, g2):
        return a * eye + b * g + c * g2

    count = 0

    def mm(a, b):
        nonlocal count
        count += 1
        return a @ b

    pruned = folded.pruned_coupled(g0, multiplier, mm, lambda m: m.T)
    assert count == 9
    gram, p = g0, eye
    full = x
    for _ in range(3):
        m = multiplier(gram, gram @ gram)
        gram = m @ gram @ m.T
        p = m @ p
        # Independent standard full-table recurrence, including its add order.
        g = full @ full.T
        full = a * full + (b * g + c * (g @ g)) @ full
    np.testing.assert_array_equal(pruned, p)
    np.testing.assert_array_equal(pruned @ x, full)
    np.testing.assert_array_equal(gram, full @ full.T)


def test_round_nearest_even_signed_and_exact_limbs():
    x = torch.tensor([-127., -2.5, -1.5, -.5, .5, 1.5, 2.5, 127.])
    codes, scale = folded._quantize(x, 127, torch.int8)
    assert scale == 1
    assert codes.tolist() == [-127, -2, -2, 0, 0, 2, 2, 127]
    x = torch.arange(-folded.LIMIT, folded.LIMIT + 1, dtype=torch.int32).to(torch.int16)
    hi, lo = folded._limbs(x)
    assert torch.equal(hi.int() * 256 + lo.int(), x.int())
    a = x[:12].reshape(3, 4)
    b = x[-20:].reshape(4, 5)
    accum = folded._int16_mm(a, b)
    assert accum.dtype == torch.int64
    assert torch.equal(accum, a.long() @ b.long())
    # Products are requantized once with nearest-even, not shift-truncated.
    fa = folded.Fixed16.quantize(a.double())
    fb = folded.Fixed16.quantize(b.double())
    actual = fa.mm(fb)
    expected = folded.Fixed16.quantize(fa.value() @ fb.value())
    assert torch.equal(actual.codes, expected.codes)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_fold_orientations_zero_and_integer_gemm(device):
    torch.manual_seed(312)
    g = torch.randn(12, 31, device=device)
    a = folded.rectangular_ns3(g)
    b = folded.rectangular_ns3(g.T)
    assert a.dtype == g.dtype and a.shape == g.shape
    assert torch.equal(a, b.T)
    assert torch.equal(folded.rectangular_ns3(torch.zeros_like(g)), torch.zeros_like(g))
    # Sanity check only, not an acceptance mark on training flip agreement.
    ref = CH.ns3(g)
    torch.testing.assert_close(a, ref, atol=.03, rtol=.09)
    u = torch.randint(-folded.LIMIT, folded.LIMIT + 1, (13, 19), dtype=torch.int16, device=device)
    v = torch.randint(-folded.LIMIT, folded.LIMIT + 1, (19, 7), dtype=torch.int16, device=device)
    assert torch.equal(folded._int16_mm(u, v).cpu(), u.cpu().long() @ v.cpu().long())


def test_default_off_and_square_dispatch(monkeypatch):
    # Default and explicit off both execute the untouched chassis NS-3;
    # no fixed-point function or quantization can run.
    device = torch.device("cpu")
    torch.set_num_threads(2)
    batch = np.random.default_rng(98).integers(0, 256, (12, run.SMALL["ctx"]+1), dtype=np.uint8)
    default = run.Engine(run.SMALL, device)
    off = run.Engine(run.SMALL, device, rectangular_fold=False)
    called = []
    orig = CH.ns3

    def spy(g, steps):
        called.append(tuple(g.shape))
        return orig(g, steps)

    def fail(*args):
        pytest.fail("fixed-point dispatch while off")

    monkeypatch.setattr(CH, "ns3", spy)
    monkeypatch.setattr(folded, "rectangular_ns3", fail)
    assert default.step(batch) == off.step(batch)
    assert default.signature() == off.signature()
    assert torch.equal(default.logits(batch[:1, :-1]), off.logits(batch[:1, :-1]))
    assert default.recipe == off.recipe == run.RECIPE
    assert len(called) == 2 * len(default.trainer.layers)

    monkeypatch.setattr(folded, "rectangular_ns3", folded_func)
    on = run.Engine(run.SMALL, device, rectangular_fold=True)
    rect = []

    def fold_spy(g, steps):
        rect.append(tuple(g.shape))
        return folded_func(g, steps)

    on.trainer.rectangular_ns3 = fold_spy
    called.clear()
    on.step(batch)
    assert called and rect
    assert all(m == n for m, n in called)
    assert all(m != n for m, n in rect)
    assert len(called) + len(rect) == len(on.trainer.layers)
    assert on.recipe == run.RECIPE


folded_func = folded.rectangular_ns3


def test_prescreen_record_repeatable():
    record = prescreen.fixture()
    before = copy.deepcopy(record)
    first = prescreen.replay(record)
    assert first == prescreen.replay(record)
    for k in ("evidence", "bits", "counters"):
        assert torch.equal(record[k], before[k])
    assert first["flip_agreement_pct"] == 100 * (first["weights"] - first["disagreements"]) / first["weights"]
    assert first["largest_counter_deviation_among_disagreements"] is None or first["disagreements"] > 0
    print("PRESCREEN", first)


def test_paired_benchmark_uses_same_checkpoint_and_batch_order(tmp_path):
    from training.experiments.bivote340 import fixture, benchmark
    fixture.main(tmp_path / "corpus")
    manifest = tmp_path / "corpus" / "prepared" / "manifest.json"
    out = tmp_path / "ckpt"
    out.mkdir()
    device = torch.device("cpu")
    eng = run.Engine(run.SMALL, device)
    stream = run.Tumbler(manifest, run.SMALL["ctx"], capacity=run.SMALL["capacity"])
    batch, _ = run.broadcast_batch(stream, device, run.SMALL["ctx"])
    eng.step(batch)
    run.save(eng, stream, out, "start")
    pointer = (out / "start.json").read_bytes()
    res = benchmark.paired(manifest, out, "start", 2, device, smoke=True)
    assert res["current"]["batch_sha256"] == res["folded"]["batch_sha256"]
    assert all(v["start_step"] == 1 and v["end_step"] == 3 for v in res.values())
    assert all(v["held_tokens_per_domain"] == run.SMOKE_EVAL_TOKENS_PER_DOMAIN for v in res.values())
    assert (out / "start.json").read_bytes() == pointer


def test_trace_normalization_and_one_full_application(monkeypatch):
    # A non-isotropic table distinguishes sqrt(trace(G)) from norm(G).
    g = torch.tensor([[1., -2., 3., 4., 1.], [0., 1., 0., 1., -1.]])
    q, scale = folded._quantize(g, 127, torch.int8)
    gram = q.long() @ q.T.long()
    norm = gram.diag().sum().double().sqrt() * scale.double() + 1e-8
    expected = folded.Fixed16.quantize(gram.double() * (scale.double() / norm).square())
    initial = []
    calls = []
    orig_schedule = folded.pruned_coupled
    orig_mm = folded._int8_mm

    def schedule_spy(start, multiplier, mm, transpose):
        initial.append(start)
        return orig_schedule(start, multiplier, mm, transpose)

    def mm_spy(a, b):
        calls.append((tuple(a.shape), tuple(b.shape)))
        return orig_mm(a, b)

    monkeypatch.setattr(folded, "pruned_coupled", schedule_spy)
    monkeypatch.setattr(folded, "_int8_mm", mm_spy)
    folded.rectangular_ns3(g)
    assert torch.equal(initial[0].codes, expected.codes)
    assert torch.equal(initial[0].scale, expected.scale)
    assert calls[0] == ((2, 5), (5, 2))  # one wide Gram formation
    assert calls[-1] == ((2, 2), (2, 5))  # one wide table application
    assert calls[1:-1] == [((4, 2), (2, 4))] * 9  # packed INT16 dots
