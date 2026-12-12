"""One-pass S-W7 formula, layout, flag isolation and generator-order checks."""
import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from training.experiments import train as CH
from training.experiments.bivote_fuse import fused_vote


def reference(st, ev, gt, rnd, gamma, amount, scale, tau, reset):
    if scale is None:
        val = gamma * ev.float() + amount * gt
    else:
        val = gamma * ev.float() + amount * (gt * scale)
    fl = val.floor()
    e = (fl + (rnd < (val - fl)).float()).clamp(-127, 127).to(torch.int8)
    up = (st == 0) & (e >= tau)
    dn = (st == 1) & (e <= -tau)
    bits = torch.where(up, torch.ones_like(st), torch.where(dn, torch.zeros_like(st), st))
    e = torch.where(up, torch.full_like(e, reset), torch.where(dn, torch.full_like(e, -reset), e))
    return bits, e, (up | dn).sum()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("scale,tau", [(None,64), (.35,64), (None,8), (.35,8)])
def test_fused_vote_exact_including_rounding_boundaries(device, transposed, scale, tau):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        pytest.importorskip("triton")
    # Non-multiple of the CUDA block size; both contiguous and transposed NS-3
    # vote layouts. Include saturated counters and deliberately exact rounding ties.
    rows, cols = 29, 37
    gen = torch.Generator().manual_seed(1241)
    st = torch.randint(0, 2, (rows, cols), dtype=torch.uint8, generator=gen).to(device)
    ev = torch.randint(-127, 128, st.shape, dtype=torch.int16, generator=gen).to(torch.int8).to(device)
    if transposed:
        gt = torch.randn((cols, rows), generator=gen).T.to(device)
    else:
        gt = torch.randn(st.shape, generator=gen).to(device)
    gt = gt.clamp(-3, 3)
    assert gt.is_contiguous() != transposed
    gamma = .98 if scale is None else 1-scale*(1-.98)
    amount, reset = 11.73102, 32
    val = gamma * ev.float() + amount * (gt if scale is None else gt * scale)
    frac = (val - val.floor()).contiguous()
    rnd = torch.rand(st.shape, generator=gen).to(device)
    # Exercise strict < at the exact FP32 fractional boundary and one ULP below.
    rnd[:, ::3] = frac[:, ::3]
    rnd[:, 1::3] = torch.nextafter(frac[:, 1::3], torch.zeros_like(frac[:, 1::3]))
    before = [x.clone() for x in (st, ev, gt, rnd)]
    expected = reference(st, ev, gt, rnd, gamma, amount, scale, tau, reset)
    actual = fused_vote(st, ev, gt, rnd, gamma, amount, scale, tau, reset)
    assert torch.equal(actual[0], expected[0]) and torch.equal(actual[1], expected[1])
    assert int(actual[2]) == int(expected[2]) > 0
    assert all(torch.equal(x, y) for x, y in zip(before, (st, ev, gt, rnd)))


def test_cpu_clamp_and_int8_conversion_at_nonfinite_votes():
    # No undefined C casts, including the stock PyTorch CPU NaN -> int8(0).
    st = torch.tensor([[0,1,0,1,1,0]], dtype=torch.uint8)
    ev = torch.tensor([[127,-127,0,0,120,-120]], dtype=torch.int8)
    gt = torch.tensor([[float('inf'),-float('inf'),float('nan'),float('nan'),3,-3]])
    rnd = torch.full(gt.shape, .25)
    args = (st, ev, gt, rnd, .98, 12., None, 64, 32)
    actual, expected = fused_vote(*args), reference(*args)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))


@pytest.mark.parametrize("fast_sync", [False, True])
@pytest.mark.parametrize("margin", [None, .35])
def test_trainer_fuses_only_active_layers_and_preserves_rng(fast_sync, margin):
    torch.set_num_threads(1)
    torch.manual_seed(11)
    model = CH.Tiny(layers=3, dim=16, rotary=True)
    # Also check compatibility with the pre-existing batching switches; W7
    # does not enable either one by itself.
    base = CH.BiVote(copy.deepcopy(model), fast_ns3=fast_sync, fast_sync=fast_sync)
    fast = CH.BiVote(copy.deepcopy(model), fast_ns3=fast_sync, fast_sync=fast_sync, bivote_fuse=True)
    assert not base.bivote_fuse and not hasattr(base, "_fused_vote")
    assert fast.bivote_fuse and fast.fast_sync == base.fast_sync and fast.fast_ns3 == base.fast_ns3
    calls = []
    kernel = fast._fused_vote
    def counted(*args):
        calls.append(tuple(args[0].shape))
        return kernel(*args)
    fast._fused_vote = counted
    gen = torch.Generator().manual_seed(771)
    for a, b in zip(base.evid, fast.evid):
        a.copy_(torch.randint(-127, 128, a.shape, dtype=torch.int16, generator=gen).to(torch.int8))
        b.copy_(a)
    for step in range(3):
        shapes = []
        for i, (a, b) in enumerate(zip(base.layers, fast.layers)):
            g = None if step and (i % 4 == 2 or i % 7 == 0) else torch.randn(a.weight.shape, generator=gen)
            a.weight.grad = g
            b.weight.grad = None if g is None else g.clone()
            if g is not None:
                shapes.append(tuple(g.shape))
        calls.clear()
        for tr in (base, fast):
            tr.margin_scale = margin
            tr.finish(done=step/3)
        assert calls == shapes
        assert base.flips == fast.flips > 0 and base.eta_mult == fast.eta_mult
        for source in ("bits", "evid", "alpha", "beta"):
            assert all(torch.equal(a, b) for a, b in zip(getattr(base, source), getattr(fast, source)))
        assert torch.equal(base.rng.get_state(), fast.rng.get_state())
        assert all(torch.equal(a, b) for a, b in zip(base.model.parameters(), fast.model.parameters()))


def test_legacy_fast_does_not_enable_w7():
    tr = CH.BiVote(CH.Tiny(layers=1, dim=16), fast=True)
    assert tr.fast_sync and tr.fast_ns3 and not tr.bivote_fuse
    assert not hasattr(tr, "_fused_vote")


def test_device_governor_widens_before_rate_math_and_skips_missing_gradients():
    # A full-size layer can flip >21474 bits, overflowing n*100000 in int32.
    tr = CH.BiVote(CH.Tiny(layers=1, dim=128), device_stats=True, bivote_fuse=True)
    tr.layers[0].weight.grad = torch.zeros_like(tr.layers[0].weight)
    tr.bits[0].zero_()
    tr.evid[0].fill_(127)
    tr.evid[0].view(-1)[23000:] = 0
    vote = tr._fused_vote

    def as_cuda_count(*args):
        bits, evidence, n = vote(*args)
        return bits, evidence, n.int()

    tr._fused_vote = as_cuda_count
    for layer in tr.layers[1:]:
        layer.weight.grad = torch.zeros_like(layer.weight)
    tr.finish(done=.7)
    assert tr.flips == 23000 and tr.eta_mult.tolist() == [.85, 1.05, 1.05, 1.05]
    tr.layers[0].weight.grad = None
    tr.finish(done=.8)
    assert tr.flips == 23000 and tr.eta_mult[0] == .85


def test_checked_vote_keeps_nan_and_inf_separate():
    st = torch.zeros((1, 1), dtype=torch.uint8)
    alarms = torch.zeros(2, dtype=torch.int32)
    for v, expected in [(0., [0, 0]), (float("inf"), [0, 1]), (float("nan"), [1, 1])]:
        fused_vote(st, st.to(torch.int8), torch.tensor([[v]]), torch.zeros_like(st).float(),
                   .98, 12., None, 64, 32, alarms)
        assert alarms.tolist() == expected


def test_runner_rejects_fusion_on_non_bivote_arm():
    runner = Path(__file__).resolve().parents[1] / "training/experiments/run_binary_chassis.py"
    p = subprocess.run([sys.executable, str(runner), "--arm", "direct", "--bivote-fuse"],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 2 and "--bivote-fuse requires --arm bivote" in p.stderr


def test_triton_device_coefficients_and_alarms_in_cpu_interpreter():
    """Exercise the actual T4 kernel without a CUDA context or CUDA driver."""
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1")
    check = "import runpy; runpy.run_path('tests/test_bivote_fuse.py')['_interpreter_check']()"
    subprocess.run([sys.executable, "-c", check],
                   cwd=Path(__file__).resolve().parents[1], env=env, check=True)


def _interpreter_check():
    from training.experiments.bivote_fuse_triton import _update

    torch.manual_seed(1234)
    st = torch.randint(0, 2, (29, 37), dtype=torch.uint8)
    ev = torch.randint(-127, 128, st.shape, dtype=torch.int8)
    amount = torch.tensor(11.73102, dtype=torch.float64)
    for gt in (torch.randn(29, 37), torch.randn(37, 29).T):
        for margin in (False, True):
            scale = torch.tensor(.350000012817, dtype=torch.float64) if margin else 1.
            gamma = 1 - scale * (1 - .98) if margin else .98
            val = gamma * ev.float() + amount * (gt * scale)
            rnd = (val - val.floor()).contiguous()
            rnd[:, ::2] = torch.nextafter(rnd[:, ::2], torch.zeros_like(rnd[:, ::2]))
            bits, evidence = torch.empty_like(st), torch.empty_like(ev)
            count = torch.zeros((), dtype=torch.int32)
            alarms = torch.zeros(2, dtype=torch.int32)
            def launch():
                _update[(2,)](st, ev, gt, rnd, bits, evidence, count, alarms,
                               st.numel(), st.shape[1], *gt.stride(), gamma, amount, scale,
                               margin, True, margin, 64, -64, 32, margin, BLOCK=1024,
                               num_warps=4, enable_fp_fusion=False)
            launch()
            expected = reference(st, ev, gt, rnd, gamma, amount, scale if margin else None, 64, 32)
            assert all(torch.equal(x, y) for x, y in zip(expected, (bits, evidence, count)))
            assert alarms.tolist() == [0, 0]
            gt[0, 0], gt[-1, -1] = float("inf"), float("nan")
            launch()
            assert alarms.tolist() == [1, 1]
            gt[0, 0], gt[-1, -1] = 0., 0.
