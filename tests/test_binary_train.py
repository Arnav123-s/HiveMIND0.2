"""The binary chassis train.py: locked shipping trainer, full-scale shapes, no-shuffle stream, runner wiring."""
import copy
import hashlib
import inspect
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
import torch.nn.functional as F

EXP = Path(__file__).resolve().parent.parent / "training" / "experiments"
sys.path.insert(0, str(EXP))
import micro_lab as ML  # noqa: E402
import train as CH  # noqa: E402


def _digest(t):
    h = hashlib.sha256()
    for i in range(len(t.layers)):
        h.update(t.bits[i].numpy().tobytes())
        h.update(t.evid[i].to(torch.int16).numpy().astype("<i2").tobytes())
        h.update(t.alpha[i].detach().numpy().astype("<f4").tobytes())
        h.update(t.beta[i].detach().numpy().astype("<f4").tobytes())
    return h.hexdigest()


# Goldens produced by micro_lab BiVote(ortho=True, alpha_beta_adamw=True, gamma=0.98)
# on codex/binary-alpha-beta-recal (05f8ea9), checked equal to this trainer at every
# step (bits, counters, alpha, beta, installed weights, every model parameter).
GOLDEN = [
    # tau, d, layers, batch, steps, flips, sha256(bits u8 | evid i16 | alpha f32 | beta f32)
    (8, 16, 1, 8, 10, 1601, "f3b47b157d6238bc778f010d9e118b007b03d9921dc3dbe5aef0f29130958ee3"),
    (64, 16, 1, 8, 10, 107, "df1a4dc463f6d215c725fc20aa9c1b6baba60be1311d382d79f79f2fdd3e6288"),
]


@pytest.mark.parametrize("tau,d,layers,bs,steps,flips,sha", GOLDEN)
def test_locked_trainer_matches_micro_lab_recal_golden(tau, d, layers, bs, steps, flips, sha):
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    model = ML.Tiny(d=d, layers=layers)
    tr = CH.BiVote(model, gamma=0.98, tau=tau, total_steps=steps)
    rng = random.Random(555)
    for s in range(1, steps + 1):
        x, y = ML.make_batch("add", rng, bs)
        tr.step(F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1)), done=s / steps)
    assert tr.flips == flips
    assert _digest(tr) == sha


def test_locked_defaults_no_pwm_no_route_d():
    sig = inspect.signature(CH.BiVote)
    assert sig.parameters["gamma"].default == 0.98
    assert sig.parameters["tau"].default == 64
    assert "pwm" not in sig.parameters and "ortho" not in sig.parameters
    assert not any(hasattr(CH.BiVote, n) for n in ("_kappa", "_hash", "_bits_for_install"))
    code = [ln for ln in inspect.getsource(CH.BiVote).splitlines()
            if ln.strip() and not ln.strip().startswith("#")]
    assert not any("pwm" in ln.lower() for ln in code if '"' not in ln and "No PWM" not in ln)
    with pytest.raises(ValueError):
        CH.BiVote(ML.Tiny(d=16, layers=1), route_d=True)
    for arm in (CH.Layered, CH.Direct, CH.BinaryDirect):
        with pytest.raises(NotImplementedError):
            arm(None)


def test_weights_are_route_a_on_grid_and_counters_int8():
    torch.manual_seed(0)
    model = CH.Tiny(layers=1, dim=32, rotary=True)
    tr = CH.BiVote(model, total_steps=5)
    x = torch.randint(0, 256, (2, 17))
    for s in range(3):
        tr.step(CH.chunked_ce_loss(model, x[:, :-1], x[:, 1:]), done=s / 3)
    for i, m in enumerate(tr.layers):
        assert tr.evid[i].dtype == torch.int8 and tr.bits[i].dtype == torch.uint8
        assert set(tr.bits[i].unique().tolist()) <= {0, 1}
        want = tr.alpha[i][:, None] * tr.bits[i].float() + tr.beta[i][:, None]
        assert torch.equal(m.weight.data, want.detach())
        a0 = tr.alpha_0[i]
        assert bool((tr.alpha[i] >= 0.05 * a0).all() and (tr.alpha[i] <= 8 * a0).all())
        assert bool((tr.beta[i] >= -2 * tr.alpha[i]).all() and (tr.beta[i] <= tr.alpha[i]).all())


def test_runner_anneal_follows_done_when_steps_unknown():
    torch.manual_seed(0)
    a = ML.Tiny(d=16, layers=1)
    b = copy.deepcopy(a)
    ta, tb = CH.BiVote(a, total_steps=4), CH.BiVote(b)  # tb: wall-clock runner style
    rng_a, rng_b = random.Random(1), random.Random(1)
    for s in range(1, 5):
        xa, ya = ML.make_batch("add", rng_a, 4)
        xb, yb = ML.make_batch("add", rng_b, 4)
        ta.step(F.cross_entropy(a(xa).reshape(-1, 256), ya.reshape(-1)), done=s / 4)
        tb.step(F.cross_entropy(b(xb).reshape(-1, 256), yb.reshape(-1)), done=s / 4)
    assert _digest(ta) == _digest(tb)


def test_full_scale_shapes_and_state_bytes():
    old = CH.CTX
    try:
        CH.CTX = 512
        with torch.device("meta"):
            for dim, n_lin, rows in [(768, 84_934_656, 82_944), (1088, 170_459_136, 117_504)]:
                m = CH.Tiny(layers=12, dim=dim, rotary=True)
                assert m.heads == dim // 64 and m.pos is None and m.ctx == 512
                assert sum(q.weight.numel() for q in m.qlinears()) == n_lin
                assert sum(q.weight.shape[0] for q in m.qlinears()) == rows
        # dim 768: 1.1328 B/weight lab convention incl. packed bits = 96,215,040 B.
        assert 84_934_656 + 8 * 82_944 + 84_934_656 // 8 == 96_215_040
    finally:
        CH.CTX = old
    model = CH.Tiny(layers=2, dim=64)
    tr = CH.BiVote(model)
    torch.manual_seed(0)
    wide = CH.Tiny(layers=2, dim=512)  # tied head starts near uniform at width
    x = torch.randint(0, 256, (2, 65))
    with torch.no_grad():
        assert float(CH.chunked_ce_loss(wide, x[:, :-1], x[:, 1:])) < 7.0  # ln 256 = 5.55
    n = sum(q.weight.numel() for q in tr.layers)
    assert tr.state_bytes() == n + 8 * sum(q.weight.shape[0] for q in tr.layers)


def test_rotary_causal_and_chunked_loss():
    torch.manual_seed(0)
    model = CH.Tiny(layers=2, dim=64, rotary=True).eval()
    x = torch.randint(0, 256, (2, 40))
    y = x.clone()
    y[:, 30:] = (y[:, 30:] + 7) % 256
    with torch.no_grad():
        a, b = model.next_piece(x), model.next_piece(y)
        assert torch.allclose(a[:, :30], b[:, :30], atol=1e-5)
        assert not torch.allclose(a[:, 30:], b[:, 30:])
        # Order: one layer with no positions is blind to the order of earlier
        # tokens; with rotary it is not.
        one = CH.Tiny(layers=1, dim=64, rotary=True).eval()
        sw = x.clone()
        sw[:, [2, 3]] = x[:, [3, 2]]
        assert not torch.allclose(one(x)[:, 10:], one(sw)[:, 10:], atol=1e-4)
        one.blocks[0].rotary = False
        assert torch.allclose(one(x)[:, 10:], one(sw)[:, 10:], atol=1e-5)
        tgt = torch.randint(0, 256, (2, 40))
        tgt[0, :5] = -100
        full = F.cross_entropy(a.reshape(-1, 256), tgt.reshape(-1), ignore_index=-100)
        assert torch.allclose(CH.chunked_ce_loss(model, x, tgt, chunk=7), full, atol=1e-5)


def test_learned_position_variant_matches_micro_lab_tiny():
    old = CH.CTX
    try:
        CH.CTX = ML.CTX
        torch.manual_seed(3)
        ref = ML.Tiny(d=64, layers=2)
        mine = CH.Tiny(layers=2, dim=64, rotary=False)
        mine.load_state_dict(ref.state_dict(), strict=False)
        x = torch.randint(0, 256, (3, 20))
        with torch.no_grad():
            assert torch.allclose(ref(x), mine(x), atol=1e-5)
    finally:
        CH.CTX = old


def test_sequential_batches_no_shuffle():
    data = np.arange(1000, dtype=np.int64) % 251
    sb = CH.SequentialBatches(data, end=900, batch=3, ctx=10, start=0)
    first, second = sb.next(), sb.next()
    assert first.shape == (3, 11)
    assert first[:, 0].tolist() == [0, 10, 20] and second[0, 0].item() == 30
    assert torch.equal(first[0, -1], first[1, 0])  # windows share one byte: each byte a target once
    last = [sb.next() for _ in range(27)][-1]  # batches start at 0, 30, ..., 840
    assert sb.passes == 0 and last[0, 0].item() == data[840] and sb.pos == 870
    again = sb.next()  # 870 + 31 > 900: wraps to start, never shuffles
    assert sb.passes == 1 and torch.equal(again, first) and sb.pos == 30


def test_runner_end_to_end_stream(tmp_path):
    rng = np.random.default_rng(0)
    words = [b"the ", b"cell ", b"divides ", b"and ", b"learns ", b"bits ", b"\n"]
    raw = b"".join(words[i] for i in rng.integers(0, len(words), 520_000))[:2_400_000]
    (tmp_path / "bytes.u8").write_bytes(raw)
    out = tmp_path / "out"
    cmd = [sys.executable, str(EXP / "run_binary_chassis.py"), "--arm", "bivote",
           "--minutes", "0.05", "--layers", "1", "--dim", "32", "--ctx", "32",
           "--batch", "2", "--data-file", str(tmp_path / "bytes.u8"), "--out", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr
    rec = json.loads(p.stdout.split("RESULT ", 1)[1])
    assert rec["status"] == "DONE", rec
    assert rec["order"] == "stream" and rec["gamma"] == 0.98 and rec["tau"] == 64
    assert rec["steps"] > 0 and rec["packed_weight_bytes"] == rec["linear_weights"] // 8
    assert rec["mech_state_bytes"] == rec["linear_weights"] + 8 * (3 * 32 + 32 + 4 * 32 + 32)
    curve = [json.loads(line) for line in (out / "curve_bivote.jsonl").read_text().splitlines()]
    assert curve[0]["held_bpb"] > curve[-1]["held_bpb"]


@pytest.mark.parametrize("flags", [
    ["--fast-sync"], ["--fast-fp16"], ["--fast-ns3"], ["--fast"],
    ["--fast-sync", "--fast-fp16", "--fast-ns3"],
])
def test_runner_fast_flags(tmp_path, flags):
    raw = b"the cell divides and learns bits\n" * 80_000
    data = tmp_path / "bytes.u8"
    data.write_bytes(raw)
    out = tmp_path / "out"
    cmd = [sys.executable, str(EXP / "run_binary_chassis.py"), "--arm", "bivote",
           "--minutes", "0.05", "--layers", "2", "--dim", "32", "--ctx", "32",
           "--batch", "4", "--data-file", str(data), "--out", str(out), *flags]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr
    rec = json.loads(p.stdout.split("RESULT ", 1)[1])
    assert rec["status"] == "DONE", rec
    assert rec["steps"] >= 3, rec


def test_margin_gate_off_matches_base_30_steps():
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = CH.Tiny(layers=1, dim=32, rotary=True)
    tr = CH.BiVote(model)
    batches = CH.SequentialBatches(np.arange(10000, dtype=np.int64) % 256, 10000, 2, 32)
    for step in range(30):
        x = batches.next()
        tr.step(CH.chunked_ce_loss(model, x[:, :-1], x[:, 1:]), done=step / 30)
    # Captured from unmodified train.py at e3c9683.
    assert tr.flips == 1733
    assert _digest(tr) == "52f7b5eb52f71360bcc93f9563c3cb6ed30c64bb03eee44e2c9183aff6951cb5"


def test_margin_gate_chunked_loss_and_detached_gradients():
    # An identity tied head lets us prescribe exact margins, including ignored targets.
    class Head(torch.nn.Module):
        d = 3

        def __init__(self):
            super().__init__()
            self.tok = torch.nn.Embedding(3, 3)
            self.tok.weight.data.copy_(torch.eye(3))

        def hidden(self, x):
            return x

    model = Head()
    x = torch.tensor([[[1., 0., 0.], [3.5, 0., 0.], [6., 0., 0.],
                       [9., 0., 0.]]], requires_grad=True)
    y = torch.tensor([[0, 0, 0, -100]])
    loss, rho, scale = CH.chunked_margin_gated_loss(model, x, y, chunk=2)
    gates = torch.tensor([1., 0.525, 0.05, 0.])
    expected = (F.cross_entropy(x.reshape(-1, 3), y.flatten(), reduction="none")
                * gates).sum() / 3
    assert loss.detach().item() == pytest.approx(expected.detach().item())
    assert rho == pytest.approx(gates.sum().item() / 3)
    assert scale == 1.
    assert torch.allclose(torch.autograd.grad(loss, x)[0],
                          torch.autograd.grad(expected, x)[0])
    _, rho, scale = CH.chunked_margin_gated_loss(model, x[:, 2:3], y[:, 2:3])
    assert rho == pytest.approx(.05) and scale == .35


def test_margin_gate_compensation_after_clipping(monkeypatch):
    model = CH.Tiny(layers=1, dim=32)
    tr = CH.BiVote(model, tau=127, eta0=12, eta_min=12)
    tr.margin_scale = .35
    monkeypatch.setattr(CH, "ns3", lambda g, _: g)
    ref_rng = torch.Generator()
    ref_rng.set_state(tr.rng.get_state())
    expected = []
    for i, m in enumerate(tr.layers):
        tr.evid[i].fill_(20)
        g = torch.zeros_like(m.weight)
        g[:, 0] = -1
        m.weight.grad = g
        gt = (-g / g.square().mean(dim=1, keepdim=True).sqrt()).clamp(-3, 3)
        val = (1 - .35 * (1 - tr.gamma)) * tr.evid[i].float() + 12 * (gt * .35)
        fl = val.floor()
        expected.append((fl + (torch.rand(val.shape, generator=ref_rng) < val - fl)).to(torch.int8))
    tr.finish()
    assert all(torch.equal(a, b) for a, b in zip(tr.evid, expected))


def test_margin_gate_runner_logs_each_step(tmp_path):
    data = tmp_path / "bytes.u8"
    np.arange(2_100_000, dtype=np.int64).astype(np.uint8).tofile(data)
    out = tmp_path / "out"
    cmd = [sys.executable, str(EXP / "run_binary_chassis.py"), "--arm", "bivote",
           "--margin-gate", "--minutes", "0.02", "--layers", "1", "--dim", "32",
           "--ctx", "32", "--batch", "2", "--data-file", str(data), "--out", str(out)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stderr
    rec = json.loads(p.stdout.split("RESULT ", 1)[1])
    assert rec["status"] == "DONE" and rec["margin_gate"] is True, rec
    rows = [json.loads(line) for line in (out / "margin_bivote.jsonl").read_text().splitlines()]
    assert len(rows) == rec["steps"] > 0
    for i, row in enumerate(rows, 1):
        assert row["step"] == i
        assert .05 <= row["rho_t"] <= 1
        assert row["s_t"] == pytest.approx(max(.35, min(1., row["rho_t"] / .25)))


@pytest.mark.parametrize("fast_ns3", [False, True])
def test_ns3_dispatch_has_four_batches_of_twelve(monkeypatch, fast_ns3):
    """The shipping 12-block geometry: 48 scalar NS-3s or four batched ones."""
    torch.set_num_threads(1)
    model = CH.Tiny(layers=12, dim=16, rotary=True)
    trainer = CH.BiVote(model, **({"fast_ns3": True} if fast_ns3 else {}))
    assert trainer.fast_ns3 is fast_ns3
    scalar, batched, gemms = [], [], []
    ns3, ns3_batched, bmm = CH.ns3, CH.ns3_batched, torch.bmm

    def scalar_spy(g, steps):
        scalar.append((tuple(g.shape), steps))
        return ns3(g, steps)

    def batch_spy(g, steps):
        batched.append((tuple(g.shape), steps))
        return ns3_batched(g, steps)

    def bmm_spy(a, b):
        gemms.append((a.shape[0], b.shape[0]))
        return bmm(a, b)

    monkeypatch.setattr(CH, "ns3", scalar_spy)
    monkeypatch.setattr(CH, "ns3_batched", batch_spy)
    monkeypatch.setattr(torch, "bmm", bmm_spy)
    gen = torch.Generator().manual_seed(42)
    for layer in trainer.layers:
        layer.weight.grad = torch.randn(layer.weight.shape, generator=gen)
    trainer.finish(done=0.)

    shapes = [(48, 16), (16, 16), (64, 16), (16, 64)]
    if fast_ns3:
        assert scalar == []
        assert batched == [((12, *shape), 3) for shape in shapes]
        assert gemms == [(12, 12)] * (4 * 3 * 3)
        assert trainer._ns3_groups == tuple(tuple(range(i, 48, 4)) for i in range(4))
    else:
        assert batched == gemms == []
        assert scalar == [(shape, 3) for shape in shapes * 12]
        assert not hasattr(trainer, "_ns3_groups")


@pytest.mark.parametrize("shape", [(48, 16), (16, 16), (64, 16), (16, 64)])
def test_batched_ns3_independent_formula(shape):
    """Math/shape check, not an exact training parity claim (see SHA runner)."""
    gen = torch.Generator().manual_seed(321)
    stacked = torch.randn((12, *shape), generator=gen)
    stacked[0].zero_()
    before = stacked.clone()
    reference = torch.stack([CH.ns3(g) for g in stacked])
    result = CH.ns3_batched(stacked)
    assert result.shape == stacked.shape and result.dtype == stacked.dtype
    assert torch.equal(stacked, before)
    assert torch.equal(result[0], stacked[0])
    torch.testing.assert_close(result, reference, rtol=2e-5, atol=2e-6)


def test_grouped_ns3_preserves_layer_order_with_missing_gradients(monkeypatch):
    """Isolate grouping/unbinding from floating-point GEMM kernel differences."""
    model = CH.Tiny(layers=12, dim=16, rotary=True)
    base = CH.BiVote(copy.deepcopy(model))
    fast = CH.BiVote(copy.deepcopy(model), fast_ns3=True)
    monkeypatch.setattr(CH, "ns3", lambda g, steps: g)
    monkeypatch.setattr(CH, "ns3_batched", lambda g, steps: g)
    gen = torch.Generator().manual_seed(42)
    plan = None
    for step in range(2):
        for i, (a, b) in enumerate(zip(base.layers, fast.layers)):
            # An entirely inactive shape group, plus holes in other groups.
            g = None if step and (i % 4 == 2 or i % 7 == 0) else torch.randn(a.weight.shape, generator=gen)
            a.weight.grad = g
            b.weight.grad = None if g is None else g.clone()
        base.finish(done=step / 2)
        fast.finish(done=step / 2)
        assert _digest(base) == _digest(fast)
        assert base.eta_mult == fast.eta_mult and base.flips == fast.flips
        assert torch.equal(base.rng.get_state(), fast.rng.get_state())
        if step == 0:
            plan = fast._ns3_groups
        else:
            assert fast._ns3_groups is plan
