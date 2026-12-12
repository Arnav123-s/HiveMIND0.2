"""Independent attention math, causal boundaries and the loss-to-switch path."""
from unittest.mock import patch

import pytest
import torch

from training.experiments import train
from training.experiments.k20b.model import start, update


def _tokens(rows=2, length=512):
    return torch.randint(256, (rows, length), generator=torch.Generator().manual_seed(93))


def _oracle(x, embedding, weight, span):
    """FP64, explicit t,s scores. No SDPA, history, pad or model helpers."""
    z = embedding.double()[x]
    z = z - z.mean(-1, keepdim=True)
    z = z / (z.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    address, gate = (z @ weight.double().T).chunk(2, -1)
    t = torch.arange(x.size(1))
    parts = []
    for lag, band in enumerate(address.chunk(4, -1)):
        parts.append(band[:, (t - lag).clamp(min=0)] * (t >= lag)[:, None])
    q = torch.cat(parts, dim=-1)
    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    k = q[:, (t - 1).clamp(min=0)] * (t > 0)[:, None]
    v = z.reshape(*x.shape, 2, -1).mean(-2) * gate.tanh() * (t > 0)[:, None]
    lag = t[:, None] - t[None]
    valid = (lag >= 0) & ((t == 0) | (lag < (span or len(t))))
    scores = 18 * (q @ k.transpose(-1, -2))
    return scores.masked_fill(~valid, -torch.inf).softmax(-1) @ v


@pytest.mark.parametrize("span", [None, 128])
def test_explicit_attention_and_adjoints(span):
    m, _ = start(34, True)
    m.span = span
    x, weights = _tokens(), (m.tok.weight, m.memory.weight)
    actual, ref = m.read(x), _oracle(x, *weights, span)
    torch.testing.assert_close(actual.double(), ref, atol=6e-6, rtol=2e-5)
    probe = torch.randn_like(actual) / 512
    da = torch.autograd.grad((actual * probe).sum(), weights)
    dr = torch.autograd.grad((ref * probe).sum(), weights)
    for a, b in zip(da, dr):
        torch.testing.assert_close(a, b, atol=3e-6, rtol=2e-4)


@torch.no_grad()
def test_all_511_future_cuts():
    m, _ = start(41, True)
    x = _tokens(1).repeat(8, 1)
    expected = m(x)
    for first in range(1, 512, 8):
        before = torch.arange(512) < torch.arange(first, first + 8)[:, None]
        changed = torch.where(before, x, (x + 137) % 256)
        assert torch.equal(m(changed)[before], expected[before])


def test_row_and_future_gradients():
    m, _ = start(42, True)
    x = _tokens() % 128
    x[0, 301:] += 128
    x[1] += 128
    saved = []
    with m.memory.register_forward_hook(lambda _m, _x, out: saved.append(out)):
        logits = m(x)
    # Inspect the branch output. The shared tied classifier itself sees all 256 rows.
    grad, = torch.autograd.grad(logits[0, 300].sum(), saved)
    assert grad[:128].abs().max() > 0 and grad[128:].count_nonzero() == 0
    x[1] = (x[1] + 1) % 256
    assert torch.equal(logits[0], m(x)[0])


@torch.no_grad()
def test_boundaries_and_exact_stock_submodel():
    control, _ = start(43, False)
    m, tr = start(43, True)
    x = _tokens()
    for length in (0, 513):
        with pytest.raises(ValueError):
            m(_tokens(1, length))
    assert m.read(x[:, :1]).count_nonzero() == 0
    logits = m(x)
    for end in (1, 2, 3, 4, 127, 128, 255, 256, 511):
        torch.testing.assert_close(m(x[:, :end]), logits[:, :end], atol=2e-5, rtol=1e-5)
    base = control(x)
    assert not torch.equal(base, logits)
    m.span = 0
    assert torch.equal(m(x), base)
    m.span = None
    # Actual installable binary parameters, without disabling the read.
    tr.bits[-1][m.d//2:].zero_()
    tr.beta[-1][m.d//2:].zero_()
    tr.install()
    assert torch.equal(m(x), base)
    tr.bits[-1][m.d//2, 0] = 1
    tr.install()
    assert not torch.equal(m(x), base)


def test_near_keeps_null_and_age_127_but_drops_age_128():
    m, _ = start(44, True)
    m.span = 128
    x = _tokens(1, 130)
    q = torch.zeros(1, 130, m.d // 2)
    v = torch.zeros_like(q)
    v[0, 1, 0] = v[0, 2, 1] = 1
    # With equal scores, all 128 recent slots and the null each get weight 1/129.
    with patch.object(m, "features", return_value=(q, v)):
        read = m.read(x)
    torch.testing.assert_close(read[0, 128:130, :2],
                               torch.tensor([[1., 1.], [0., 1.]]) / 129)


def test_no_position_phase_and_last_query_reads_first_address():
    m, _ = start(44, True)
    x = _tokens(1)
    q = torch.zeros(1, 512, m.d // 2)
    q[..., 0] = 1
    v = torch.zeros_like(q, requires_grad=True)
    with patch.object(m, "features", return_value=(q, v)):
        # Equal-content keys contribute equally at every one of 511 distances.
        dv, = torch.autograd.grad(m.read(x)[0, -1, 0], v)
        assert dv[0, 0].count_nonzero() == 0
        torch.testing.assert_close(dv[0, 1:, 0], torch.full((511,), 1/511))
        q[:, 1:-1, :2] = torch.tensor([0., 1.])
        v.detach()[0, 1, 0] = 1
        # q[0] is the key for slot 1, lag 511 from q[511].
        assert m.read(x)[0, -1, 0] > .9999
        m.span = 128
        assert m.read(x)[0, -1, 0] == 0


def test_far_credit_reaches_both_binary_bands_and_flips():
    m, tr = start(45, True)
    short, ts = start(45, True)
    short.span = 128
    prose = (b"Call me Ishmael. Some years ago--never mind how long precisely--"
             b"having little or no money in my purse, and nothing particular to interest "
             b"me on shore, I thought I would sail about a little and see the watery "
             b"part of the world. ")
    w = torch.tensor(list((prose * 6)[:1026])).view(2, 513)
    x, y = w[:, :-1], w[:, 1:].clone()
    y[:, :-1] = -100
    q, v = m.features(x)
    with patch.object(m, "features", return_value=(q, v)):
        read = m.read(x)
    with patch.object(m, "read", return_value=read):
        loss, _, _ = train.chunked_margin_gated_loss(m, x, y)
    # Follow only the last query's read and slots 1..383 (age >=128).
    dr, = torch.autograd.grad(loss, read)
    dq, dv = torch.autograd.grad(read[:, -1], (q, v), dr[:, -1])
    dw, = torch.autograd.grad((q[:, :383], v[:, 1:384]), m.memory.weight,
                              (dq[:, :383], dv[:, 1:384]))
    for band in dw.chunk(2):
        assert torch.isfinite(band).all() and band.norm() > 1e-8

    # Same installation and draws. Removing distant slots alone changes actual
    # post-NS3 integer evidence and binary decisions on the first ordinary step.
    assert torch.equal(tr.bits[-1], ts.bits[-1]) and torch.equal(tr.evid[-1], ts.evid[-1])
    update(m, tr, w, 0)
    update(short, ts, w, 0)
    for field in ("rng", "extra_rng"):
        assert torch.equal(getattr(tr, field).get_state(), getattr(ts, field).get_state())
    for a, b in [(m.memory.weight.grad, short.memory.weight.grad),
                 (tr.evid[-1], ts.evid[-1]), (tr.bits[-1], ts.bits[-1])]:
        for band in (a != b).chunk(2):
            assert band.any()
