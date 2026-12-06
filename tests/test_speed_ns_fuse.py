"""CPU-only pure tensor regression checks; GPU/compiled certification is separate."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training' / 'experiments'))
import bivote_fusion as fusion
import train as CH


@pytest.mark.parametrize('margin', [False, True])
def test_vote_reference_exact(margin):
    rng = torch.Generator().manual_seed(101)
    # Include both threshold sides, reset, saturation and transposed votes.
    st = torch.randint(0, 2, (19, 37), dtype=torch.uint8, generator=rng)
    ev = torch.randint(-127, 128, st.shape, dtype=torch.int16, generator=rng).to(torch.int8)
    gt = torch.randn(37, 19, generator=rng).T.clamp(-3, 3)
    rnd = torch.rand(st.shape, generator=rng)
    gamma, amount, scale = .98, 12., .35
    if margin:
        gamma = 1 - scale * (1 - gamma)
    val = gamma * ev.float() + amount * (gt * scale if margin else gt)
    fl = torch.floor(val)
    e = (fl + (rnd < (val - fl)).float()).clamp(-127, 127).to(torch.int8)
    up, dn = (st == 0) & (e >= 64), (st == 1) & (e <= -64)
    rb = torch.where(up, torch.ones_like(st), torch.where(dn, torch.zeros_like(st), st))
    re = torch.where(up, torch.full_like(e, 32), torch.where(dn, torch.full_like(e, -32), e))
    b, evidence, count = fusion.vote(st, ev, gt, rnd, torch.tensor([gamma, amount, scale]), 64, 32, margin)
    assert torch.equal(b, rb) and torch.equal(re, evidence)
    assert count == (up | dn).sum()
    a, beta = torch.rand(19, generator=rng), torch.randn(19, generator=rng)
    w = torch.empty_like(b, dtype=torch.float32)
    fusion.install(w, b, a, beta)
    torch.testing.assert_close(w, a[:, None] * b.float() + beta[:, None], rtol=0, atol=0)


@pytest.mark.parametrize('shape', [(19, 37), (37, 19), (32, 32)])
def test_ns_half_operand_emulation(shape):
    g = torch.randn(shape, generator=torch.Generator().manual_seed(202))
    fp32, half = CH.ns3(g), CH.ns3(g, ns_dtype='fp16')
    assert fp32.dtype == half.dtype == torch.float32
    assert float(torch.nn.functional.cosine_similarity(fp32.flatten(), half.flatten(), dim=0)) >= .999
    torch.testing.assert_close(CH.ns3_batched(g[None], ns_dtype='fp16')[0], half, rtol=1e-5, atol=1e-6)
