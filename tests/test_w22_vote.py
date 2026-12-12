"""Exercise the same Triton vote and installation functions on the CPU interpreter."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_vote_interpreter():
    pytest.importorskip("triton")
    pytest.importorskip("torch")
    # Interpreter selection must precede the first Triton import.
    subprocess.run([sys.executable, str(Path(__file__).resolve())], cwd=ROOT, check=True,
                   env={**os.environ, "TRITON_INTERPRET": "1", "OMP_NUM_THREADS": "1"})


def exercise():
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT / "training" / "experiments"))
    from w22_vote import install, vote

    torch.manual_seed(23)
    rows, cols = 67, 97  # Include partial tiles on both axes.
    bits = torch.randint(2, (rows, cols), dtype=torch.uint8)
    evid = torch.randint(-127, 128, bits.shape, dtype=torch.int8)
    gv = torch.randn(rows, cols)
    rms = gv.square().mean(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
    draw = torch.rand_like(gv)
    eta = torch.tensor(11.89234567, dtype=torch.float64)
    margin = torch.tensor(.3781234567, dtype=torch.float64)
    alarms = torch.zeros(2, dtype=torch.int32)

    for scale in (None, margin):
        gamma = .98 if scale is None else 1 - scale * (1 - .98)
        for g in (gv, gv.T.contiguous().T):
            gt = (-g / rms).clamp(-3, 3)
            val = gamma * evid.float() + eta * (gt if scale is None else gt * scale)
            # Exact ties plus one-ULP neighbors catch contraction, a changed
            # operand order, approximate division and premature half rounding.
            frac = val - val.floor()
            u = draw.clone()
            u[:20] = frac[:20]
            u[20:40] = torch.nextafter(frac[20:40], torch.zeros_like(frac[20:40])).clamp_min(0)
            e = (val.floor() + (u < frac).float()).clamp(-127, 127).to(torch.int8)
            up, dn = (bits == 0) & (e >= 64), (bits == 1) & (e <= -64)
            b, out, n = vote(bits, evid, g, rms, u, gamma, eta, scale, 64, 32, alarms)
            assert torch.equal(b, torch.where(up, 1, torch.where(dn, 0, bits)))
            assert torch.equal(out, torch.where(up, 32, torch.where(dn, -32, e)))
            assert b.dtype == torch.uint8 and out.dtype == torch.int8
            assert n.ndim == 0 and n.dtype == torch.int64 and n == (up | dn).sum() > 0
            assert not alarms.any()

    # Explicit Schmitt boundaries with equality and just inside each threshold.
    bits[0, :4] = torch.tensor([0, 0, 1, 1])
    evid[0, :4] = torch.tensor([64, 63, -64, -63])
    gv[0, :4] = 0
    b, out, _ = vote(bits, evid, gv, rms, draw, 1., eta, None, 64, 32, alarms)
    assert b[0, :4].tolist() == [1, 0, 0, 1]
    assert out[0, :4].tolist() == [32, 63, -32, -63]
    a, beta = torch.randn(rows), torch.randn(rows)
    weight = torch.empty_like(gv)
    install(b, a, beta, weight)
    assert torch.equal(weight, a[:, None] * b.float() + beta[:, None])

    with pytest.raises(ValueError):
        vote(bits, evid, gv.half(), rms, draw, .98, eta, None, 64, 32, alarms)
    with np.errstate(invalid="ignore"):
        gv[-1, -1] = torch.nan
        vote(bits, evid, gv, rms, draw, .98, eta, None, 64, 32, alarms)
        assert alarms.tolist() == [1, 0]
        gv.fill_(1.)
        eta.fill_(torch.inf)
        vote(bits, evid, gv, rms, draw, .98, eta, None, 64, 32, alarms)
        assert alarms.tolist() == [1, 1]  # The previous layer's flag survived.
        alarms.zero_()
        gv[1, 1] = 0.
        vote(bits, evid, gv, rms, draw, .98, eta, None, 64, 32, alarms)
        assert alarms.tolist() == [1, 1]


if __name__ == "__main__":
    exercise()
