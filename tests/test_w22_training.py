"""Run actual S-W22 kernels with Triton's CPU interpreter and emulated W3 GEMMs."""
import copy
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "training" / "experiments"


def test_training_interpreter():
    pytest.importorskip("torch")
    pytest.importorskip("triton")
    subprocess.run([sys.executable, str(Path(__file__).resolve())], cwd=ROOT, check=True,
                   env={**os.environ, "TRITON_INTERPRET": "1", "OMP_NUM_THREADS": "1"})


def exercise(steps=10):
    import numpy as np
    import torch

    sys.path.insert(0, str(EXP))
    import fp16_matmul as fp16
    import train as ch
    from w22_kernels import FusedAudit

    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    model = ch.Tiny(layers=1, dim=16)
    with pytest.raises(ValueError, match="requires tensor_cores"):
        ch.BiVote(model, t4_v2=True)
    with pytest.raises(ValueError, match="requires CUDA"):
        ch.BiVote(model, device_stats=True, tensor_cores=True, t4_v2=True)

    def mm(a, b):
        assert a.dtype == b.dtype == torch.float16
        return a.float() @ b.float()

    fp16.enable_fp16_matmul = lambda device: None
    fp16.mm_fp32 = mm
    a, b = [ch.BiVote(copy.deepcopy(model), device_stats=True, tensor_cores=True, **options)
            for options in ({}, {"t4_v2": True})]
    audit = b.precision_audit
    assert isinstance(audit, FusedAudit)
    assert type(a.precision_audit) is fp16.StepAudit
    for i in range(steps):
        x = torch.randint(0, 256, (2, 9))
        for tr in (a, b):
            loss, _, tr.margin_scale = ch.chunked_margin_gated_loss(
                tr.model, x[:, :-1], x[:, 1:], device_stats=True)
            if i % 3 == 1:
                tr.margin_scale.fill_(0.384019)
            if i % 3 == 2:
                tr.margin_scale = None
            tr.step(loss, i / steps)
        assert a.flips == b.flips
        assert audit.votes == (i + 1) * 4 and audit.casts == (i + 1) * 48
        assert not audit.pending and not audit.flags.any()
        for left in (a, b):
            assert all(t.dtype == torch.int8 for t in left.evid)
            assert all(p.dtype == torch.float32 for p in left.model.parameters())
            assert left.eta_mult.dtype == torch.float64
        def state(tr):
            return [*tr.bits, *tr.evid, tr.rng.get_state(), tr.eta_mult, *tr.alpha, *tr.beta,
                    *tr.model.parameters(), *(p.grad for p in tr.model.parameters())]
        for u, v in zip(state(a), state(b), strict=True):
            assert u.dtype == v.dtype and torch.equal(u, v), i
    assert a.flips > 0
    for tr in (a, b):
        tr.model.eval()
    with torch.no_grad():
        assert torch.equal(a.model(x), b.model(x))
    assert audit.casts == 48 * steps

    # Odd dimensions exercise masked tails. A transpose must preserve GEMM strides.
    for shape in ((11, 35), (35, 11), (11, 11)):
        g = torch.randn(*shape)
        ref, got = ch.ns3(g, fp16_matmul=True), audit.ns3(g, 3)
        assert ref.stride() == got.stride() and torch.equal(ref, got)
        sliced = g[:, ::2]
        assert torch.equal(audit.cast(sliced), sliced.half())
    audit.check()
    with np.errstate(over="ignore", invalid="ignore"):
        audit.cast(torch.tensor([[70000., float("nan")]]))
        audit.mix(torch.tensor([[torch.inf, torch.nan]]), torch.ones(1, 2), last=True)
        with pytest.raises(fp16.NonFiniteStep) as exc:
            audit.check()
    assert exc.value.events == {k: {"inf": True, "nan": True}
                                for k in ("fp16_operand_cast", "ns3_result")}
    assert audit.poisoned

    tr = ch.BiVote(copy.deepcopy(model), device_stats=True, tensor_cores=True, t4_v2=True)
    before = [x.clone() for x in tr.evid]
    with np.errstate(over="ignore", invalid="ignore"):
        loss = tr.layers[0](torch.full((1, 16), 100000.)).sum()
        with pytest.raises(fp16.NonFiniteStep) as exc:
            tr.step(loss)
    assert exc.value.events["fp16_operand_cast"]["inf"]
    assert tr.step_n == 0 and all(torch.equal(u, v) for u, v in zip(before, tr.evid))
    print("Exact training updates:", steps, "flips:", b.flips)


if __name__ == "__main__":
    exercise(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
