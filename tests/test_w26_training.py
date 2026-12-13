"""End-to-end parity and failure boundaries using real Triton interpreter kernels."""
import copy
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "training/experiments"


def test_interpreted_updates_and_alarms():
    pytest.importorskip("triton")
    pytest.importorskip("torch")
    subprocess.run([sys.executable, str(Path(__file__).resolve())], cwd=ROOT,
                   env={**os.environ, "TRITON_INTERPRET": "1", "OMP_NUM_THREADS": "1"},
                   check=True)


def test_chassis_rejects_mixed_versions():
    pytest.importorskip("torch")
    p = subprocess.run([sys.executable, str(EXP / "run_binary_chassis.py"), "--arm", "bivote",
                        "--tensor-cores", "--device-stats", "--t4-v2", "--t4-v3"],
                       capture_output=True, text=True)
    assert p.returncode == 2 and "excludes --t4-v2" in p.stderr


def exercise():
    import numpy as np
    import torch

    sys.path.insert(0, str(EXP))
    import train as ch
    import fp16_matmul as fp
    from w26_kernels import training_buffers

    torch.manual_seed(26)
    torch.use_deterministic_algorithms(True)
    model = ch.Tiny(layers=1, dim=16)
    with pytest.raises(ValueError, match="requires tensor_cores"):
        ch.BiVote(model, t4_v3=True)
    with pytest.raises(ValueError, match="only one"):
        ch.BiVote(model, t4_v3=True, t4_v2=True)
    with pytest.raises(ValueError, match="requires CUDA"):
        ch.BiVote(model, device_stats=True, tensor_cores=True, t4_v3=True)

    fp.enable_fp16_matmul = lambda dev: None
    fp.mm_fp32 = lambda a, b: a.float() @ b.float()

    def make(**options):
        return ch.BiVote(copy.deepcopy(model), tensor_cores=True, device_stats=True, **options)

    a, b = make(t4_v2=True), make(t4_v3=True)
    assert len(a.opt.param_groups) == 5 and len(b.opt.param_groups) == 3
    # Exercise both clamp bounds and several generator/optimizer updates.
    with torch.no_grad():
        for tr in a, b:
            tr.alpha[0][0] = -10.
            tr.alpha[1][1] = 100.
            tr.beta[0][0] = -10.
            tr.beta[1][1] = 100.

    def state(tr):
        yield from (tr.eta_mult, tr.rng.get_state(), *tr.bits, *tr.evid)
        for p in [*tr.model.parameters(), *tr.alpha, *tr.beta]:
            yield p
            yield p.grad
            yield from tr.opt.state.get(p, {}).values()

    for i in range(8):
        x = torch.randint(256, (2, 9))

        def update(tr):
            loss, _, scale = ch.chunked_margin_gated_loss(
                tr.model, x[:, :-1], x[:, 1:], device_stats=True)
            tr.margin_scale = (scale, scale.new_tensor(.374382), None)[i % 3]
            tr.step(loss, i / 8)
            return loss.item()

        expected = update(a)
        with training_buffers(b):
            assert all(layer.weight.grad is None for layer in b.layers)
            assert not torch.utils.deterministic.fill_uninitialized_memory
            assert torch.are_deterministic_algorithms_enabled()
            assert expected == update(b)
        assert torch.utils.deterministic.fill_uninitialized_memory
        assert a.flips == b.flips
        for left, right in zip(state(a), state(b), strict=True):
            assert left.dtype == right.dtype and torch.equal(left, right), i
        audit = b.precision_audit
        assert audit.prepared == audit.votes == 4 * (i + 1)
        assert audit.casts == audit.votes * 12 and not audit.norms and not audit.pending
    assert a.flips > 0
    a.model.eval()
    b.model.eval()
    assert torch.equal(a.model(x), b.model(x))

    # Tail blocks, both transpose branches, zeros and non-power-of-two inputs.
    for shape in ((37, 43), (53, 29), (33, 33)):
        bits = torch.randint(2, shape, dtype=torch.uint8)
        for g in (torch.randn(shape), torch.zeros(shape)):
            grad, full, half = audit.prepare(g, bits)
            assert torch.equal(grad, (g * bits.float()).sum(dim=1))
            assert torch.equal(full, g / (g.norm() + 1e-8))
            assert torch.equal(half, full.half())
            _, got = audit.scale_grad_and_vote_direction(g, bits, 3)
            want = a.precision_audit.ns3(g, 3)
            assert torch.equal(got, want) and got.stride() == want.stride()
    audit.check()
    with pytest.raises(ValueError):
        audit.prepare(g.half(), bits)
    with pytest.raises(ValueError):
        audit.prepare(g.T, bits.T)

    # Finite elements can yield an infinite norm. Never lose the norm check.
    audit.prepare(torch.full_like(g, 1e30), bits)
    with pytest.raises(fp.NonFiniteStep) as fault:
        audit.check()
    assert fault.value.events["ns3_norm"] == {"nan": False, "inf": True}
    assert audit.poisoned

    tr = make(t4_v3=True)
    before = [e.clone() for e in tr.evid]
    with np.errstate(invalid="ignore", over="ignore"):
        with pytest.raises(fp.NonFiniteStep) as fault, training_buffers(tr):
            bad = torch.full((1, 16), 1e6)
            bad[0, 0] = torch.nan
            tr.step(tr.layers[0](bad).sum())
    assert fault.value.events["fp16_operand_cast"] == {"nan": True, "inf": True}
    assert torch.utils.deterministic.fill_uninitialized_memory
    assert tr.precision_audit.poisoned and tr.step_n == 0
    assert all(torch.equal(l, r) for l, r in zip(before, tr.evid, strict=True))


if __name__ == "__main__":
    exercise()
