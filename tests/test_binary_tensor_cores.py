"""S-W3 tests. CPU emulates the FP16 operands with FP32 multiplication."""
import copy
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
EXP = Path(__file__).resolve().parents[1] / "training" / "experiments"
sys.path.insert(0, str(EXP))
import fp16_matmul as fp16
import train as CH


@pytest.fixture
def emulate_half_gemm(monkeypatch):
    def mm(left, right):
        assert left.dtype == right.dtype == torch.float16
        return left.float() @ right.float()
    monkeypatch.setattr(fp16, "mm_fp32", mm)
    monkeypatch.setattr(fp16, "enable_fp16_matmul", lambda _dev: None)


def test_fp16_linear_forward_backward_accumulates_and_returns_fp32(emulate_half_gemm):
    torch.manual_seed(2)
    x = torch.randn(2, 3, 8, requires_grad=True)
    weight = torch.randn(5, 8, requires_grad=True)
    grad = torch.randn(2, 3, 5)
    out = fp16.linear_fp16(x, weight)
    assert out.dtype == torch.float32
    assert torch.equal(out, (x.detach().half().float() @ weight.detach().half().float().T))
    out.backward(grad)
    g = grad.reshape(-1, 5).half().float()
    assert torch.equal(x.grad, (g @ weight.detach().half().float()).reshape(x.shape))
    assert torch.equal(weight.grad, g.T @ x.detach().reshape(-1, 8).half().float())


@pytest.mark.parametrize("shape", [(24, 8), (8, 24), (8, 8)])
def test_fp16_ns3_preserves_shape_and_fp32_polynomial(emulate_half_gemm, shape):
    torch.manual_seed(42)
    g = torch.randn(*shape)
    result = CH.ns3(g, fp16_matmul=True)
    reference = CH.ns3(g)
    assert result.shape == g.shape and result.dtype == torch.float32
    assert torch.isfinite(result).all()
    assert (result-reference).norm() / reference.norm() < 0.003
    assert torch.equal(CH.ns3(torch.zeros_like(g), fp16_matmul=True), torch.zeros_like(g))


def test_loss_unscale_includes_binary_weight_gradients_and_shared_params(monkeypatch):
    torch.manual_seed(0)
    model = CH.Tiny(layers=1, dim=32)
    ref = CH.BiVote(copy.deepcopy(model), device_stats=True)
    candidate = CH.BiVote(copy.deepcopy(model), device_stats=True)
    data = torch.randint(0, 256, (2, 9))
    seen = []

    def capture(tr):
        tr.finish = lambda **kwargs: seen.append([p.grad.detach().clone()
                                                  for p in tr.model.parameters()])
    for tr in (ref, candidate):
        capture(tr)
    fp16.StepAudit(ref).update(ref, CH.chunked_ce_loss(ref.model, data[:, :-1], data[:, 1:]), 0.)
    fp16.StepAudit(candidate).update(candidate,
        CH.chunked_ce_loss(candidate.model, data[:, :-1], data[:, 1:]), 0., scale=fp16.LOSS_SCALE)
    assert all(torch.equal(a,b) for a,b in zip(*seen))
    assert len(seen[0]) == len(list(candidate.model.parameters()))


def test_nonfinite_backward_does_not_update_and_flags_both():
    tr = CH.BiVote(CH.Tiny(layers=1, dim=32), device_stats=True)
    audit = fp16.StepAudit(tr)
    x = tr.layers[0].weight
    # Finite entries in loss are not enough if a parameter's backward overflows.
    loss = x.sum()
    def poison(g):
        g = g.clone()
        g.flatten()[0] = float("nan")
        g.flatten()[1] = float("inf")
        return g
    h = x.register_hook(poison)
    bits = [b.clone() for b in tr.bits]
    with pytest.raises(fp16.NonFiniteStep) as exc:
        audit.update(tr, loss, 0., scale=fp16.LOSS_SCALE)
    assert exc.value.events["model_gradients"] == {"nan": True, "inf": True}
    assert tr.step_n == 0 and all(torch.equal(a,b) for a,b in zip(bits, tr.bits))
    assert audit.poisoned
    h.remove()


def test_candidate_training_and_fp32_eval(emulate_half_gemm):
    torch.manual_seed(0)
    tr = CH.BiVote(CH.Tiny(layers=2, dim=32), device_stats=True, tensor_cores=True)
    for i in range(8):
        data = torch.randint(0,256,(2,17))
        loss, _, tr.margin_scale = CH.chunked_margin_gated_loss(tr.model, data[:, :-1], data[:, 1:],
                                                               device_stats=True)
        assert loss.dtype == torch.float32
        tr.step(loss, i/8)
    assert tr.step_n == 8 and not tr.precision_audit.pending
    assert all(b.dtype == torch.uint8 and e.dtype == torch.int8
               for b,e in zip(tr.bits,tr.evid))
    assert all(p.dtype == torch.float32 for p in tr.model.parameters())
    tr.model.eval()
    with torch.no_grad():
        assert torch.equal(tr.layers[0](torch.ones(1,32)),
                           torch.nn.functional.linear(torch.ones(1,32), tr.layers[0].weight))
    assert not tr.precision_audit.pending


def test_fp16_fusion_preserves_every_update_and_rng(emulate_half_gemm):
    torch.manual_seed(1)
    model = CH.Tiny(layers=2, dim=32)
    a, b = [CH.BiVote(copy.deepcopy(model), device_stats=True, tensor_cores=True,
                      bivote_fuse=fuse) for fuse in (False, True)]
    assert not hasattr(a, "_fused_vote") and not a.fast_ns3 and not b.fast_ns3
    for step in range(12):
        data = torch.randint(0, 256, (2, 17))
        for tr in (a, b):
            loss, _, scale = CH.chunked_margin_gated_loss(
                tr.model, data[:, :-1], data[:, 1:], device_stats=True)
            tr.margin_scale = scale if step % 2 else scale.new_tensor(.350000012817)
            tr.step(loss, step/12)
            assert not tr.precision_audit.pending
        assert a.flips == b.flips and torch.equal(a.eta_mult, b.eta_mult)
        assert torch.equal(a.rng.get_state(), b.rng.get_state())
        for key in ("evid", "bits", "alpha", "beta"):
            assert all(torch.equal(x, y) for x, y in zip(getattr(a, key), getattr(b, key)))
        assert all(torch.equal(x, y) for x, y in zip(a.model.parameters(), b.model.parameters()))
    assert b.flips > 0


@pytest.mark.parametrize("fuse", [False, True])
def test_vote_overflow_is_fatal_before_int8_hides_it(emulate_half_gemm, fuse):
    tr = CH.BiVote(CH.Tiny(layers=1, dim=32), device_stats=True,
                   tensor_cores=True, bivote_fuse=fuse)
    # Opposite ends of the layer loop must both contribute to the same alarm.
    tr.eta_mult[0] = float("nan")
    tr.eta_mult[-1] = 1e40  # finite in FP64, outside FP32
    x = torch.randint(0, 256, (2, 10))
    with pytest.raises(fp16.NonFiniteStep) as exc:
        tr.step(CH.chunked_ce_loss(tr.model, x[:, :-1], x[:, 1:]))
    assert exc.value.events["vote_before_int8"] == {"nan": True, "inf": True}
    assert tr.precision_audit.poisoned


def test_fp16_matmul_requires_cuda():
    with pytest.raises(ValueError, match="requires CUDA"):
        fp16.enable_fp16_matmul(torch.device("cpu"))


def test_fp16_cast_overflow_is_reported_before_update(emulate_half_gemm):
    tr = CH.BiVote(CH.Tiny(layers=1, dim=32), device_stats=True, tensor_cores=True)
    bad = torch.full((1,32), 100_000., dtype=torch.float32)
    loss = tr.layers[0](bad).sum()
    with pytest.raises(fp16.NonFiniteStep) as exc:
        tr.step(loss)
    assert exc.value.events["fp16_operand_cast"]["inf"]
    assert tr.step_n == 0


def test_race_gate_exact_limits_and_incomplete():
    from speed_w3_race import ARMS, BASE, PLAN, STEPS, TRAIN_TARGETS, HELD_BLOCKS, CTX, summarize
    records = []
    for seed, arm in PLAN:
        records.append(dict(seed=seed, arm=arm, status="DONE",
            trainer_commit=BASE if arm==ARMS[0] else "candidate",
            completed_updates=STEPS, corpus_sha256="corpus", train_prefix_sha256="train",
            held_sha256="held", initial_state_sha256=f"seed-{seed}", train_targets=TRAIN_TARGETS,
            held_targets=HELD_BLOCKS*CTX, runtime={"gpu":"T4"},
            ms_per_step=1300. if arm==ARMS[0] else 1000.,
            held_bpb=2.0 if arm==ARMS[0] else 2.01, nan_events=0, overflow_events=0))
    judge = lambda rows: summarize(rows, "candidate", "corpus")
    assert judge(records)["decision"] == "KEEP"
    assert judge(records)["arms"][ARMS[0]]["ms_per_step"]["sample_sd"] == 0.
    assert judge(records[:-1])["decision"] == "PENDING"
    bad = copy.deepcopy(records)
    bad[1]["ms_per_step"] = 1001.
    assert judge(bad)["decision"] == "DROP"
    bad = copy.deepcopy(records)
    bad[1]["held_bpb"] = 2.011
    assert judge(bad)["decision"] == "DROP"
    bad = copy.deepcopy(records)
    bad[1].update(status="NONFINITE", completed_updates=700, nan_events=1, overflow_events=1,
                  held_bpb=None, ms_per_step=None)
    assert judge(bad)["decision"] == "DROP" and judge(bad)["no_nan"] is False
    bad = copy.deepcopy(records)
    bad[1]["initial_state_sha256"] = "mismatched"
    assert judge(bad)["decision"] == "DROP"
